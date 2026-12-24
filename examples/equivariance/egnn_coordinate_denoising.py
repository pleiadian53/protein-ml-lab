"""
egnn_coordinate_denoising.py — Use the EGNN for a task: repair a noisy structure.

`equivariance_check.py` verifies a property of the EGNN on random tensors. This
script shows how the EGNN is *used*: what goes in, what comes out, how it is
trained, and what its built-in symmetry buys in practice.

THE TASK
--------
Take a small 3-D structure, jitter every point with Gaussian noise, and train a
network to move the points back. This is the single-step version of what a
structure-refinement or diffusion model does. The structure here is synthetic:
the C-alpha trace of an ideal alpha-helix (2.3 A radius, 100 degrees and 1.5 A
rise per residue). No real protein data is involved.

HOW THE EGNN IS USED (the five steps, in the order they appear below)
----------------------------------------------------------------------
1. Node features h, shape (N, F): anything that does NOT change when the
   structure is rotated or moved. Here, a one-hot of the residue's position in
   the chain. For a real protein this would include the amino-acid type.
2. Coordinates x, shape (N, 3): one position per node.
3. A graph, edge_index of shape (2, E): which nodes exchange messages. The EGNN
   does not choose this; the caller does. Here, each node receives messages
   from its k nearest neighbours. A neighbour rule based on distances keeps the
   symmetry intact, because distances do not change under rigid motion.
4. A forward pass returns two things: updated features (still invariant) and
   updated coordinates (which move with the input). A scalar prediction such as
   a score or a residue type would be read from the features. A geometric
   prediction is read from the coordinates, and that is the output used here:
   the updated coordinates ARE the repaired structure.
5. Several structures are batched by treating them as one large graph with no
   edges between structures: stack the nodes and shift each structure's edge
   indices by its offset.

WHAT THE COMPARISON SHOWS
-------------------------
Three networks are trained on the same task and tested twice: on structures in
the pose seen during training, and on the same structures after a random
rotation and translation.

  - EGNN, trained on one pose only.
  - A plain MLP on the flattened coordinates, trained on one pose only.
  - The same MLP, trained with a fresh random rotation for every example
    (data augmentation), which is the usual way to teach a network a symmetry
    it does not have built in.

Besides the error, the script reports each network's "equivariance gap": the
distance between (a) the network's answer for a moved input and (b) its answer
for the original input, moved the same way. A network that respects the
symmetry gives the same answer both ways, so its gap is zero up to round-off.

What to look for: the EGNN's error is the same in both poses although it never
saw a rotated example, and its gap is at round-off level; this holds for any
weights, trained or not. The pose-specific MLP is only useful in the pose it
was trained on. The augmented MLP shows how closely the symmetry can be learned
from data at this size and training budget.

This is a toy: one structure family, one noise level, a few hundred training
steps, one seed. It demonstrates usage and the symmetry property. It says
nothing about which approach is more accurate on real proteins.

USAGE
-----
    python examples/equivariance/egnn_coordinate_denoising.py
    python examples/equivariance/egnn_coordinate_denoising.py --steps 1000 --noise 1.0
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn
from torch import Tensor

from protml.egnn import EGNN
from protml.frames import random_rotation


# --- The structure -----------------------------------------------------------

def ideal_helix(n_residues: int) -> Tensor:
    """(N, 3) C-alpha trace of an ideal alpha-helix, in Angstroms, centred at the origin."""
    i = torch.arange(n_residues, dtype=torch.float32)
    angle = i * math.radians(100.0)
    x = torch.stack([2.3 * torch.cos(angle), 2.3 * torch.sin(angle), 1.5 * i], dim=-1)
    return x - x.mean(dim=0, keepdim=True)


# --- Step 3 and step 5: the graph, for a batch of structures -----------------

def knn_edges(x: Tensor, k: int) -> Tensor:
    """k-nearest-neighbour edges for a batch of structures, as one disconnected graph.

    Args:
        x: (B, N, 3) coordinates of B structures with N nodes each.
        k: number of incoming neighbours per node.

    Returns:
        (2, B*N*k) edge_index = [source; destination], indexing the flattened
        (B*N, 3) node list. Structure b occupies rows b*N .. b*N + N - 1, so its
        edges are shifted by b*N and never cross into another structure.
    """
    n_batch, n_nodes, _ = x.shape
    dist = torch.cdist(x, x)                                  # (B, N, N)
    dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))         # a node is not its own neighbour
    src = dist.topk(k, dim=-1, largest=False).indices         # (B, N, k) nearest nodes
    dst = torch.arange(n_nodes).view(1, n_nodes, 1).expand(n_batch, n_nodes, k)
    offset = (torch.arange(n_batch) * n_nodes).view(n_batch, 1, 1)
    return torch.stack([(src + offset).reshape(-1), (dst + offset).reshape(-1)])


# --- Steps 1, 2 and 4: wrapping the EGNN for this task -----------------------

class EGNNDenoiser(nn.Module):
    """Noisy coordinates in, repaired coordinates out, through an EGNN."""

    def __init__(self, n_residues: int, k: int, feat_dim: int, hidden_dim: int, n_layers: int) -> None:
        super().__init__()
        self.k = k
        self.egnn = EGNN(in_feat_dim=n_residues, feat_dim=feat_dim, hidden_dim=hidden_dim, n_layers=n_layers)

    def forward(self, x: Tensor) -> Tensor:                   # (B, N, 3) -> (B, N, 3)
        n_batch, n_nodes, _ = x.shape
        h = torch.eye(n_nodes, dtype=x.dtype).repeat(n_batch, 1)    # (B*N, N) one-hot chain position
        edge_index = knn_edges(x, self.k)                           # (2, B*N*k), built from the noisy input
        _h_out, x_out = self.egnn(h, x.reshape(n_batch * n_nodes, 3), edge_index)
        # _h_out holds the invariant features; a scalar head would read them.
        # This task needs positions, so it reads the coordinate output.
        return x_out.view(n_batch, n_nodes, 3)


class MLPDenoiser(nn.Module):
    """Baseline with no rotational symmetry: an MLP on the flattened coordinates.

    The centroid is removed before the MLP and added back after it, so this
    baseline handles translations exactly. Only rotations are left for it to
    learn, which keeps the comparison about rotations.
    """

    def __init__(self, n_residues: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * n_residues, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 3 * n_residues),
        )

    def forward(self, x: Tensor) -> Tensor:                   # (B, N, 3) -> (B, N, 3)
        centroid = x.mean(dim=1, keepdim=True)
        centred = x - centroid
        return centred + self.net(centred.flatten(1)).view_as(centred) + centroid


# --- Data, training, evaluation ----------------------------------------------

def move(x: Tensor, rotation: Tensor, shift: Tensor) -> Tensor:
    """Apply one rotation and translation per structure. x: (B, N, 3); rotation: (B, 3, 3); shift: (B, 1, 3)."""
    return x @ rotation.transpose(1, 2) + shift               # rows are points: x_i -> R x_i + t


def random_motion(n: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    rotation = random_rotation(n, dtype=torch.float32, generator=generator)
    shift = 5.0 * torch.randn(n, 1, 3, generator=generator)
    return rotation, shift


def make_batch(clean: Tensor, n: int, noise: float, generator: torch.Generator, rotate: bool) -> tuple[Tensor, Tensor]:
    """n noisy copies of the structure and their clean targets, optionally each in a random pose."""
    target = clean.expand(n, -1, -1)
    if rotate:
        target = move(target, *random_motion(n, generator))
    noisy = target + noise * torch.randn(target.shape, generator=generator)
    return noisy, target


def rmsd(a: Tensor, b: Tensor) -> float:
    """Root-mean-square distance between matching points, averaged over structures. No alignment."""
    return (a - b).square().sum(dim=-1).mean(dim=-1).sqrt().mean().item()


def train(model: nn.Module, clean: Tensor, *, steps: int, batch_size: int, noise: float, rotate: bool, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(steps):
        noisy, target = make_batch(clean, batch_size, noise, generator, rotate)
        # Squared distance per node, averaged over nodes and structures.
        loss = (model(noisy) - target).square().sum(dim=-1).mean()
        optimizer.zero_grad()
        loss.backward()
        # The EGNN adds unnormalised relative vectors to coordinates, so a bad
        # step can grow quickly. Clipping the gradient keeps training steady.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--steps", type=int, default=400, help="training steps per network")
    parser.add_argument("--noise", type=float, default=0.5, help="noise standard deviation per coordinate, in Angstroms")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    n_residues, k, batch_size, n_test = 16, 8, 32, 256
    clean = ideal_helix(n_residues)

    # ---- One forward pass, to show the shapes of everything involved --------
    torch.manual_seed(args.seed)
    egnn = EGNNDenoiser(n_residues, k, feat_dim=32, hidden_dim=64, n_layers=3)
    one = clean.unsqueeze(0)                                  # a batch of one structure
    print("One structure through the EGNN")
    print(f"  node features h : {tuple(torch.eye(n_residues).shape)}   one-hot chain position (invariant)")
    print(f"  coordinates   x : {tuple(clean.shape)}    positions in Angstroms")
    print(f"  edge_index      : {tuple(knn_edges(one, k).shape)}  each node hears from its {k} nearest neighbours")
    print(f"  output          : {tuple(egnn(one).shape[1:])}    updated coordinates")

    # ---- The same test structures, in the training pose and in a moved pose --
    test_generator = torch.Generator().manual_seed(args.seed + 1000)
    noisy, target = make_batch(clean, n_test, args.noise, test_generator, rotate=False)
    rotation, shift = random_motion(n_test, test_generator)
    noisy_moved, target_moved = move(noisy, rotation, shift), move(target, rotation, shift)

    networks = [
        ("EGNN, one pose", egnn, False),
        ("MLP, one pose", MLPDenoiser(n_residues, hidden_dim=256), False),
        ("MLP, augmented", MLPDenoiser(n_residues, hidden_dim=256), True),
    ]

    print(f"\nDenoising an ideal {n_residues}-residue helix, noise {args.noise} A, {args.steps} training steps each")
    print(f"  {'network':<16}{'parameters':>11}{'error, training pose':>23}{'error, moved pose':>20}{'equivariance gap':>19}")
    print(f"  {'(noisy input)':<16}{'':>11}{rmsd(noisy, target):>21.3f} A{rmsd(noisy_moved, target_moved):>18.3f} A{'':>19}")

    results = {}
    for name, model, rotate in networks:
        train(model, clean, steps=args.steps, batch_size=batch_size, noise=args.noise, rotate=rotate, seed=args.seed)
        with torch.no_grad():
            out, out_moved = model(noisy), model(noisy_moved)
        error, error_moved = rmsd(out, target), rmsd(out_moved, target_moved)
        gap = rmsd(out_moved, move(out, rotation, shift))     # answer for moved input vs moved answer
        results[name] = (error, error_moved, gap)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {name:<16}{n_params:>11,}{error:>21.3f} A{error_moved:>18.3f} A{gap:>17.1e} A")

    # ---- Checks that should hold for any seed --------------------------------
    egnn_error, _, egnn_gap = results["EGNN, one pose"]
    assert egnn_gap < 1e-3, f"EGNN output did not move with its input: gap {egnn_gap:.2e} A"
    assert egnn_error < 0.9 * rmsd(noisy, target), "EGNN did not reduce the noise"
    print("\nPASS: the EGNN reduced the noise, and its output moves with its input to round-off.")


if __name__ == "__main__":
    main()
