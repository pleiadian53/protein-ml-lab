# Phase 3 — Equivariance & Geometric Deep Learning

> **Status: 🎯 active.** The goal is to make E(n)-equivariance *concrete*: write
> an equivariant layer from memory and prove its equivariance in two lines.

## Why this phase

EGNN is the minimal model that makes equivariance tangible. Everything
downstream is "the same idea with more bells":

- **AF2 Invariant Point Attention (IPA)** — attention made invariant by
  expressing points in per-residue local frames (Phase 2).
- **AF3 / Boltz diffusion decoder** — an equivariant denoiser over atomic
  coordinates, exactly like the EGNN coordinate update.

## Core idea (the whole EGNN paper in four lines)

Split node state into two kinds:

- `h_i` — **invariant** features (scalars). Unchanged by rotation/translation.
- `x_i` — **equivariant** coordinates (vectors). Transform with the input.

Two rules guarantee equivariance *by construction*:

1. Messages depend on coordinates **only** through the invariant squared
   distance `||x_i - x_j||^2`.
2. Coordinates update **only** by adding multiples of relative vectors
   `(x_i - x_j)`.

## Code pointers

- Layer implementation: [`src/protml/egnn.py`](../../src/protml/egnn.py)
- Numerical proof + verification: [`examples/equivariance/equivariance_check.py`](../../examples/equivariance/equivariance_check.py)
- Usage on a task: [`examples/equivariance/egnn_coordinate_denoising.py`](../../examples/equivariance/egnn_coordinate_denoising.py)

## The whiteboard proof

The two load-bearing facts (full derivation lives in the header of
`equivariance_check.py`):

1. **Distance invariance** — `||(Rx_i + t) - (Rx_j + t)||^2 = ||x_i - x_j||^2`,
   so every MLP input is unchanged ⇒ `h'` is invariant.
2. **Relative-vector equivariance** — `(Rx_i + t) - (Rx_j + t) = R(x_i - x_j)`,
   so `x'_i → R x'_i + t`.

Stacking layers preserves both properties, so the whole network is E(3)-equivariant.

## Run the check

```bash
pip install -e .   # once, from the repository root
python examples/equivariance/equivariance_check.py
```

Verifies E(3)-equivariance to float64 precision (~1e-16).

## Use it on a task

The check above tests a property on random tensors. This script shows the EGNN
in use: node features, coordinates and a k-nearest-neighbour graph go in, and
the coordinate output is trained to repair a structure that has been jittered
with noise. The structure is synthetic, the C-alpha trace of an ideal 16-residue
alpha-helix, so no data is needed.

```bash
python examples/equivariance/egnn_coordinate_denoising.py
```

Three networks are trained on the same task and tested in the pose seen during
training and after a random rotation and translation. The equivariance gap is
the distance between the network's answer for a moved input and its answer for
the original input, moved the same way.

| Network | Error, training pose | Error, moved pose | Equivariance gap |
|---|---:|---:|---:|
| Noisy input | 0.864 Å | 0.864 Å | |
| EGNN, trained on one pose | 0.410 Å | 0.410 Å | 7.2e-07 Å |
| MLP, trained on one pose | 0.249 Å | 2.594 Å | 2.6 Å |
| MLP, trained with random rotations | 0.459 Å | 0.466 Å | 0.28 Å |

Measured 2026-12-23 with the default settings (seed 0, 400 training steps,
noise 0.5 Å) on CPU, Python 3.12, PyTorch 2.9.1.

What the table shows:

- The EGNN never saw a rotated example, and its error is the same in any pose.
  Its gap is float32 round-off. That follows from the construction and holds
  for any weights.
- The MLP trained on one pose is the most accurate there, because it can
  memorize where the structure sits, and it is worse than the noisy input
  anywhere else.
- The MLP trained with random rotations reaches a similar error in both poses,
  but only approximately respects the symmetry: its two answers differ by about
  0.3 Å.

This is a toy with one structure family, one noise level and a short training
run. It demonstrates how the EGNN is used and what the built-in symmetry
guarantees. It is not evidence about which approach is more accurate on real
proteins.
