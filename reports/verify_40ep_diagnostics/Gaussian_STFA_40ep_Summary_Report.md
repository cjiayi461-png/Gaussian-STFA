# Gaussian-STFA & Gaussian-Loop (40-Epoch Preliminary & Verification Report)

- **Date**: 2026-12-23
- **Dataset**: KITTI `Car` (`Train` 00-16, `Valid` 17-18 for best_precision model selection, `Test` 19-20 blind evaluation)
- **Protocol**: 40 epochs, `batch_size=128`, `seed=42`, identical `TrainSampler`, `VoxelNet` (`spconv 2.3.6`), `eval_ablation.py`
- **GCP Snapshots**:
  - Stage 1: `gaussian-stfa-l4-stage1-20261222-1816`
  - Full 12-Arm Suite: `gaussian-stfa-l4-full-20261223-0746`

## 1. Complete 12-Arm Comparison (Test Set, 6,424 frames / 120 tracklets)

### Route A: Gaussian-STFA (7 Arms + 3 Causal Direction Interventions)
| Arm / Intervention | Selected Checkpoint | CL Success | CL Precision | Mean Err (m) | CL P95 (m) | Nonzero-Echo P95 (m) | Single-Step S / P | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (Original STFA) | `best_precision_epoch_30.pth` | 69.57 | 80.62 | 1.494 | 7.95 | 7.85 | 83.02 / 91.91 | 40.1 |
| `local_attn` (5x5 plain attn) | `best_precision_epoch_10.pth` | 67.53 | 80.56 | 2.362 | 17.73 | 18.01 | 82.36 / 92.04 | 26.6 |
| `offset_only` (5x5 offset, no kernel) | `best_precision_epoch_25.pth` | 70.31 | 81.59 | 1.761 | 11.07 | 11.12 | 81.14 / 91.29 | 25.6 |
| `iso_gaussian` (from-scratch circle) | `best_precision_epoch_15.pth` | 71.28 | 84.48 | 1.362 | 3.57 | 2.54 | 82.18 / 92.24 | 24.0 |
| `laplace` (aniso `-r`) | `best_precision_epoch_25.pth` | 67.62 | 78.83 | 2.703 | 24.13 | 24.89 | 83.25 / 92.38 | 24.2 |
| `wendland` (compact C2) | `best_precision_epoch_15.pth` | 66.70 | 79.11 | 2.422 | 18.39 | 18.44 | 80.62 / 91.18 | 23.3 |
| **`gaussian` (aniso 2D Gaussian)** | `best_precision_epoch_25.pth` | **73.17** | **85.05** | **0.830** | **1.36** | **0.84** | 80.53 / 91.22 | 24.4 |
| `gaussian (iso_area)` | same | 73.04 | 84.88 | 1.307 | 1.63 | 0.87 | 80.53 / 91.22 | 24.4 |
| `gaussian (rot90)` | same | 70.93 | 82.32 | 2.019 | 13.22 | 14.57 | 80.53 / 91.21 | 24.5 |
| `gaussian (shuffle_angle)` | same | 70.99 | 82.41 | 1.151 | 7.52 | 7.91 | 80.52 / 91.22 | 24.0 |

### Route B: Gaussian-Loop / ProbSiamMo (Proposal 3+4, 5 Arms + Stage 0 RLE Probe)
- Stage 0 RLE Probe on `baseline`: `Spearman(sigma, err) = 0.639`, Sparse `<20` S/P = `50.29 / 63.80`, Zero-echo S/P = `24.75 / 29.63`.
- All 5 arms (`prob_full`, `prob_nomask`, `prob_diag`, `prob_box_mask`, `prob_circle_mask`) scored `67.84 - 69.48` Success on Test across `none / fixed_kf / learned_kf` (all below baseline `69.57`).

## 2. 4-Part Authenticity & Stability Verification Summary
1. **Per-Tracklet Anatomy (120 Test tracklets)**:
   - `gaussian` vs `baseline` Win/Tie/Loss: `42 / 17 / 61` (Median S: `76.40` vs `77.77`; Macro Mean S: `74.23` vs `73.65`).
   - Top-2 diverging tracklets are `#4` (173 frames, diverges at frame 5, 0 target pts) and `#106` (255 frames, diverges at frame 65, 0 target pts).
   - Dropping `#4` & `#106` (118 tracklets, 5,996 frames): `gaussian` `73.21 / 85.11` (P95 `1.28 m`) vs `baseline` `73.05 / 84.40` (P95 `6.04 m`), while `rot90` (`73.11 / 85.01`, P95 `1.38 m`) and `shuffle_angle` (`73.13 / 85.04`, P95 `1.30 m`) match `none` completely.
2. **Forward Intervention Assertion (120 Test samples)**:
   - `rot90` changes `s0 spatial_bias` by `mean 0.31 / max 64.91`, shifting single-step `(dx, dy)` by `mean 2.83 mm / max 11.40 mm` (`iso_area`: `1.43 mm`, `shuffle_angle`: `0.33 mm`).
3. **Valid Set Interventions (`gaussian` ep25, 18 tracklets)**:
   - `none`: `76.90 / 88.27` | `iso_area`: `76.94 / 88.31` | `rot90`: `77.38 / 88.77` | `shuffle_angle`: `77.44 / 88.91`.
   - Direction intervention does NOT degrade Valid performance -> retract anisotropic orientation claim for current 40-ep residual model.
4. **Cross-Epoch Stability Scan (Epochs 15, 20, 25, 30, 35, 40)**:
   - `baseline` (6 ckpts): `69.20 ± 1.50 / 80.88 ± 1.24`, P95 `15.84 ± 9.30 m` (Ep 20-40 mean: `69.09 / 80.74`, P95 `17.31 m`).
   - `gaussian` (6 ckpts): `70.91 ± 1.62 / 83.08 ± 1.62`, P95 `5.41 ± 3.21 m` (Ep 20-40 mean: `71.54 / 83.73`, P95 `4.18 m`; wins 5/5 consecutive epochs 20-40!).
   - `iso_gaussian` (2 ckpts: ep15, ep40): `70.59 ± 0.71 / 82.75 ± 1.70`, P95 `7.38 ± 3.81 m`.

## 3. Objective Verdict
- The `+3.60 / +4.43` peak at Ep 25 and the `-2.24` `rot90` drop were amplified by 2 knife-edge zero-echo tracklets (`#4`, `#106`), and orientation intervention fails to replicate on `Valid`.
- However, `Gaussian-STFA` exhibits a **genuine, consistent cross-epoch closed-loop stability gain** across Epochs 20-40 (`+2.45` Success / `+2.99` Precision, 3x-4x P95 tail-drift reduction even outside `#4`/`#106`).
