# Gaussian-STFA Project State

- **Updated**: 2026-12-29 19:26 (UTC+8)
- **Repo**: `https://github.com/cjiayi461-png/Gaussian-STFA` (`main`, SSH `git@github.com:cjiayi461-png/Gaussian-STFA.git`)
- **Current Strategic Focus**: **Front-End `GaussianVoxelNet` 3D Gaussian Feature Aggregation** (retaining original `STFA` + `SimpleHead`; `+2,832` params) across all 4 KITTI categories (`Car`, `Pedestrian`, `Van`, `Cyclist`) + official 14,068-frame weighted `Mean`.

## 1. Environments & Active Tasks
- `[Windows]` Local workspace: `D:\code\Gaussian-STFA` (code, unit tests, analysis; Drive sync at `E:\我的云端硬盘\Gaussian-STFA\frontend_3dgs_20261228\` & `E:\我的云端硬盘\Gaussian-STFA-Weights\`).
- `[GCP]` All VMs (`gaussian-stfa-l4`, `gaussian-stfa-l4-s2`, `siammo-h2-40-1223`) **`TERMINATED`** (`0/1` GPU).
- `[Lab Server: ubuntu-C246-WU4]` `2 × RTX 2080 Ti`, isolated under `/2TB/cjy/`:
  - Env: `/2TB/cjy/envs/stfa_cjy` (`LD_LIBRARY_PATH` must be empty), Dataset: `/2TB/cjy/kitti_link`.
  - Launchers: `r0.sh` (GPU 0), `r1.sh` (GPU 1), `w.sh` (`watch_up.py` -> ModelScope -> GitHub Actions -> Drive), `s.sh` (4-category status), `e100.sh` (`ep100` + `val-3anchor` backfill).
  - **Next Queue (`r0.sh` + `r1.sh`)**: Backfills read-only `val-3anchor` on completed `Car` & `Pedestrian`, trains & evaluates `Van` (4 arms, 100ep) and `Cyclist` (4 arms, 100ep), and writes `work_dirs/Frontend_3DGS_4Category_Summary.{md,csv}`.

## 2. Completed Experimental Milestones & Verdicts
1. **Stage 1 (40ep) & Ep125 Continuation (`reports/Gaussian_STFA_Ep125_Report.md`)**:
   - Original 3-scale BEV `GaussianSTFA` (`+4.37M` params) led at Ep25–40 (`73.17/85.05`) but overfit by Ep125 (`71.91/82.57`, `43.2 FPS` vs baseline `73.52/84.25`, `78.2 FPS`; Ep80 baseline `74.71/86.80`), with `<=0.01 pp` direction intervention difference.
2. **Backend V2 3-Scheme 100ep Cosine Ablation (`d:\code\reports\Gaussian_STFA_backend_20261229\后端高斯与STFA融合实验复核.md`)**:
   - `Scheme 2 (s0 Cosine, +0.58M)` fixed late collapse & speed (`Ep40: 73.71/84.74`, `Ep80: 73.35/84.50`, `83.1 FPS`, `aniso=1.04`).
   - `Scheme 1 (s0 Rigid+Geo, +0.74M)` improved single-step (`81.03` vs `80.52`) & median error (`0.159m`), winning 74/120 tracklets at Ep80, but suffered post-excursion non-recovery on Tracklet 104 (`CL 72.55`, `P95=11.13m`).
   - Across all 18 test causal interventions, single-step `|Delta S| <= 0.045 pp` -> backend BEV ellipse orientation is closed out.
3. **Front-End 3DGS Car 4-Arm 100ep Cosine Ablation (`Frontend_3DGS_4Arm_Report.md`, ALL 4 ARMS DONE)**:
   - Equal-parameter ladder (`+2,832` params across Arms 1/2/3, exact first-moment conservation `<1e-5 m`):
     - `Arm 0 (Orig Hard-Mean)`: Ep40 `70.15/81.41` | Ep60 `70.30/81.00 (P95 8.78m)` | Ep80 `73.26/84.68 (P95 3.14m)`
     - `Arm 1 (Ctrl-A 3D Geom Hard)`: Ep40 `69.82/81.05` | Ep60 `71.33/82.28` | **Ep80 `74.35/86.22 (P95 0.98m, Lost 255)`**
     - `Arm 2 (Ctrl-B0 Trilinear Splat)`: Ep40 `73.26/84.25` | Ep60 `75.65/87.08 (P95 0.86m)` | Ep80 `72.18/83.07` (late longitudinal over-smoothing, `lon_gain=0.878`)
     - **`Arm 3 (Method-B Aniso 3DGS Splat)`**: Ep40 `72.96/84.23` | **Ep60 `75.81/87.28 (P95 0.70m, Lost 230)`** | **Ep80 `74.01/85.28`** (`Ep50–100 Val-S` picks Ep60 `75.81/87.28`; 7-DoF axis replacement confirms lateral width & longitudinal boundary preservation over Trilinear).
4. **Front-End 3DGS Pedestrian 4-Arm 100ep Cosine Ablation (`Frontend_3DGS_4Arm_Report.md`, ALL 4 ARMS DONE)**:
   - Narrow short-axis (`0.6 m`, `3.0 cm` voxel, `6,088` test frames):
     - `Arm 0 (Orig Hard-Mean)`: Ep40 `54.73/81.85` | Ep60 `54.03/82.63` | Ep80 `52.48/81.18 (P95 2.11m, Lost 328)`
     - `Arm 1 (Ctrl-A 3D Geom Hard)`: Ep40 `51.19/79.05` | Ep60 `57.51/85.09` | Ep80 `55.14/82.35 (P95 4.48m, Lost 437)`
     - `Arm 2 (Ctrl-B0 Trilinear Splat)`: Ep40 `52.04/78.82` | Ep60 `48.95/78.94` | Ep80 `53.98/81.66 (P95 4.53m, Lost 428)`
     - **`Arm 3 (Method-B Aniso 3DGS Splat)`**: Ep40 `52.42/81.11` | **Ep60 `57.11/86.20 (P95 1.25m, Lost 210)`** | **Ep80 `57.68/86.84 (P95 1.09m, Lost 199)`** | `Ep50–100 Val-S` (Ep75) `54.29/83.45 (P95 1.76m, Lost 274)`. Fewest `>2m` lost frames across all milestones; cuts post-close-encounter (`<1.5m`) pedestrian identity-hijack lost frames from `297` (Trilinear) to `79` (`+9.57 pp` ΔS).

## 3. Mandatory Protocol for All Subsequent Experiments (2026-12-29 Rule)
- **Enforced Checkpoint Saving & Selection Standard**:
  1. Strictly **5 `.pth` files per arm** (no intermediate `ep50..95` bloat, no duplicate `best_*.pth`): `milestone_epoch_{40,60,80}.pth`, `epoch_100.pth`, and a single **`best_converged_success_epoch_<N>.pth`** (`CheckpointHook(save_best=None)` + `ConvergedBestCheckpointHook(min_epoch=50, metric='success', rule='greater')`).
  2. Read-only **3-Anchor Validation Minimax-Regret Recheck** (`probe_frontend_3dgs.py val-3anchor`) runs on `Valid (0017–0018)` from quantile starts `{0, floor((L-1)/4), floor((L-1)/2)}` across `<=4` deduplicated late candidates `{ep60, ep80, ep100, best}` -> `probes/val_3anchor_selection_<arm>.json`.
  3. Official 4-Category KITTI `Mean = (6424*Car + 6088*Ped + 1248*Van + 308*Cyclist) / 14068` aggregated automatically by `scripts/summarize_4cat_mean.py`.
  4. `watch_up.py` defers `best_*.pth` uploads until `epoch_100.pth` or `.eval_done` exists.

## 4. Next Immediate Actions
1. Run `git -c http.version=HTTP/1.1 pull && bash r0.sh && bash r1.sh` on `ubuntu-C246-WU4` (`/2TB/cjy/Gaussian-STFA-FE`) to complete `Van` + `Cyclist` 4-arm 100ep runs, `val-3anchor` rechecks, and `Frontend_3DGS_4Category_Summary.{md,csv}`.
