# Gaussian-STFA Project State

- **Updated**: 2026-12-29 13:58 (UTC+8)
- **Repo**: `https://github.com/cjiayi461-png/Gaussian-STFA` (`main`, SSH `git@github.com:cjiayi461-png/Gaussian-STFA.git`)
- **Current Strategic Focus**: **Front-End `GaussianVoxelNet` 3D Gaussian Feature Aggregation** (retaining original `STFA` + `SimpleHead`; `+2,832` params) across KITTI 4 categories (`Car`, `Pedestrian`, `Cyclist`, `Van`).

## 1. Environments & Active Tasks
- `[Windows]` Local workspace: `D:\code\Gaussian-STFA` (code, unit tests, analysis; Drive sync at `E:\我的云端硬盘\Gaussian-STFA-Weights\`).
- `[GCP]` All VMs (`gaussian-stfa-l4`, `gaussian-stfa-l4-s2`, `siammo-h2-40-1223`) **`TERMINATED`** (`0/1` GPU).
- `[Lab Server: ubuntu-C246-WU4]` `2 × RTX 2080 Ti`, isolated under `/2TB/cjy/`:
  - Env: `/2TB/cjy/envs/stfa_cjy` (`LD_LIBRARY_PATH` must be empty), Dataset: `/2TB/cjy/kitti_link`.
  - Launchers: `r0.sh` (GPU 0), `r1.sh` (GPU 1), `w.sh` (`watch_up.py` -> ModelScope -> GitHub Actions -> Drive), `s.sh` (status).
  - **Running Now**: `/2TB/cjy/Gaussian-STFA-FE` running `frontend_3dgs_ped_100ep` (`arm0` DONE; `arm1/arm2/arm3` in progress across dual GPUs).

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
     - **`Arm 3 (Method-B Aniso 3DGS Splat)`**: Ep40 `72.96/84.23` | **Ep60 `75.81/87.28 (P95 0.70m, Lost 230)`** | **Ep80 `74.01/85.28`** | Valid-best **`71.75/82.97`** (#1 overall; 7-DoF axis replacement confirms lateral width & longitudinal boundary preservation over Trilinear).

## 3. Mandatory Protocol for All Subsequent Experiments (2026-12-29 Rule)
- **Root Cause Identified**: KITTI Car `Valid (0017–0018)` only contains scene `0018` (18 slow dense platoon tracklets, only 1 zero-echo frame), causing unconverged high-LR `Ep10–20` models to trigger `+0.16~0.22` Val-Precision flukes.
- **Enforced Selection & Evaluation Standard**:
  1. Always evaluate fixed converged milestones **`Ep40 / Ep60 / Ep80 / Ep100`** (`epoch_100.pth` included in `eval_3schemes_suite.py` + 7-DoF per-frame export).
  2. Automatic model selection uses **`ConvergedBestCheckpointHook(min_epoch=50, metric='success', rule='greater')`** (`best_converged_success_epoch_*.pth`), blocking `Ep < 50` high-LR flukes and selecting by 3D IoU `success`.
  3. `watch_up.py` defers `best_*.pth` uploads until `epoch_100.pth` or `.eval_done` exists.

## 4. Next Immediate Actions
1. Wait for `frontend_3dgs_ped_100ep` (`arm1, arm2, arm3`) on `ubuntu-C246-WU4` to finish & auto-sync to Drive; review Pedestrian narrow-width (`0.6 m`, `3 cm` voxel) 4-arm comparison & axis decomposition.
2. Backfill `ep100` + `Converged-Best (Ep>=50)` evaluation on completed Car arms, then extend winning Front-End configuration to `Cyclist` & `Van` (4-category mean + 3-seed verification).
