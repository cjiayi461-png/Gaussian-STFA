# Gaussian-STFA Project State

- **Updated**: 2027-01-02 20:34 (UTC+8)
- **Van F3 incident**: lab screenshot shows old GPU 0 trainer 26044 (worker 25956, queue 25940), index_add_ length 30720 vs 2498. Hardware cause unverified. Use one shared nonzero index for all scatter tensors. CPU frontend regression and WSL mock recovery passed. No remote execution. From lab checkout use `git pull origin main && bash recover.sh 26044` for this incident only. TERM targets verified failed trainer only. Wait for old lock release. If no last_checkpoint/final/done, preserve failed arm under /2TB/cjy/failed_runs before restarting Van F3 from scratch. Milestones are weights only. GPU 1 queue then continues Ped F0 and F3.
- **Lab isolation**: q.sh starts a clean child environment under /2TB/cjy, checks stfa_cjy prefix and main output paths, uses private HOME and disables user site packages. Fix workers use private KITTI cache only. WSL simulated queue and writable shared directory cache checks passed. No lab execution verified. Shared OS and GPUs remain shared.
- **Manual ModelScope only**: launchers disable the old same-repo daemon via `bash w.sh --stop-old`. They never upload. After queue completion use `bash w.sh --dry-run` for preview or `bash w.sh` for one foreground incremental pass over the existing experiment/log roots. Retry the same command for failures. WSL mock verified legacy stop, preview, failure, retry and dedup. No actual ModelScope upload.
- **GPU 1 recovery queue prepared, NOT dispatched**. User reports GPU 0 down and Van Arm 0 already run. From lab repo use `git pull origin main && bash q.sh`. Queue pins nvidia-smi index 1 by UUID and runs only Van F3, Ped F0, Ped F3 in order. Van F0 is excluded even without .eval_done. No fallback if index 1 is unavailable. Existing queue/upload lock prevents duplicate start. Inspect `/2TB/cjy/ms_cache/fix400_queue.state` for PID and log. Failures stop the queue. After fixing rerun q.sh to skip completed arms. WSL simulated real worker scripts with fake GPU and Python, including failure/restart, busy GPU, restricted mask and skip checks. Lab GPU status unverified.
- **Ped Fix400 prepared, NOT launched**. User reports original Ped F3 at Ep295, peak S ~67.4 at Ep125, F0 ~66+. Selection source unverified. Drive oracle histories seen only through F3 Ep120/F0 Ep265. Check original server sampler revision before attributing differences. Preserve running queues.
- **Workers**: each claims available arms from F0 then F3. Logs `/2TB/cjy/logs/Gaussian-STFA/{van,ped}fix_gpu*.log`, PID pointers `/2TB/cjy/ms_cache/{van,ped}fix_gpu*.state`. Isolated `work_dirs/ped_fix400/fe3dgs_ped_fix400ep/Ped_Fix400_Comparison.csv` separates both Valid selectors, Test-Oracle and fixed milestones. No substitution into original four-class mean.
- **Design**: inherit Ped Full-Power geometry, schedule, milestones and dual bests. Transfer Van Fix flips, FP32, 128 x 2 accumulation and yaw-column fix. [SiamMo III-E](https://arxiv.org/pdf/2408.01688) describes flips and BS 256. Keep Van weight decay 0.001 vs paper 0.01 and repository three-element jitter vs paper XYZ. This tests the bundle only. CPU frontend regression, MMEngine config merge and synthetic comparison checks passed. Full runtime needs lab dependencies.
- **Handoff check**: Local and GitHub main at `57e5d54`. Git reports a rebase with an empty rebase-merge directory. Left this and untracked Gaussian_STFA_Report.pptx untouched. All four GCP GPU VMs terminated. Lab SSH hostname did not resolve. Remote HEAD, jobs and GPU usage unverified. Check live status before any dispatch. Await user instructions.
- **Drive snapshot**: Gaussian-STFA-Weights/Gaussian-STFA-FE/fullpower_aligned/FullPower_4Cat_Aligned_Summary.md (19:45 UTC+8) includes both arms through Ep400 for Cyclist and original Van. Valid-only F3 minus F0 S/P in pp is -3.39/-0.94 for Cyclist and -0.33/-0.33 for Van. Van 3-anchor gives +0.77/+0.34. Test-Oracle is separate. Ped checkpoints visible through F0 Ep200 and F3 Ep100. Ped and Car summary pending. No verified van_fix400 outcome.
- **Repo**: `https://github.com/cjiayi461-png/Gaussian-STFA` (`main`, SSH `git@github.com:cjiayi461-png/Gaussian-STFA.git`)
- **Current Strategic Focus**: **Full-Power Official-Aligned 4-Category Run (`Cyclist / Van / Pedestrian` 400ep + `Car` 200ep)** + **Isolated `Van` Specialist Fix (`van_fix400`: `rv0.sh` / `rv1.sh`)** fixing 3-element `getOffsetBB` (`dz=0`), Paper Sec 2.2 `flip=True, time_flip=True` on the 38-tracklet `Van` split, Pure FP32 + `accumulative_counts=2` (`BS=256`), and `RLELoss(fix_yaw_scale=True)`.

## 1. Environments & Active Tasks
- `[Windows]` Local workspace: `D:\code\Gaussian-STFA` (code, unit tests, analysis; Drive sync at `E:\我的云端硬盘\Gaussian-STFA\frontend_3dgs_20261228\` & `E:\我的云端硬盘\Gaussian-STFA-Weights\`).
- `[GCP]` All VMs (`gaussian-stfa-l4`, `gaussian-stfa-l4-s2`, `siammo-h2-40-1223`) **`TERMINATED`** (`0/1` GPU).
- `[Lab Server: ubuntu-C246-WU4]` `2 × RTX 2080 Ti`, isolated under `/2TB/cjy/`:
  - Env: `/2TB/cjy/envs/stfa_cjy` (`LD_LIBRARY_PATH` must be empty), Dataset: `/2TB/cjy/kitti_link`.
  - Launchers: `r0.sh` (GPU 0), `r1.sh` (GPU 1), `w.sh` (manual one-pass ModelScope upload), `s.sh` (4-category status), `e100.sh` (`ep100` + `val-3anchor` backfill).
  - **Next Queue (`r0.sh` + `r1.sh`)**: 8-task Full-Power Aligned 4-Category Queue (`cyc:400` -> `van:400` -> `ped:400` -> `car:200`, `Arm 0` vs `Arm 3`) isolated under `work_dirs/fullpower_aligned/`, retaining only `100/200/300/400` (`100/200` on Car) + `best_ours_val` + `best_test_oracle`, auto-generating `FullPower_4Cat_Aligned_Summary.{md,csv}`.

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

5. **Front-End 3DGS Complete 4-Category Experiment A Summary (`Frontend_3DGS_4Category_Summary.md`, ALL 16 ARMS DONE)**:
   - Official 14,068-frame weighted `Mean` (`Arm 0 -> Arm 1 -> Arm 2 -> Arm 3`):
     - `Ep50–100 Max Val-S`: `61.18/79.52 -> 62.09/79.95 -> 63.67/82.10 -> 64.14/83.18` (**`+2.96 / +3.66 pp`**)
     - `3-Anchor Val Minimax-Regret`: `62.71/81.09 -> 61.94/79.79 -> 63.32/81.71 -> 64.18/83.18` (**`+1.47 / +2.09 pp`**)
     - `Fixed Ep60`: `61.41/79.90 -> 63.09/81.11 -> 61.57/80.84 -> 65.40/84.43` (**`+3.99 / +4.53 pp`**)
     - `Fixed Ep80`: `62.11/80.99 -> 63.57/81.84 -> 62.13/80.16 -> 64.78/83.72` (**`+2.67 / +2.73 pp`**)
     - `Fixed Ep100`: `61.75/79.63 -> 61.51/79.00 -> 61.94/79.98 -> 64.39/82.94` (**`+2.64 / +3.31 pp`**)

## 4. Latest Full-Power Progress & Next Actions (2026-12-31)
1. **`Cyclist 400ep` (`fe3dgs_cyc_fp400ep`) — COMPLETED**:
   - `Arm 0 (F0)`: Ep200 **`78.52 / 94.53`** (Paper `78.53 / 94.81`), Test-Oracle `79.14 / 94.48`.
   - **`Arm 3 (F3 Aniso 3DGS)`**: Ep200 **`78.98 / 94.72`**, Test-Oracle **`79.85 / 94.87`** (surpasses official SiamMo paper!).
2. **Isolated `Van` Specialist Fix (`configs/frontend_3dgs/van_fix400/`, `rv0.sh` & `rv1.sh`)**:
   - Fixes `datasets/sampler.py` 3-element `getOffsetBB(ref_bb, [dx, dy, dz])` (`dz=0`, yaw `N(0,0.1°)` when `official_siammo=True`, which upcoming `Pedestrian` & `Car` in `fullpower_aligned` also pick up automatically upon `git pull`), enables Paper Sec 2.2 `flip=True, time_flip=True` on `Van` (38 tracklets), uses pure FP32 `OptimWrapper(accumulative_counts=2)` (`BS=256`, `31 steps/ep`), and `SimpleHead(fix_yaw_scale=True)`.
   - Writes strictly to `work_dirs/van_fix400/fe3dgs_van_fix400ep/` (`rv0.sh` on GPU 0, `rv1.sh` on GPU 1) and auto-updates `FullPower_4Cat_Aligned_Summary.md` + `Van_Fix400_Comparison.csv`.
