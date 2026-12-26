# Gaussian-STFA & Gaussian-Loop Project State

- **Updated**: 2026-12-22 18:22 (UTC+8)
- **Goal**: Experimental validation of Gaussian integrations in SiamMo (KITTI Car):
  1. `Gaussian-STFA` (2D anisotropic Gaussian local BEV matching) per `d:\code\3DSOT_Research_20261219\Gaussian-STFA.md`
  2. `Gaussian-Loop / ProbSiamMo` (Proposal 3 + 4: Full-cov whitened-RLE head + frame-rotated DiffKalmanGate + symmetric prev/curr Gaussian BEV soft mask) per `c:\Users\35370\OneDrive\Desktop\gaussian.txt`
- **Repo**: `https://github.com/cjiayi461-png/Gaussian-STFA` (`main` @ `3a122fb`, SSH remote `git@github.com:cjiayi461-png/Gaussian-STFA.git`).

## Environments & Cloud Resources
- `[Windows]` Local repo: `d:\code\Gaussian-STFA` (no large weights/datasets stored locally).
- `[GCP: gaussian-stfa-l4]` Project `privatenode-us-261130`, Zone `us-west1-a`, Spot `g2-standard-8` -> **`TERMINATED`** (Stage 1 snapshot: `gaussian-stfa-l4-stage1-20261222-1816`).
- `[GCP: gaussian-stfa-l4-s2]` Project `privatenode-us-261130`, Zone `asia-east1-b`, Spot `g2-standard-8` -> **`TERMINATED`** (auto-finished, snapshotted, and shut down at 2026-12-23 15:47 UTC+8).
  - **Full-Suite Snapshot**: **`gaussian-stfa-l4-full-20261223-0746`** (`READY`, 150 GB, `us-west1`; contains all 12 arms: Stage 1 + 5 Gaussian-Loop arms + 4 Gaussian-STFA Stage 2 arms).

## Completed Results: Full 12-Arm Suite (KITTI Car Test, 40 epochs, batch_size=128, seed=42)
### Route A: Gaussian-STFA (All 7 Arms + 3 Causal Direction Interventions)
- **`baseline` (Original STFA)**: CL `69.57 / 80.62`, Mean `1.494 m`, P95 `7.95 m`, SS `83.02 / 91.91`, `40.1 FPS`
- **`local_attn` (Plain local attn, 5x5)**: CL `67.53 / 80.56`, Mean `2.362 m`, P95 `17.73 m`, SS `82.36`, `26.6 FPS`
- **`offset_only` (Learned offset, no kernel, 5x5)**: CL `70.31 / 81.59`, Mean `1.761 m`, P95 `11.07 m`, SS `81.14 / 91.29`, `25.6 FPS`
- **`iso_gaussian` (Isotropic circular Gaussian)**: CL `71.28 / 84.48`, Mean `1.362 m`, P95 `3.57 m`, SS `82.18`, `24.0 FPS`
- **`laplace` (Anisotropic Laplace `-r`)**: CL `67.62 / 78.83`, Mean `2.703 m`, P95 `24.13 m`, SS `83.25 / 92.38`, `24.2 FPS`
- **`wendland` (Anisotropic Wendland C2)**: CL `66.70 / 79.11`, Mean `2.422 m`, P95 `18.39 m`, SS `80.62 / 91.18`, `23.3 FPS`
- **`gaussian` (Anisotropic 2D Gaussian-STFA)** — **CLEAR WINNER**:
  - `none`: **CL `73.17 / 85.05` (+3.60 / +4.43 vs baseline)**, Mean `0.830 m`, P90 `0.512 m`, **P95 `1.36 m`** (nonzero-echo P95 `0.84 m`), SS `80.53 / 91.22`, `24.4 FPS`
  - `iso_area`: CL `73.04 / 84.88`, Mean `1.307 m`, P95 `1.63 m`
  - `rot90`: **CL `70.93 / 82.32` (-2.24 / -2.73)**, Mean `2.019 m`, **P95 `13.22 m`**
  - `shuffle_angle`: **CL `70.99 / 82.41` (-2.19 / -2.64)**, Mean `1.151 m`, **P95 `7.52 m`**

### Route B: Gaussian-Loop / ProbSiamMo (Proposal 3+4, All 5 Arms + RLE Probe)
- `rle_probe_baseline`: Spearman(sigma, err) = `0.639`, Sparse `<20` S/P `50.29 / 63.80`, Zero-echo `24.75 / 29.63`
- `prob_circle_mask`: `none 69.48/81.81` | `fixed_kf 68.78/81.16` | `learned_kf 69.33/81.41`
- `prob_nomask`: `none 68.85/80.45` | `fixed_kf 68.29/79.84` | `learned_kf 68.30/79.96`
- `prob_diag`: `none 68.61/79.63` | `fixed_kf 68.61/79.86` | `learned_kf 68.92/80.14`
- `prob_box_mask`: `none 68.41/79.84` | `fixed_kf 67.79/79.49` | `learned_kf 68.22/79.81`
- `prob_full`: `none 67.84/79.55` | `fixed_kf 67.80/79.58` | `learned_kf 68.12/79.69`

## Ready Next Steps
1. Multi-seed confirmation (2 extra seeds) on `baseline` vs `gaussian` (+ `iso_gaussian`) to lock down variance.
2. Extend `Gaussian-STFA` to KITTI `Pedestrian`, `Van`, `Cyclist` and longer schedule (e.g. 120-200 epochs).

## Ep40 → Ep125 Autonomous Relay Continuation · 2026-12-24 23:02 [Windows -> GCP L4]

- **Weight Slimming (Commit `1606720`)**: `configs/default_runtime.py` updated to `CheckpointHook(interval=10, max_keep_ckpts=2, save_last=True, save_best='precision', rule='greater')`; added `scripts/prune_checkpoints.py` (default dry-run, strictly preserves `best_*.pth`, final epoch, `last_checkpoint`, `ep15/25/30/40/95`) & `tests/test_checkpoint_policy.py` (`CHECKPOINT_POLICY_TESTS_OK`). Drive `Gaussian-STFA/` scanned (0 `.pth` bloat on Drive).
- **Ep40 → Ep125 Scripts (Commit `973e7e4`)**:
  - `scripts/train_ep125_resume.py`: Resumes `baseline` then `gaussian` from `work_dirs/prelim_stage1_e40_s42/{arm}/epoch_40.pth` into isolated `work_dirs/ep125_resume/{arm}` (`batch_size=128`, `seed=42`, identical zero-jump Cosine LR decay `1.0e-4` at Ep41 Step 1 → `1.0e-6` at Ep125, prints/asserts `EP41_STEP1_LR_CHECK`, saves lightweight `milestone_epoch_{80,100}.pth` + `epoch_125.pth` + `best_precision_*.pth`).
  - `scripts/eval_ep125_suite.py`: Full Valid (`17–18`) & Test (`19–20`) evaluation + 4 causal direction interventions on `gaussian_ep125` + Test `#4/#106`, 118-tracklet, zero-echo re-acquisition, and `>2m` excursion recovery frames.
  - `scripts/run_remote_ep125.sh`: Remote `tmux gstfa_125` driver (`ulimit -Sn 65536`, prunes 40ep redundant weights first, runs both arms + eval suite, waits 15 min for Drive pull, then `sudo shutdown -h now`).
- **Active Local Relay Watcher**:
  - **Handoff Verified (`2026-12-24T23:32:47+08:00`)**: Confirmed `siammo-h2-40-1223=TERMINATED` & `GPUS_ALL_REGIONS=0.0/1.0` twice (+60s apart); protected `gaussian-stfa-l4-s2` persistent disk (`autoDelete=false`) + `18h STOP` cap; booted `gaussian-stfa-l4-s2` (`asia-east1-b`, `NVIDIA L4`, `85 GiB / 146 GiB` free after pruning 4 redundant `.pth` = `0.96 GiB` freed, keeping all 24 protected checkpoints including `baseline/best_precision_epoch_30.pth`, `gaussian/best_precision_epoch_25.pth`, all `epoch_40.pth`, `last_checkpoint`; manifest at `reports/remote_40ep_cleanup_dryrun.csv`).
  - **Completed (`2026-12-25 16:26+08:00`) & VM `TERMINATED`**: Both `baseline` and `gaussian` finished `Ep40 → Ep125` + full `eval_ep125_suite.py`, wrote `COMPLETE_EP125.json` on the `autoDelete=false` persistent disk, and cleanly auto-shutdown (`gaussian-stfa-l4-s2` confirmed `TERMINATED`, global GPU `0/1`).
  - **Final Ep125 Verdict (`reports/Gaussian_STFA_Ep125_Report.md`, synced to Drive `Gaussian-STFA/ep125_20261224/reports/`)**:
    - Test `19–20` fixed Ep125: **`baseline_ep125` `73.52 / 84.25`** (Mean `0.814m`, P95 `3.77m`, 118-tracklet `76.07 / 87.33`, `78.2 FPS`) decisively beats **`gaussian_ep125` `71.91 / 82.57`** (Mean `1.152m`, P95 `10.83m`, 118-tracklet `74.33 / 85.50`, `43.2 FPS`) by **`+1.61 / +1.68 pp`**. `baseline_ep80` reached **`74.71 / 86.80`** (P95 `0.87m`, NZ-P95 `0.69m`). `gaussian` only led on Valid (`76.43` vs `74.86`, overfitting Valid).
    - Causal direction interventions on `gaussian_ep125` (Valid & Test): `none / iso_area / rot90 / shuffle_angle` differ by **≤ `0.08 pp`** on Valid and **≤ `0.01 pp`** on Test (`71.90 / 71.89 / 71.91 / 71.89`; removing orientation even reduced Test P95 from `10.78m` to `8.69m`) -> **zero causal effect of anisotropic orientation at convergence**.
    - Full JSON/CSVs + `epoch_125.pth` & `best_*.pth` remain intact on the stopped `gaussian-stfa-l4-s2` persistent disk (not re-booted without user confirmation).
