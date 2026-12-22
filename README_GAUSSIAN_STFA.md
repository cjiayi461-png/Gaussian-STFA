# Gaussian-STFA on SiamMo (Preliminary Experiment Codebase)

Built directly on upstream **SiamMo** commit `df0e104328f7efdd4a442484a344f204d0c82e90`.

## What Was Added
1. **`models/gaussian_stfa.py` (`GaussianSTFA` & `SpatialLocalMatcher`)**:
   - Preserves SiamMo's shared `VoxelNet` backbone, `SimpleHead` + `RLELoss`, input cropping, and original `STFA` layers (`conv1`, `conv2`, `fuse1`, `fuse2`, `fuse3`).
   - Coarse-to-fine local BEV matching across all 3 scales (`s2 -> s1 -> s0`) in **metric coordinates (meters)**.
   - Anisotropic 2D covariance `Sigma = R(theta) diag(a^2, b^2) R(theta)^T + eps*I` with cell-resolution-bounded axes and **Cholesky triangular solve** (no explicit inverse).
   - Explicit **no-match** option (maps to zero vector) and **zero-initialized residual injection** back into the original concatenated STFA channels (step-0 identical to baseline STFA).
   - Built-in diagnostics (`no_match_rate`, `axis_sat_high`, `axis_sat_low`, `anisotropy_ratio`, `offset_norm_m`).
   - Supports all 6 comparison arms sharing the same `K x K` candidate budget (`gaussian`, `iso_gaussian`, `laplace`, `wendland`, `local_attn`, `offset_only`) plus evaluation-time causal direction interventions (`none`, `iso_area`, `rot90`, `shuffle_angle`).
2. **`datasets/sampler.py` (`TrainSampler`, `siammo_collate_fn`) & `train.py`**:
   - Completes the training pipeline (upstream SiamMo only released `TestSampler` and `test.py`).
   - Single-GPU `SyncBatchNorm` fallback + `GaussianSTFADiagHook`.
3. **`eval_ablation.py`**:
   - Reports closed-loop tracking (`Success`, `Precision`, `P90/P95` tail error, `FPS/latency`), identical-input single-step localization, zero-target-echo vs non-zero-echo breakdown, Gaussian diagnostics, and causal direction interventions on the same trained checkpoint.
4. **Colab & GCP Runners**:
   - `notebooks/Gaussian_STFA_Colab.ipynb`
   - `scripts/setup_env.sh`
   - `scripts/run_gcp_experiments.sh`

## Quick Start

### 1. Local Verification (No KITTI required)
```bash
python tests/test_gaussian_stfa.py
```

### 2. GCP / Linux GPU
```bash
bash scripts/setup_env.sh cu118   # or cu121
export KITTI_DATA_DIR=/path/to/kitti
tmux new -s gstfa "bash scripts/run_gcp_experiments.sh 60 64 2>&1 | tee gcp_run.log"
```

### 3. Google Colab
Open `notebooks/Gaussian_STFA_Colab.ipynb` in Colab (L4 / A100 / T4 GPU), mount Google Drive, set `KITTI_DATA_DIR`, and run cells top-to-bottom.

## Comparison Matrix (`configs/gaussian_stfa/`)
| Arm | Config | Purpose |
|---|---|---|
| Baseline | `kitti_car_baseline.py` | Original SiamMo `STFA` |
| Plain local attention | `kitti_car_local_attn.py` | Shared `5x5` budget, no offset, no Gaussian |
| Offset only | `kitti_car_offset_only.py` | Learned offset without Gaussian kernel |
| Isotropic Gaussian | `kitti_car_iso_gaussian.py` | Circular kernel control |
| **Gaussian-STFA** | `kitti_car_gaussian.py` | Full anisotropic 2D Gaussian + direction interventions (`iso_area`, `rot90`, `shuffle_angle`) |
| Laplace kernel | `kitti_car_laplace.py` | Kernel shape control (`-r`) |
| Wendland kernel | `kitti_car_wendland.py` | Compact-support kernel control |
