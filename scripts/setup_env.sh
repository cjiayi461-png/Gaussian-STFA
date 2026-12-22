#!/usr/bin/env bash
set -euo pipefail

# Setup script for Linux GPU environments (Google Colab Python 3.10-3.13 / GCP VM)
# Usage:
#   bash scripts/setup_env.sh                # Pure-PyTorch VoxelNet backend (fast, works on Colab Py3.13+)
#   bash scripts/setup_env.sh cu118 --spconv # Optional: also try installing mmcv/mmdet3d/spconv

CUDA_TAG="${1:-cu121}"
WITH_SPCONV="${2:-}"
echo "[Gaussian-STFA] Setting up environment (CUDA_TAG=${CUDA_TAG}, WITH_SPCONV=${WITH_SPCONV:-no})"

python3 -V
nvidia-smi || true

# Core pure-Python / wheel-friendly dependencies (works cleanly on Python 3.9 - 3.13)
pip install -q "mmengine>=0.10.4" pyquaternion shapely torchmetrics pandas scipy tensorboard

# Optional: nuscenes-devkit (only needed for NuScenes dataset, not KITTI)
pip install -q nuscenes-devkit || echo "[WARN] nuscenes-devkit skipped (not required for KITTI)"

if [[ "${WITH_SPCONV}" == "--spconv" ]]; then
  echo "[Gaussian-STFA] Attempting optional OpenMMLab + spconv installation..."
  pip install -q openmim
  mim install "mmcv>=2.0.0,<2.2.0" || echo "[WARN] mmcv install failed; will use pure-PyTorch DenseEncoder fallback."
  mim install "mmdet>=3.0.0,<3.4.0" || true
  mim install "mmdet3d>=1.1.0,<1.5.0" || true
  if [[ "${CUDA_TAG}" == "cu121" ]]; then
    pip install -q spconv-cu120 || pip install -q spconv-cu121 || true
  else
    pip install -q spconv-cu118 || true
  fi
fi

echo "[Gaussian-STFA] Running unit & end-to-end smoke tests..."
python3 tests/test_gaussian_stfa.py
echo "[Gaussian-STFA] Environment setup complete."
