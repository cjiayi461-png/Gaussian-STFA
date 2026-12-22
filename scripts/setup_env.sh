#!/usr/bin/env bash
set -euo pipefail

# Setup script for Linux GPU environments (GCP VM / Google Colab)
# Usage: bash scripts/setup_env.sh [cu118|cu121]

CUDA_TAG="${1:-cu118}"
echo "[Gaussian-STFA] Setting up environment for CUDA_TAG=${CUDA_TAG}"

python3 -V
nvidia-smi || true

pip install -U pip wheel setuptools

# Install OpenMMLab + spconv + 3DSOT dependencies
pip install openmim
mim install "mmengine==0.10.4"
mim install "mmcv>=2.0.0,<2.2.0"
mim install "mmdet>=3.0.0,<3.4.0"
mim install "mmdet3d>=1.1.0,<1.5.0"

if [[ "${CUDA_TAG}" == "cu121" ]]; then
  pip install spconv-cu120 || pip install spconv-cu121
else
  pip install spconv-cu118
fi

pip install pyquaternion shapely torchmetrics nuscenes-devkit pandas tensorboard

echo "[Gaussian-STFA] Running unit tests..."
python3 tests/test_gaussian_stfa.py
echo "[Gaussian-STFA] Environment setup complete."
