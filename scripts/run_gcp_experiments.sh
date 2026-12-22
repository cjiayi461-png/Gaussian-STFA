#!/usr/bin/env bash
set -euo pipefail

# Resumable GCP / Linux GPU experiment runner for Gaussian-STFA preliminary study.
# Usage:
#   export KITTI_DATA_DIR=/path/to/kitti
#   bash scripts/run_gcp_experiments.sh [EPOCHS] [BATCH_SIZE] [stage1|all]
#
# Modes:
#   stage1 (default): baseline, offset_only, gaussian (+ 4 causal direction interventions)
#   all             : baseline, local_attn, offset_only, iso_gaussian, gaussian, laplace, wendland
#
# Recommended inside tmux:
#   tmux new -s gstfa "KITTI_DATA_DIR=/data/kitti bash scripts/run_gcp_experiments.sh 40 128 stage1 2>&1 | tee gcp_run.log"

EPOCHS="${1:-40}"
BATCH_SIZE="${2:-128}"
STAGE="${3:-stage1}"
SEED="${SEED:-42}"
WORK_ROOT="${WORK_ROOT:-./work_dirs/prelim_${STAGE}_e${EPOCHS}_s${SEED}}"

if [[ -z "${KITTI_DATA_DIR:-}" ]]; then
  echo "ERROR: Please set KITTI_DATA_DIR=/path/to/kitti (containing calib/, label_02/, velodyne/)"
  exit 1
fi

export SIAMMO_BATCH_SIZE="${BATCH_SIZE}"
mkdir -p "${WORK_ROOT}/reports"

if [[ "${STAGE}" == "stage1" ]]; then
  ARMS=("baseline" "offset_only" "gaussian")
elif [[ "${STAGE}" == "all" ]]; then
  ARMS=("baseline" "local_attn" "offset_only" "iso_gaussian" "gaussian" "laplace" "wendland")
else
  echo "ERROR: Unknown stage '${STAGE}'. Use 'stage1' or 'all'."
  exit 1
fi

echo "============================================================"
echo "Gaussian-STFA Preliminary Experiment Suite (${STAGE})"
echo "KITTI_DATA_DIR=${KITTI_DATA_DIR}"
echo "EPOCHS=${EPOCHS} | BATCH_SIZE=${BATCH_SIZE} | SEED=${SEED}"
echo "ARMS=${ARMS[*]}"
echo "WORK_ROOT=${WORK_ROOT}"
echo "============================================================"

# Step 0: Verify module math & gradients
python3 tests/test_gaussian_stfa.py

for arm in "${ARMS[@]}"; do
  CFG="configs/gaussian_stfa/kitti_car_${arm}.py"
  WDIR="${WORK_ROOT}/${arm}"
  echo ""
  echo ">>> [TRAIN] arm=${arm} | cfg=${CFG} | work_dir=${WDIR}"

  RESUME_FLAG=""
  if [[ -f "${WDIR}/last_checkpoint" ]]; then
    echo "    Found existing checkpoint in ${WDIR}, resuming..."
    RESUME_FLAG="--resume"
  fi

  python3 train.py "${CFG}" \
    --work-dir "${WDIR}" \
    --seed "${SEED}" \
    ${RESUME_FLAG} \
    --cfg-options "train_cfg.max_epochs=${EPOCHS}"

  # Pick best checkpoint if available, else latest
  CKPT=$(ls -t "${WDIR}"/best_*.pth 2>/dev/null | head -n 1 || true)
  if [[ -z "${CKPT}" && -f "${WDIR}/last_checkpoint" ]]; then
    CKPT=$(cat "${WDIR}/last_checkpoint")
  fi

  if [[ -n "${CKPT}" ]]; then
    echo ">>> [EVAL] arm=${arm} | ckpt=${CKPT}"
    if [[ "${arm}" == "gaussian" ]]; then
      python3 eval_ablation.py "${CFG}" "${CKPT}" \
        --split test \
        --interventions none iso_area rot90 shuffle_angle \
        --out "${WORK_ROOT}/reports/${arm}_test_interventions.json"
    else
      python3 eval_ablation.py "${CFG}" "${CKPT}" \
        --split test \
        --interventions none \
        --out "${WORK_ROOT}/reports/${arm}_test.json"
    fi
  fi
done

echo ""
echo "============================================================"
echo "Stage '${STAGE}' finished! Reports saved under ${WORK_ROOT}/reports/"
echo "============================================================"
