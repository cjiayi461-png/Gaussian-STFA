#!/usr/bin/env bash
set -euo pipefail

# Autonomous resumable GCP L4 full experiment suite:
#   Part 1: Proposal 3+4 (Gaussian-Loop / ProbSiamMo)
#           - Stage 0 RLE probe on existing baseline checkpoint
#           - 5 arms: prob_full, prob_nomask, prob_diag, prob_box_mask, prob_circle_mask
#           - Each evaluated across filter modes: none, fixed_kf, learned_kf
#   Part 2: Remaining Gaussian-STFA ablations (fills every cell of Gaussian-STFA.md)
#           - 4 arms: local_attn, iso_gaussian, laplace, wendland
#   Finalize: Archive reports/logs, create GCP disk snapshot in us-west1, and shutdown VM.

EPOCHS="${1:-40}"
BATCH_SIZE="${2:-128}"
SEED="${SEED:-42}"
ZONE="${ZONE:-$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone | awk -F/ '{print $NF}')}"
INSTANCE="${INSTANCE:-$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name)}"
AUTO_SNAPSHOT_SHUTDOWN="${AUTO_SNAPSHOT_SHUTDOWN:-1}"

REPO_DIR="/home/cjiayi461_gmail_com/Gaussian-STFA"
STAGE1_ROOT="${REPO_DIR}/work_dirs/prelim_stage1_e40_s42"
LOOP_ROOT="${REPO_DIR}/work_dirs/gaussian_loop_e${EPOCHS}_s${SEED}"
STFA2_ROOT="${REPO_DIR}/work_dirs/gaussian_stfa_stage2_e${EPOCHS}_s${SEED}"

export SIAMMO_BATCH_SIZE="${BATCH_SIZE}"
export KITTI_DATA_DIR="${KITTI_DATA_DIR:-/home/cjiayi461_gmail_com/data/kitti/training}"

mkdir -p "${LOOP_ROOT}/reports" "${STFA2_ROOT}/reports"

echo "============================================================"
echo "[FULL SUITE] Started at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "EPOCHS=${EPOCHS} | BATCH_SIZE=${BATCH_SIZE} | SEED=${SEED}"
echo "KITTI_DATA_DIR=${KITTI_DATA_DIR}"
echo "============================================================"

cd "${REPO_DIR}"

# Pre-flight verification on L4
python3 tests/test_gaussian_loop.py
python3 tests/test_gaussian_stfa.py

# ------------------------------------------------------------
# Part 1A: Stage 0 RLE Uncertainty Probe on saved baseline ckpt
# ------------------------------------------------------------
BASE_CKPT=$(ls -t "${STAGE1_ROOT}/baseline"/best_*.pth 2>/dev/null | head -n 1 || true)
PROBE_OUT="${LOOP_ROOT}/reports/rle_probe_baseline.json"
if [[ -n "${BASE_CKPT}" && ! -f "${PROBE_OUT}" ]]; then
  echo ""
  echo ">>> [STAGE 0 RLE PROBE] ckpt=${BASE_CKPT}"
  python3 eval_gaussian_loop.py \
    configs/gaussian_stfa/kitti_car_baseline.py \
    "${BASE_CKPT}" \
    --split test \
    --rle-probe \
    --out "${PROBE_OUT}"
fi

# ------------------------------------------------------------
# Part 1B: Gaussian-Loop (Proposal 3+4) 5 Arms
# ------------------------------------------------------------
LOOP_ARMS=("prob_full" "prob_nomask" "prob_diag" "prob_box_mask" "prob_circle_mask")

for arm in "${LOOP_ARMS[@]}"; do
  CFG="configs/gaussian_loop/kitti_car_${arm}.py"
  WDIR="${LOOP_ROOT}/${arm}"
  REPORT="${LOOP_ROOT}/reports/${arm}_test_sweep.json"

  if [[ -f "${REPORT}" ]]; then
    echo ">>> [SKIP] ${arm} already completed (${REPORT})"
    continue
  fi

  echo ""
  echo ">>> [TRAIN LOOP] arm=${arm} | cfg=${CFG} | work_dir=${WDIR}"
  RESUME_FLAG=""
  if [[ -f "${WDIR}/last_checkpoint" ]]; then
    echo "    Resuming from ${WDIR}/last_checkpoint"
    RESUME_FLAG="--resume"
  fi

  python3 train.py "${CFG}" \
    --work-dir "${WDIR}" \
    --seed "${SEED}" \
    ${RESUME_FLAG} \
    --cfg-options "train_cfg.max_epochs=${EPOCHS}"

  CKPT=$(ls -t "${WDIR}"/best_*.pth 2>/dev/null | head -n 1 || true)
  if [[ -z "${CKPT}" && -f "${WDIR}/last_checkpoint" ]]; then
    CKPT=$(cat "${WDIR}/last_checkpoint")
  fi

  if [[ -n "${CKPT}" ]]; then
    echo ">>> [EVAL LOOP] arm=${arm} | ckpt=${CKPT}"
    python3 eval_gaussian_loop.py "${CFG}" "${CKPT}" \
      --split test \
      --filter-modes none fixed_kf learned_kf \
      --out "${REPORT}"
  fi
done

# ------------------------------------------------------------
# Part 2: Remaining Gaussian-STFA Ablation Arms
# ------------------------------------------------------------
STFA_ARMS=("local_attn" "iso_gaussian" "laplace" "wendland")

for arm in "${STFA_ARMS[@]}"; do
  CFG="configs/gaussian_stfa/kitti_car_${arm}.py"
  WDIR="${STFA2_ROOT}/${arm}"
  REPORT="${STFA2_ROOT}/reports/${arm}_test.json"

  if [[ -f "${REPORT}" ]]; then
    echo ">>> [SKIP] ${arm} already completed (${REPORT})"
    continue
  fi

  echo ""
  echo ">>> [TRAIN STFA-2] arm=${arm} | cfg=${CFG} | work_dir=${WDIR}"
  RESUME_FLAG=""
  if [[ -f "${WDIR}/last_checkpoint" ]]; then
    echo "    Resuming from ${WDIR}/last_checkpoint"
    RESUME_FLAG="--resume"
  fi

  python3 train.py "${CFG}" \
    --work-dir "${WDIR}" \
    --seed "${SEED}" \
    ${RESUME_FLAG} \
    --cfg-options "train_cfg.max_epochs=${EPOCHS}"

  CKPT=$(ls -t "${WDIR}"/best_*.pth 2>/dev/null | head -n 1 || true)
  if [[ -z "${CKPT}" && -f "${WDIR}/last_checkpoint" ]]; then
    CKPT=$(cat "${WDIR}/last_checkpoint")
  fi

  if [[ -n "${CKPT}" ]]; then
    echo ">>> [EVAL STFA-2] arm=${arm} | ckpt=${CKPT}"
    python3 eval_ablation.py "${CFG}" "${CKPT}" \
      --split test \
      --interventions none \
      --out "${REPORT}"
  fi
done

# ------------------------------------------------------------
# Finalize: Archive reports, create GCP snapshot, and shutdown
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo "[FINALIZE] All experiments completed at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
mkdir -p "${REPO_DIR}/saved_full_suite"
cp -rf "${STAGE1_ROOT}/reports" "${REPO_DIR}/saved_full_suite/stage1_reports" 2>/dev/null || true
cp -rf "${LOOP_ROOT}/reports" "${REPO_DIR}/saved_full_suite/gaussian_loop_reports" 2>/dev/null || true
cp -rf "${STFA2_ROOT}/reports" "${REPO_DIR}/saved_full_suite/gaussian_stfa_stage2_reports" 2>/dev/null || true
cp -f "${REPO_DIR}/gcp_full_suite.log" "${REPO_DIR}/saved_full_suite/" 2>/dev/null || true
tar -czf "${REPO_DIR}/saved_full_suite_bundle.tar.gz" -C "${REPO_DIR}" saved_full_suite 2>/dev/null || true

{
  echo "FINISHED_AT_UTC=$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  ls -la "${LOOP_ROOT}/reports" 2>/dev/null || true
  ls -la "${STFA2_ROOT}/reports" 2>/dev/null || true
} > "${REPO_DIR}/FULL_SUITE_DONE.txt"

sync

if [[ "${AUTO_SNAPSHOT_SHUTDOWN}" == "1" ]]; then
  SNAP_NAME="gaussian-stfa-l4-full-$(date -u '+%Y%m%d-%H%M')"
  echo "[FINALIZE] Creating GCP snapshot ${SNAP_NAME} in us-west1 ..."
  gcloud compute disks snapshot "${INSTANCE}" \
    --zone="${ZONE}" \
    --snapshot-names="${SNAP_NAME}" \
    --storage-location=us-west1 \
    --description="Gaussian-Loop (Proposal 3+4) + complete Gaussian-STFA ablations (40ep KITTI Car)" || \
    echo "[WARN] Snapshot command failed; disk still preserved on shutdown."
  echo "SNAPSHOT_NAME=${SNAP_NAME}" >> "${REPO_DIR}/FULL_SUITE_DONE.txt"
  sync
  echo "[FINALIZE] Shutting down VM to stop billing..."
  sudo shutdown -h now
fi
