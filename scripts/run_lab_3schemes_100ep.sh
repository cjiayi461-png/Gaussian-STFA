#!/usr/bin/env bash
# Isolated, multi-user-safe 100-epoch runner for Gaussian-STFA v2 (Schemes 1, 2, 3) on Lab Server.
#
# Retention & Analysis guarantees:
#   - Saves ONLY lightweight milestones at Ep40, Ep60, Ep80 + best_precision (+ last.pth for crash resume).
#   - Evaluates Ep40, Ep60, Ep80, and Best on Valid (17-18) & Test (19-20), running 4-way causal direction
#     interventions & per-frame CSV exports on Ep80 and Best.
#   - Automatically generates analysis CSV tables (curves, main, causal, tracklet anatomy, density bins),
#     4 publication-ready PNG figures, and Three_Schemes_Analysis_Report.md.
#
# Usage example (inside tmux):
#   GPU_ID=0 KITTI_DATA_DIR=/path/to/kitti/training PYTHON_BIN=/path/to/conda/envs/siammo/bin/python \
#     bash scripts/run_lab_3schemes_100ep.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

: "${GPU_ID:?ERROR: Please explicitly set GPU_ID (e.g. GPU_ID=0) to avoid disturbing labmates!}"
: "${KITTI_DATA_DIR:?ERROR: Please set KITTI_DATA_DIR=/path/to/kitti/training}"
PYTHON_BIN="${PYTHON_BIN:-python}"
WORK_ROOT="${WORK_ROOT:-${REPO_ROOT}/work_dirs/schemes_100ep}"
BATCH_SIZE="${SIAMMO_BATCH_SIZE:-128}"
SEED="${SEED:-42}"
NUM_THREADS="${OMP_NUM_THREADS:-4}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export KITTI_DATA_DIR
export SIAMMO_BATCH_SIZE="${BATCH_SIZE}"
export OMP_NUM_THREADS="${NUM_THREADS}"
export MKL_NUM_THREADS="${NUM_THREADS}"

ulimit -Sn 65536 2>/dev/null || true

echo "============================================================"
echo "[LabRunner] Host       : $(hostname) (user: $(whoami))"
echo "[LabRunner] GPU_ID     : ${GPU_ID} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
echo "[LabRunner] PYTHON_BIN : ${PYTHON_BIN}"
echo "[LabRunner] KITTI_DIR  : ${KITTI_DATA_DIR}"
echo "[LabRunner] WORK_ROOT  : ${WORK_ROOT}"
echo "[LabRunner] BATCH_SIZE : ${BATCH_SIZE} | SEED=${SEED}"
echo "============================================================"

# 1. Multi-user GPU occupancy safety check
if command -v nvidia-smi >/dev/null 2>&1; then
  USED_MIB="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  echo "[LabRunner] Physical GPU ${GPU_ID} current memory used: ${USED_MIB} MiB"
  if [[ "${ALLOW_SHARED_GPU:-0}" != "1" ]] && [[ -n "${USED_MIB}" ]] && (( USED_MIB > 1000 )); then
    echo "[ABORT] GPU ${GPU_ID} is currently in use (${USED_MIB} MiB > 1000 MiB). Set ALLOW_SHARED_GPU=1 only if intentional."
    exit 1
  fi
fi

# 2. Disk space pre-check (require at least 10 GiB free)
mkdir -p "${WORK_ROOT}/eval_json" "${WORK_ROOT}/per_frame" "${WORK_ROOT}/logs"
FREE_KB="$(df -Pk "${WORK_ROOT}" | awk 'NR==2 {print $4}')"
echo "[LabRunner] Free disk on WORK_ROOT: $((FREE_KB / 1024 / 1024)) GiB"
if (( FREE_KB < 10485760 )); then
  echo "[ABORT] Less than 10 GiB free disk space at ${WORK_ROOT}."
  exit 1
fi

# 3. Pre-flight unit tests
echo "[LabRunner] Running pre-flight unit tests..."
"${PYTHON_BIN}" -B tests/test_checkpoint_policy.py
"${PYTHON_BIN}" -B tests/test_gaussian_stfa.py
"${PYTHON_BIN}" -B tests/test_three_schemes.py

ARMS=(
  "scheme2_s0_cosine:configs/gaussian_stfa_v2/kitti_car_scheme2_s0_cosine_100ep.py"
  "scheme1_rigid_geo:configs/gaussian_stfa_v2/kitti_car_scheme1_rigid_geo_100ep.py"
  "scheme3_sparse_gmm:configs/gaussian_stfa_v2/kitti_car_scheme3_sparse_gmm_100ep.py"
)

# 4. Sequential 100-epoch training + Ep40/60/80/Best evaluation
for entry in "${ARMS[@]}"; do
  ARM="${entry%%:*}"
  CFG="${entry#*:}"
  ARM_DIR="${WORK_ROOT}/${ARM}"
  mkdir -p "${ARM_DIR}"

  if [[ -f "${ARM_DIR}/epoch_100.pth" ]]; then
    echo "[LabRunner] ${ARM} already finished (epoch_100.pth present), skipping training."
  else
    RESUME_FLAG=()
    if [[ -f "${ARM_DIR}/last_checkpoint" ]]; then
      echo "[LabRunner] Resuming ${ARM} from last_checkpoint..."
      RESUME_FLAG=(--resume)
    fi
    echo "[LabRunner] >>> Training ${ARM} (100 epochs, saving 40/60/80 + best) with ${CFG} ..."
    "${PYTHON_BIN}" -u train.py "${CFG}" \
      --work-dir "${ARM_DIR}" \
      --seed "${SEED}" \
      "${RESUME_FLAG[@]}" \
      2>&1 | tee -a "${WORK_ROOT}/logs/train_${ARM}.log"
  fi

  # Evaluate Ep40, Ep60, Ep80, and Best checkpoints
  while IFS=$'\t' read -r CK_TAG CK_PATH; do
    [[ -z "${CK_TAG}" || -z "${CK_PATH}" ]] && continue

    # Full 4-way causal interventions + per-frame export on ep80 and best; fast 'none' on ep40 and ep60
    if [[ "${CK_TAG}" == "ep80" || "${CK_TAG}" == "best" ]]; then
      IVS=(none iso_area rot90 shuffle_angle)
      PF_VAL=(--save-per-frame "${WORK_ROOT}/per_frame/${ARM}_${CK_TAG}_val_per_frame.csv")
      PF_TEST=(--save-per-frame "${WORK_ROOT}/per_frame/${ARM}_${CK_TAG}_test_per_frame.csv")
    else
      IVS=(none)
      PF_VAL=()
      PF_TEST=()
    fi

    OUT_VAL="${WORK_ROOT}/eval_json/${ARM}_${CK_TAG}_val.json"
    if [[ ! -f "${OUT_VAL}" ]]; then
      "${PYTHON_BIN}" -u eval_ablation.py "${CFG}" "${CK_PATH}" \
        --split val \
        --interventions "${IVS[@]}" \
        --seed "${SEED}" \
        --out "${OUT_VAL}" \
        "${PF_VAL[@]}" \
        2>&1 | tee -a "${WORK_ROOT}/logs/eval_${ARM}.log"
    fi

    OUT_TEST="${WORK_ROOT}/eval_json/${ARM}_${CK_TAG}_test.json"
    if [[ ! -f "${OUT_TEST}" ]]; then
      "${PYTHON_BIN}" -u eval_ablation.py "${CFG}" "${CK_PATH}" \
        --split test \
        --interventions "${IVS[@]}" \
        --seed "${SEED}" \
        --out "${OUT_TEST}" \
        "${PF_TEST[@]}" \
        2>&1 | tee -a "${WORK_ROOT}/logs/eval_${ARM}.log"
    fi
  done < <("${PYTHON_BIN}" scripts/eval_3schemes_suite.py --mode resolve-ckpts --work-dir "${ARM_DIR}")
done

# 5. Generate full analysis tables, 4 PNG figures, and Markdown report
"${PYTHON_BIN}" scripts/analyze_3schemes.py --work-root "${WORK_ROOT}"

echo "[LabRunner] ALL THREE SCHEMES COMPLETED! Report: ${WORK_ROOT}/analysis/Three_Schemes_Analysis_Report.md"
