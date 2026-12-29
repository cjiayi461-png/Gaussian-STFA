#!/usr/bin/env bash
# Isolated, multi-user-safe 100-epoch runner for Front-End 3D Gaussian 4-Arm Ablation (retaining STFA & Head).
#
# Does NOT touch or overlap with V2 (`work_dirs/schemes_100ep`)!
# Writes to isolated `work_dirs/frontend_3dgs_<category>_100ep`.
#
# Usage (inside tmux on an idle GPU):
#   GPU_ID=1 CATEGORY=car KITTI_DATA_DIR=/path/to/kitti/training PYTHON_BIN=/path/to/siammo/bin/python \
#     bash scripts/run_lab_frontend_3dgs.sh
#   (Set CATEGORY=ped / van / cyc, CATEGORY=both for car+ped, or CATEGORY=all for all 4 KITTI classes.)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

: "${GPU_ID:?ERROR: Please explicitly set GPU_ID (e.g. GPU_ID=1) to avoid disturbing running jobs!}"
: "${KITTI_DATA_DIR:?ERROR: Please set KITTI_DATA_DIR=/path/to/kitti/training}"
CATEGORY="${CATEGORY:-car}"
PYTHON_BIN="${PYTHON_BIN:-python}"
BATCH_SIZE="${SIAMMO_BATCH_SIZE:-128}"
SEED="${SEED:-42}"
NUM_THREADS="${OMP_NUM_THREADS:-4}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export KITTI_DATA_DIR
export SIAMMO_BATCH_SIZE="${BATCH_SIZE}"
export OMP_NUM_THREADS="${NUM_THREADS}"
export MKL_NUM_THREADS="${NUM_THREADS}"

ulimit -Sn 65536 2>/dev/null || true

# 1. Multi-user GPU occupancy safety check
if command -v nvidia-smi >/dev/null 2>&1; then
  USED_MIB="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  echo "[FE-Runner] Physical GPU ${GPU_ID} current memory used: ${USED_MIB} MiB"
  if [[ "${ALLOW_SHARED_GPU:-0}" != "1" ]] && [[ -n "${USED_MIB}" ]] && (( USED_MIB > 1000 )); then
    echo "[ABORT] GPU ${GPU_ID} is currently in use (${USED_MIB} MiB > 1000 MiB). Refusing to disturb running job!"
    exit 1
  fi
fi

# 2. Pre-flight unit tests
echo "[FE-Runner] Running pre-flight unit tests..."
"${PYTHON_BIN}" -B tests/test_frontend_3dgs.py

run_category() {
  local CAT="$1"
  local WORK_ROOT="${WORK_ROOT_OVERRIDE:-${REPO_ROOT}/work_dirs/frontend_3dgs_${CAT}_100ep}"
  mkdir -p "${WORK_ROOT}/eval_json" "${WORK_ROOT}/per_frame" "${WORK_ROOT}/probes" "${WORK_ROOT}/logs"

  local FREE_KB
  FREE_KB="$(df -Pk "${WORK_ROOT}" | awk 'NR==2 {print $4}')"
  if (( FREE_KB < 10485760 )); then
    echo "[ABORT] Less than 10 GiB free disk space at ${WORK_ROOT}."
    exit 1
  fi

  local ARMS=(
    "arm0_hard_mean:configs/frontend_3dgs/kitti_${CAT}_arm0_hard_mean.py"
    "arm1_ctrl_a_geom:configs/frontend_3dgs/kitti_${CAT}_arm1_ctrl_a_geom.py"
    "arm2_ctrl_b0_trilinear:configs/frontend_3dgs/kitti_${CAT}_arm2_ctrl_b0_trilinear.py"
    "arm3_method_b_3dgs:configs/frontend_3dgs/kitti_${CAT}_arm3_method_b_3dgs.py"
  )

  for entry in "${ARMS[@]}"; do
    local ARM="${entry%%:*}"
    local CFG="${entry#*:}"
    local ARM_DIR="${WORK_ROOT}/${ARM}"
    mkdir -p "${ARM_DIR}"

    if [[ -f "${ARM_DIR}/epoch_100.pth" ]]; then
      echo "[FE-Runner] [${CAT}] ${ARM} already finished (epoch_100.pth), skipping training."
    else
      local RESUME_FLAG=()
      if [[ -f "${ARM_DIR}/last_checkpoint" ]]; then
        RESUME_FLAG=(--resume)
      fi
      echo "[FE-Runner] >>> [${CAT}] Training ${ARM} (100ep, saving 40/60/80 + best) ..."
      "${PYTHON_BIN}" -u train.py "${CFG}" \
        --work-dir "${ARM_DIR}" \
        --seed "${SEED}" \
        "${RESUME_FLAG[@]}" \
        2>&1 | tee -a "${WORK_ROOT}/logs/train_${ARM}.log"
    fi

    while IFS=$'\t' read -r CK_TAG CK_PATH; do
      [[ -z "${CK_TAG}" || -z "${CK_PATH}" ]] && continue
      local PF_VAL=()
      local PF_TEST=()
      if [[ "${CK_TAG}" == "ep80" || "${CK_TAG}" == "ep100" || "${CK_TAG}" == "best" ]]; then
        PF_VAL=(--save-per-frame "${WORK_ROOT}/per_frame/${ARM}_${CK_TAG}_val_per_frame.csv")
        PF_TEST=(--save-per-frame "${WORK_ROOT}/per_frame/${ARM}_${CK_TAG}_test_per_frame.csv")
      fi

      local OUT_VAL="${WORK_ROOT}/eval_json/${ARM}_${CK_TAG}_val.json"
      if [[ ! -f "${OUT_VAL}" ]]; then
        "${PYTHON_BIN}" -u eval_ablation.py "${CFG}" "${CK_PATH}" \
          --split val --seed "${SEED}" --out "${OUT_VAL}" "${PF_VAL[@]}" \
          2>&1 | tee -a "${WORK_ROOT}/logs/eval_${ARM}.log"
      fi

      local OUT_TEST="${WORK_ROOT}/eval_json/${ARM}_${CK_TAG}_test.json"
      if [[ ! -f "${OUT_TEST}" ]]; then
        "${PYTHON_BIN}" -u eval_ablation.py "${CFG}" "${CK_PATH}" \
          --split test --seed "${SEED}" --out "${OUT_TEST}" "${PF_TEST[@]}" \
          2>&1 | tee -a "${WORK_ROOT}/logs/eval_${ARM}.log"
      fi

      if [[ "${CK_TAG}" == "best" ]]; then
        local OUT_SYN="${WORK_ROOT}/probes/synthetic_${ARM}_best.json"
        if [[ ! -f "${OUT_SYN}" ]]; then
          "${PYTHON_BIN}" scripts/probe_frontend_3dgs.py synthetic-probe \
            --config "${CFG}" --checkpoint "${CK_PATH}" --seed "${SEED}" --out "${OUT_SYN}"
        fi
      fi
    done < <("${PYTHON_BIN}" scripts/eval_3schemes_suite.py --mode resolve-ckpts --work-dir "${ARM_DIR}")

    local OUT_V3A="${WORK_ROOT}/probes/val_3anchor_selection_${ARM}.json"
    if [[ ! -f "${OUT_V3A}" ]]; then
      "${PYTHON_BIN}" scripts/probe_frontend_3dgs.py val-3anchor \
        --config "${CFG}" --work-dir "${ARM_DIR}" --arm "${ARM}" --seed "${SEED}" --out "${OUT_V3A}"
    fi
  done

  # Counterfactual 7-DoF box axis-replacement attribution: Method-B vs Orig & Method-B vs Trilinear
  local CAND_CSV="${WORK_ROOT}/per_frame/arm3_method_b_3dgs_best_test_per_frame.csv"
  local BASE0_CSV="${WORK_ROOT}/per_frame/arm0_hard_mean_best_test_per_frame.csv"
  local BASE2_CSV="${WORK_ROOT}/per_frame/arm2_ctrl_b0_trilinear_best_test_per_frame.csv"
  if [[ ! -f "${WORK_ROOT}/probes/box_decompose_3dgs_vs_orig.json" && -f "${CAND_CSV}" && -f "${BASE0_CSV}" ]]; then
    "${PYTHON_BIN}" scripts/probe_frontend_3dgs.py box-decompose \
      --base-csv "${BASE0_CSV}" --cand-csv "${CAND_CSV}" \
      --out "${WORK_ROOT}/probes/box_decompose_3dgs_vs_orig.json"
  fi
  if [[ ! -f "${WORK_ROOT}/probes/box_decompose_3dgs_vs_trilinear.json" && -f "${CAND_CSV}" && -f "${BASE2_CSV}" ]]; then
    "${PYTHON_BIN}" scripts/probe_frontend_3dgs.py box-decompose \
      --base-csv "${BASE2_CSV}" --cand-csv "${CAND_CSV}" \
      --out "${WORK_ROOT}/probes/box_decompose_3dgs_vs_trilinear.json"
  fi

  "${PYTHON_BIN}" scripts/analyze_frontend_3dgs.py --work-root "${WORK_ROOT}"
  "${PYTHON_BIN}" scripts/summarize_4cat_mean.py --work-base "$(dirname "${WORK_ROOT}")"
  echo "[FE-Runner] [${CAT}] Done -> ${WORK_ROOT}/analysis/Frontend_3DGS_4Arm_Report.md"
}

if [[ "${CATEGORY}" == "all" ]]; then
  for C in car ped van cyc; do
    run_category "${C}"
  done
elif [[ "${CATEGORY}" == "both" ]]; then
  run_category "car"
  run_category "ped"
elif [[ "${CATEGORY}" == "van_cyc" ]]; then
  run_category "van"
  run_category "cyc"
else
  run_category "${CATEGORY}"
fi
