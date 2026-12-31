#!/usr/bin/env bash
# Short backfill script: evaluate existing `epoch_100.pth` for all completed Car & Ped front-end arms
# and regenerate the 4-figure + CSV + Markdown analysis reports with `ep100` included.
set -euo pipefail

GPU_ID="${1:-0}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

export TMPDIR="/2TB/cjy/tmp"
export TEMP="/2TB/cjy/tmp"
export TMP="/2TB/cjy/tmp"
export XDG_CACHE_HOME="/2TB/cjy/.cache"
export TORCH_HOME="/2TB/cjy/.cache/torch"
export HF_HOME="/2TB/cjy/.cache/hf"
export MPLCONFIGDIR="/2TB/cjy/.cache/matplotlib"
export MODELSCOPE_CACHE="/2TB/cjy/ms_cache"
export PYTHONPYCACHEPREFIX="/2TB/cjy/.cache/pycache"
export KITTI_CACHE_DIR="/2TB/cjy/.cache/kitti_preload"
export KITTI_DATA_DIR="/2TB/cjy/kitti_link"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" \
         "$MODELSCOPE_CACHE" "$PYTHONPYCACHEPREFIX" "$KITTI_CACHE_DIR" \
         "/2TB/cjy/logs/Gaussian-STFA" "/2TB/cjy/ms_cache"

unset LD_LIBRARY_PATH
ENV_PREFIX="/2TB/cjy/envs/stfa_cjy"
export CONDA_PREFIX="${ENV_PREFIX}"
export PATH="${ENV_PREFIX}/bin:${PATH}"
set +u
if [[ -d "${ENV_PREFIX}/etc/conda/activate.d" ]]; then
  for _hook in "${ENV_PREFIX}"/etc/conda/activate.d/*.sh; do
    [[ -r "${_hook}" ]] && source "${_hook}"
  done
fi
set -u
unset LD_LIBRARY_PATH
PYTHON_BIN="${ENV_PREFIX}/bin/python"

# Ensure watch_up daemon is running so ep100 eval JSONs/CSVs/reports sync automatically
bash "${REPO_ROOT}/w.sh" --stop-old

TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="/2TB/cjy/logs/Gaussian-STFA/fe3dgs_ep100_backfill_gpu${GPU_ID}_${TS}.log"

setsid bash -euo pipefail -c '
  REPO_ROOT="$1"; PYTHON_BIN="$2"; SEED=42
  cd "${REPO_ROOT}"
  export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
  for CAT in car ped van cyc; do
    WORK_ROOT="${REPO_ROOT}/work_dirs/frontend_3dgs_${CAT}_100ep"
    [[ -d "${WORK_ROOT}" ]] || continue
    mkdir -p "${WORK_ROOT}/eval_json" "${WORK_ROOT}/per_frame" "${WORK_ROOT}/probes"
    echo "=== [e100.sh] Backfilling ep100 & val-3anchor for [${CAT}] ==="
    for ARM in arm0_hard_mean arm1_ctrl_a_geom arm2_ctrl_b0_trilinear arm3_method_b_3dgs; do
      CK_PATH="${WORK_ROOT}/${ARM}/epoch_100.pth"
      CFG="configs/frontend_3dgs/kitti_${CAT}_${ARM}.py"
      [[ -f "${CK_PATH}" ]] || { echo "[SKIP] Missing ${CK_PATH}"; continue; }

      OUT_VAL="${WORK_ROOT}/eval_json/${ARM}_ep100_val.json"
      PF_VAL="${WORK_ROOT}/per_frame/${ARM}_ep100_val_per_frame.csv"
      if [[ ! -f "${OUT_VAL}" ]]; then
        "${PYTHON_BIN}" -B -u eval_ablation.py "${CFG}" "${CK_PATH}" \
          --split val --seed "${SEED}" --out "${OUT_VAL}" --save-per-frame "${PF_VAL}"
      fi

      OUT_TEST="${WORK_ROOT}/eval_json/${ARM}_ep100_test.json"
      PF_TEST="${WORK_ROOT}/per_frame/${ARM}_ep100_test_per_frame.csv"
      if [[ ! -f "${OUT_TEST}" ]]; then
        "${PYTHON_BIN}" -B -u eval_ablation.py "${CFG}" "${CK_PATH}" \
          --split test --seed "${SEED}" --out "${OUT_TEST}" --save-per-frame "${PF_TEST}"
      fi

      OUT_V3A="${WORK_ROOT}/probes/val_3anchor_selection_${ARM}.json"
      if [[ ! -f "${OUT_V3A}" ]]; then
        "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py val-3anchor \
          --config "${CFG}" --work-dir "${WORK_ROOT}/${ARM}" --arm "${ARM}" --seed "${SEED}" --out "${OUT_V3A}"
      fi
    done

    # Also compute ep100 axis decomposition if both arms exist
    CAND_CSV="${WORK_ROOT}/per_frame/arm3_method_b_3dgs_ep100_test_per_frame.csv"
    BASE0_CSV="${WORK_ROOT}/per_frame/arm0_hard_mean_ep100_test_per_frame.csv"
    BASE2_CSV="${WORK_ROOT}/per_frame/arm2_ctrl_b0_trilinear_ep100_test_per_frame.csv"
    if [[ ! -f "${WORK_ROOT}/probes/box_decompose_ep100_3dgs_vs_orig.json" && -f "${CAND_CSV}" && -f "${BASE0_CSV}" ]]; then
      "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py box-decompose \
        --base-csv "${BASE0_CSV}" --cand-csv "${CAND_CSV}" \
        --out "${WORK_ROOT}/probes/box_decompose_ep100_3dgs_vs_orig.json"
    fi
    if [[ ! -f "${WORK_ROOT}/probes/box_decompose_ep100_3dgs_vs_trilinear.json" && -f "${CAND_CSV}" && -f "${BASE2_CSV}" ]]; then
      "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py box-decompose \
        --base-csv "${BASE2_CSV}" --cand-csv "${CAND_CSV}" \
        --out "${WORK_ROOT}/probes/box_decompose_ep100_3dgs_vs_trilinear.json"
    fi

    "${PYTHON_BIN}" -B scripts/analyze_frontend_3dgs.py --work-root "${WORK_ROOT}"
    echo "=== [e100.sh] [${CAT}] Updated report: ${WORK_ROOT}/analysis/Frontend_3DGS_4Arm_Report.md ==="
  done
  "${PYTHON_BIN}" -B scripts/summarize_4cat_mean.py --work-base "${REPO_ROOT}/work_dirs" || true
  echo "[e100.sh] ALL DONE at $(date "+%F %T")"
' _ "${REPO_ROOT}" "${PYTHON_BIN}" > "${LOG_FILE}" 2>&1 < /dev/null &

BG_PID=$!
echo "[e100.sh] Launched ep100 backfill eval on GPU ${GPU_ID} | PID=${BG_PID}"
echo "[e100.sh] Tail log: tail -f ${LOG_FILE}"
