#!/usr/bin/env bash
# rv0/rv1 default to Van. rp0/rp1 explicitly request the isolated Ped queue.
set -euo pipefail

GPU_SLOT="${1:?Missing GPU slot}"
FIX_CAT="${2:-van}"
case "${FIX_CAT}" in
  ped) export SIAMMO_BATCH_SIZE=128 ;;
  van) ;;
  *) echo "Unknown Fix400 category: ${FIX_CAT}" >&2; exit 2 ;;
esac
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
unset PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO_ROOT"

ONLY_ARM="${3:-}"
DEVICE="${GPU_SLOT}"
if [[ -n "$ONLY_ARM" ]]; then
  [[ "$GPU_SLOT" == 1 && "${CUDA_VISIBLE_DEVICES:-}" == GPU-* ]] || exit 2
  DEVICE="$CUDA_VISIBLE_DEVICES"
fi
export CUDA_VISIBLE_DEVICES="$DEVICE"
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
export SIAMMO_BATCH_SIZE="${SIAMMO_BATCH_SIZE:-128}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" \
         "$MODELSCOPE_CACHE" "$PYTHONPYCACHEPREFIX" "$KITTI_CACHE_DIR" \
         "/2TB/cjy/work_dirs/Gaussian-STFA" "/2TB/cjy/logs/Gaussian-STFA" "/2TB/cjy/ms_cache"

# Clean polluted LD_LIBRARY_PATH (must remain empty to prevent PyTorch segfault!) and activate stfa_cjy hooks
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
export CUDA_VISIBLE_DEVICES="$DEVICE"
export PYTHONPATH="$REPO_ROOT" PYTHONNOUSERSITE=1
export KITTI_PRIVATE_CACHE=1

export KITTI_DATA_DIR="/2TB/cjy/kitti_link"

ulimit -Sn 65536 2>/dev/null || true
SEED=42

echo "=================================================================="
echo "[${FIX_CAT}Fix-Worker] Started ${FIX_CAT} Fix400 Queue at $(date '+%F %T') | PID=$$ | GPU=${GPU_SLOT}"
echo "[${FIX_CAT}Fix-Worker] LD=[${LD_LIBRARY_PATH:-}] TMPDIR=${TMPDIR} PYTHON=${PYTHON_BIN} KITTI_DATA_DIR=${KITTI_DATA_DIR}"
echo "=================================================================="

echo "CUDA precheck on $DEVICE (90s limit)"
timeout -k 5 90 "${PYTHON_BIN}" -B -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; x=torch.randn(1000,1000,device='cuda').sum().item(); print(f'[CUDA Pre-check OK] torch={torch.__version__} sum={x:.2f}')"

"${PYTHON_BIN}" -B tests/test_frontend_3dgs.py

TASKS=(
  "${FIX_CAT}:400:arm0_hard_mean:configs/frontend_3dgs/${FIX_CAT}_fix400/kitti_${FIX_CAT}_fix400_arm0_hard_mean.py"
  "${FIX_CAT}:400:arm3_method_b_3dgs:configs/frontend_3dgs/${FIX_CAT}_fix400/kitti_${FIX_CAT}_fix400_arm3_method_b_3dgs.py"
)

claim_arm() {
  local LOCK_DIR="$1"
  if mkdir "${LOCK_DIR}" 2>/dev/null; then
    echo "$$" > "${LOCK_DIR}/pid"
    echo "GPU_${GPU_SLOT}" > "${LOCK_DIR}/gpu"
    return 0
  fi
  if [[ -f "${LOCK_DIR}/pid" ]]; then
    local OWNER_PID
    OWNER_PID="$(tr -d '[:space:]' < "${LOCK_DIR}/pid" || true)"
    if [[ -n "${OWNER_PID}" ]] && ! kill -0 "${OWNER_PID}" 2>/dev/null; then
      rm -rf "${LOCK_DIR}" 2>/dev/null || true
      if mkdir "${LOCK_DIR}" 2>/dev/null; then
        echo "$$" > "${LOCK_DIR}/pid"
        echo "GPU_${GPU_SLOT}" > "${LOCK_DIR}/gpu"
        return 0
      fi
    fi
  fi
  return 1
}

resolve_work_base() {
  if [[ "${REPO_ROOT}" == /2TB/cjy/* ]]; then
    echo "${REPO_ROOT}/work_dirs"
  else
    echo "/2TB/cjy/work_dirs/Gaussian-STFA-FE"
  fi
}

REFERENCE_BASE="$(resolve_work_base)"
WORK_BASE="$REFERENCE_BASE"
if [[ -n "$ONLY_ARM" ]]; then
  WORK_BASE="$REFERENCE_BASE/gpu1_recovery"
fi
WORK_ROOT="${WORK_BASE}/${FIX_CAT}_fix400/fe3dgs_${FIX_CAT}_fix400ep"

# Reuse completed Van F0 for comparison only. Never link the failed Van F3.
if [[ -n "$ONLY_ARM" && "$FIX_CAT" == van ]]; then
  old="$REFERENCE_BASE/van_fix400/fe3dgs_van_fix400ep"
  if [[ -f "$old/arm0_hard_mean/.eval_done" ]]; then
    mkdir -p "$WORK_ROOT"/{eval_json,per_frame,probes}
    for src in "$old/arm0_hard_mean" "$old"/eval_json/arm0_hard_mean_*.json \
               "$old"/per_frame/arm0_hard_mean_*.csv "$old"/probes/val_3anchor_selection_arm0_hard_mean.json; do
      [[ -e "$src" ]] || continue
      dst="$WORK_ROOT/${src#"$old"/}"
      [[ -e "$dst" ]] || ln -s "$src" "$dst"
    done
  else
    echo "Van F0 .eval_done missing. Running F3 only without paired analysis."
  fi
fi

update_fullpower_summary() {
  if [[ "${FIX_CAT}" == ped ]]; then
    "${PYTHON_BIN}" -B scripts/compare_ped_fix400.py --work-base "${WORK_BASE}" --reference-base "$REFERENCE_BASE"
    return
  fi
  mkdir -p "${WORK_BASE}/fullpower_aligned"
  local SUM_LOCK="${WORK_BASE}/fullpower_aligned/.sum_fp_lock"
  if claim_arm "${SUM_LOCK}"; then
    "${PYTHON_BIN}" -B scripts/summarize_fullpower_aligned.py --work-base "${WORK_BASE}" --reference-base "$REFERENCE_BASE" || true
    rm -rf "${SUM_LOCK}" 2>/dev/null || true
  fi
}

try_finalize_fix() {
  for A in arm0_hard_mean arm3_method_b_3dgs; do
    [[ -f "${WORK_ROOT}/${A}/.eval_done" ]] || return 0
  done

  local ANA_LOCK="${WORK_ROOT}/.analysis_lock"
  if mkdir "${ANA_LOCK}" 2>/dev/null; then
    echo "[${FIX_CAT}Fix-Worker] Both F0 & F3 of [${FIX_CAT} fix400ep] complete! Running 7-DoF box-decompose & report..."
    for BTAG in best_ours_val best_test_oracle "ep400"; do
      local CAND_CSV="${WORK_ROOT}/per_frame/arm3_method_b_3dgs_${BTAG}_test_per_frame.csv"
      local BASE0_CSV="${WORK_ROOT}/per_frame/arm0_hard_mean_${BTAG}_test_per_frame.csv"
      local OUT_DEC="${WORK_ROOT}/probes/box_decompose_${BTAG}_3dgs_vs_orig.json"
      if [[ ! -f "${OUT_DEC}" && -f "${CAND_CSV}" && -f "${BASE0_CSV}" ]]; then
        "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py box-decompose \
          --base-csv "${BASE0_CSV}" --cand-csv "${CAND_CSV}" \
          --out "${OUT_DEC}"
      fi
    done
    "${PYTHON_BIN}" -B scripts/analyze_frontend_3dgs.py --work-root "${WORK_ROOT}"
    echo "[${FIX_CAT}Fix-Worker] [${FIX_CAT} fix400ep] Report ready: ${WORK_ROOT}/analysis/Frontend_3DGS_4Arm_Report.md"
  fi
  update_fullpower_summary
}

for item in "${TASKS[@]}"; do
  IFS=':' read -r CAT EP_MAX ARM CFG <<< "${item}"
  [[ -z "$ONLY_ARM" || "$ARM" == "$ONLY_ARM" ]] || continue
  ARM_DIR="${WORK_ROOT}/${ARM}"
  mkdir -p "${ARM_DIR}" "${WORK_ROOT}/eval_json" "${WORK_ROOT}/per_frame" "${WORK_ROOT}/probes"

  if [[ -f "${ARM_DIR}/.eval_done" ]]; then
    continue
  fi

  if ! claim_arm "${ARM_DIR}/.claim_lock"; then
    echo "[${FIX_CAT}Fix-Worker] [${FIX_CAT}/fix400ep/${ARM}] already claimed by peer GPU, moving to next task..."
    continue
  fi

  echo "[${FIX_CAT}Fix-Worker] >>> Claimed [${FIX_CAT}/fix400ep/${ARM}] on GPU ${GPU_SLOT} at $(date '+%F %T')"
  if [[ ! -f "${ARM_DIR}/epoch_${EP_MAX}.pth" ]]; then
    RESUME_FLAG=()
    if [[ -f "${ARM_DIR}/last_checkpoint" ]]; then
      RESUME_FLAG=(--resume)
    fi
    "${PYTHON_BIN}" -B -u train.py "${CFG}" \
      --work-dir "${ARM_DIR}" \
      --seed "${SEED}" \
      "${RESUME_FLAG[@]}"
  fi

  CK_LIST="$("${PYTHON_BIN}" -B scripts/eval_3schemes_suite.py --mode resolve-ckpts --work-dir "${ARM_DIR}")"
  [[ -n "${CK_LIST}" ]] || { echo "Missing checkpoints for ${ARM}"; exit 1; }
  while IFS=$'\t' read -r CK_TAG CK_PATH; do
    [[ -z "${CK_TAG}" || -z "${CK_PATH}" ]] && continue
    PF_VAL=(--save-per-frame "${WORK_ROOT}/per_frame/${ARM}_${CK_TAG}_val_per_frame.csv")
    PF_TEST=(--save-per-frame "${WORK_ROOT}/per_frame/${ARM}_${CK_TAG}_test_per_frame.csv")

    OUT_VAL="${WORK_ROOT}/eval_json/${ARM}_${CK_TAG}_val.json"
    if [[ ! -f "${OUT_VAL}" ]]; then
      "${PYTHON_BIN}" -B -u eval_ablation.py "${CFG}" "${CK_PATH}" \
        --split val --seed "${SEED}" --out "${OUT_VAL}" "${PF_VAL[@]}"
    fi

    OUT_TEST="${WORK_ROOT}/eval_json/${ARM}_${CK_TAG}_test.json"
    if [[ ! -f "${OUT_TEST}" ]]; then
      "${PYTHON_BIN}" -B -u eval_ablation.py "${CFG}" "${CK_PATH}" \
        --split test --seed "${SEED}" --out "${OUT_TEST}" "${PF_TEST[@]}"
    fi

    if [[ "${CK_TAG}" == "best_ours_val" || "${CK_TAG}" == "best_test_oracle" ]]; then
      OUT_SYN="${WORK_ROOT}/probes/synthetic_${ARM}_${CK_TAG}.json"
      if [[ ! -f "${OUT_SYN}" ]]; then
        "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py synthetic-probe \
          --config "${CFG}" --checkpoint "${CK_PATH}" --seed "${SEED}" --out "${OUT_SYN}"
      fi
    fi
  done <<< "${CK_LIST}"

  OUT_V3A="${WORK_ROOT}/probes/val_3anchor_selection_${ARM}.json"
  if [[ ! -f "${OUT_V3A}" ]]; then
    "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py val-3anchor \
      --config "${CFG}" --work-dir "${ARM_DIR}" --arm "${ARM}" --seed "${SEED}" --out "${OUT_V3A}"
  fi

  date '+%F %T' > "${ARM_DIR}/.eval_done"
  rm -rf "${ARM_DIR}/.claim_lock" 2>/dev/null || true
  try_finalize_fix
done

try_finalize_fix
update_fullpower_summary
echo "[${FIX_CAT}Fix-Worker] GPU ${GPU_SLOT} finished ${FIX_CAT} Fix400 tasks at $(date '+%F %T')."
