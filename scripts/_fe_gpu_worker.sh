#!/usr/bin/env bash
# Background single-GPU worker invoked via `setsid` from `r0.sh` (GPU 0) or `r1.sh` (GPU 1).
# Runs the Front-End 3D Gaussian 4-Arm Ablation across all 4 KITTI classes (Car, Pedestrian, Van, Cyclist)
# with atomic per-arm claiming, 3-anchor validation recheck, and official 14,068-frame 4-category Mean summary.
set -euo pipefail

GPU_SLOT="${1:?Missing GPU slot}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

export CUDA_VISIBLE_DEVICES="${GPU_SLOT}"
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

# Always point KITTI_DATA_DIR to /2TB/cjy/kitti_link (never write cache into shared /2TB/kitti/training)
export KITTI_DATA_DIR="/2TB/cjy/kitti_link"

ulimit -Sn 65536 2>/dev/null || true
SEED=42

echo "=================================================================="
echo "[FE-Worker] Started at $(date '+%F %T') | PID=$$ | GPU=${GPU_SLOT} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
echo "[FE-Worker] LD=[${LD_LIBRARY_PATH:-}] TMPDIR=${TMPDIR} PYTHON=${PYTHON_BIN} KITTI_DATA_DIR=${KITTI_DATA_DIR}"
echo "=================================================================="

# Quick CUDA health pre-check (critical for GPU 1 stability check before heavy load)
"${PYTHON_BIN}" -B -c "import torch; assert torch.cuda.is_available(); x=torch.randn(1000,1000,device='cuda').sum().item(); print(f'[CUDA Pre-check OK] torch={torch.__version__} sum={x:.2f}')"

"${PYTHON_BIN}" -B tests/test_frontend_3dgs.py

TASKS=(
  "car:arm0_hard_mean:configs/frontend_3dgs/kitti_car_arm0_hard_mean.py"
  "car:arm1_ctrl_a_geom:configs/frontend_3dgs/kitti_car_arm1_ctrl_a_geom.py"
  "car:arm2_ctrl_b0_trilinear:configs/frontend_3dgs/kitti_car_arm2_ctrl_b0_trilinear.py"
  "car:arm3_method_b_3dgs:configs/frontend_3dgs/kitti_car_arm3_method_b_3dgs.py"
  "ped:arm0_hard_mean:configs/frontend_3dgs/kitti_ped_arm0_hard_mean.py"
  "ped:arm1_ctrl_a_geom:configs/frontend_3dgs/kitti_ped_arm1_ctrl_a_geom.py"
  "ped:arm2_ctrl_b0_trilinear:configs/frontend_3dgs/kitti_ped_arm2_ctrl_b0_trilinear.py"
  "ped:arm3_method_b_3dgs:configs/frontend_3dgs/kitti_ped_arm3_method_b_3dgs.py"
  "van:arm0_hard_mean:configs/frontend_3dgs/kitti_van_arm0_hard_mean.py"
  "van:arm1_ctrl_a_geom:configs/frontend_3dgs/kitti_van_arm1_ctrl_a_geom.py"
  "van:arm2_ctrl_b0_trilinear:configs/frontend_3dgs/kitti_van_arm2_ctrl_b0_trilinear.py"
  "van:arm3_method_b_3dgs:configs/frontend_3dgs/kitti_van_arm3_method_b_3dgs.py"
  "cyc:arm0_hard_mean:configs/frontend_3dgs/kitti_cyc_arm0_hard_mean.py"
  "cyc:arm1_ctrl_a_geom:configs/frontend_3dgs/kitti_cyc_arm1_ctrl_a_geom.py"
  "cyc:arm2_ctrl_b0_trilinear:configs/frontend_3dgs/kitti_cyc_arm2_ctrl_b0_trilinear.py"
  "cyc:arm3_method_b_3dgs:configs/frontend_3dgs/kitti_cyc_arm3_method_b_3dgs.py"
)

claim_arm() {
  local LOCK_DIR="$1"
  if mkdir "${LOCK_DIR}" 2>/dev/null; then
    echo "$$" > "${LOCK_DIR}/pid"
    echo "GPU_${GPU_SLOT}" > "${LOCK_DIR}/gpu"
    return 0
  fi
  # Reclaim stale lock only if owner PID is no longer alive on this host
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

resolve_work_root() {
  local CAT="$1"
  if [[ "${REPO_ROOT}" == /2TB/cjy/* ]]; then
    echo "${REPO_ROOT}/work_dirs/frontend_3dgs_${CAT}_100ep"
  else
    echo "/2TB/cjy/work_dirs/Gaussian-STFA-FE/frontend_3dgs_${CAT}_100ep"
  fi
}

update_4cat_summary() {
  local WORK_BASE
  WORK_BASE="$(dirname "$(resolve_work_root "car")")"
  local SUM_LOCK="${WORK_BASE}/.sum4cat_lock"
  if claim_arm "${SUM_LOCK}"; then
    "${PYTHON_BIN}" -B scripts/summarize_4cat_mean.py --work-base "${WORK_BASE}" || true
    rm -rf "${SUM_LOCK}" 2>/dev/null || true
  fi
}

try_finalize_category() {
  local CAT="$1"
  local WORK_ROOT
  WORK_ROOT="$(resolve_work_root "${CAT}")"
  for A in arm0_hard_mean arm1_ctrl_a_geom arm2_ctrl_b0_trilinear arm3_method_b_3dgs; do
    [[ -f "${WORK_ROOT}/${A}/.eval_done" ]] || return 0
  done

  local ANA_LOCK="${WORK_ROOT}/.analysis_lock"
  if mkdir "${ANA_LOCK}" 2>/dev/null; then
    echo "[FE-Worker] All 4 arms of [${CAT}] complete! Running 7-DoF box-decompose & 4-figure report..."
    local CAND_CSV="${WORK_ROOT}/per_frame/arm3_method_b_3dgs_best_test_per_frame.csv"
    local BASE0_CSV="${WORK_ROOT}/per_frame/arm0_hard_mean_best_test_per_frame.csv"
    local BASE2_CSV="${WORK_ROOT}/per_frame/arm2_ctrl_b0_trilinear_best_test_per_frame.csv"
    if [[ ! -f "${WORK_ROOT}/probes/box_decompose_3dgs_vs_orig.json" && -f "${CAND_CSV}" && -f "${BASE0_CSV}" ]]; then
      "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py box-decompose \
        --base-csv "${BASE0_CSV}" --cand-csv "${CAND_CSV}" \
        --out "${WORK_ROOT}/probes/box_decompose_3dgs_vs_orig.json"
    fi
    if [[ ! -f "${WORK_ROOT}/probes/box_decompose_3dgs_vs_trilinear.json" && -f "${CAND_CSV}" && -f "${BASE2_CSV}" ]]; then
      "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py box-decompose \
        --base-csv "${BASE2_CSV}" --cand-csv "${CAND_CSV}" \
        --out "${WORK_ROOT}/probes/box_decompose_3dgs_vs_trilinear.json"
    fi
    "${PYTHON_BIN}" -B scripts/analyze_frontend_3dgs.py --work-root "${WORK_ROOT}"
    echo "[FE-Worker] [${CAT}] Report ready: ${WORK_ROOT}/analysis/Frontend_3DGS_4Arm_Report.md"
  fi
  update_4cat_summary
}

for item in "${TASKS[@]}"; do
  IFS=':' read -r CAT ARM CFG <<< "${item}"
  WORK_ROOT="$(resolve_work_root "${CAT}")"
  ARM_DIR="${WORK_ROOT}/${ARM}"
  mkdir -p "${ARM_DIR}" "${WORK_ROOT}/eval_json" "${WORK_ROOT}/per_frame" "${WORK_ROOT}/probes"

  if [[ -f "${ARM_DIR}/.eval_done" ]]; then
    # Backfill read-only 3-anchor validation recheck on already-completed Car/Ped arms if missing
    OUT_V3A="${WORK_ROOT}/probes/val_3anchor_selection_${ARM}.json"
    if [[ ! -f "${OUT_V3A}" ]] && claim_arm "${ARM_DIR}/.v3a_lock"; then
      echo "[FE-Worker] Backfilling 3-anchor val recheck for [${CAT}/${ARM}] on GPU ${GPU_SLOT}..."
      "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py val-3anchor \
        --config "${CFG}" --work-dir "${ARM_DIR}" --arm "${ARM}" --seed "${SEED}" --out "${OUT_V3A}"
      rm -rf "${ARM_DIR}/.v3a_lock" 2>/dev/null || true
      ALL_V3A=1
      for A_CHK in arm0_hard_mean arm1_ctrl_a_geom arm2_ctrl_b0_trilinear arm3_method_b_3dgs; do
        [[ -f "${WORK_ROOT}/probes/val_3anchor_selection_${A_CHK}.json" ]] || ALL_V3A=0
      done
      if [[ "${ALL_V3A}" == "1" && ! -f "${WORK_ROOT}/.v3a_report_done" ]] && claim_arm "${WORK_ROOT}/.v3a_rep_lock"; then
        "${PYTHON_BIN}" -B scripts/analyze_frontend_3dgs.py --work-root "${WORK_ROOT}"
        date '+%F %T' > "${WORK_ROOT}/.v3a_report_done"
        rm -rf "${WORK_ROOT}/.v3a_rep_lock" 2>/dev/null || true
        update_4cat_summary
      fi
    fi
    continue
  fi

  if ! claim_arm "${ARM_DIR}/.claim_lock"; then
    echo "[FE-Worker] [${CAT}/${ARM}] already claimed by peer GPU, moving to next task..."
    continue
  fi

  echo "[FE-Worker] >>> Claimed [${CAT}/${ARM}] on GPU ${GPU_SLOT} at $(date '+%F %T')"
  if [[ ! -f "${ARM_DIR}/epoch_100.pth" ]]; then
    RESUME_FLAG=()
    if [[ -f "${ARM_DIR}/last_checkpoint" ]]; then
      RESUME_FLAG=(--resume)
    fi
    "${PYTHON_BIN}" -B -u train.py "${CFG}" \
      --work-dir "${ARM_DIR}" \
      --seed "${SEED}" \
      "${RESUME_FLAG[@]}"
  fi

  while IFS=$'\t' read -r CK_TAG CK_PATH; do
    [[ -z "${CK_TAG}" || -z "${CK_PATH}" ]] && continue
    PF_VAL=()
    PF_TEST=()
    if [[ "${CK_TAG}" == "ep80" || "${CK_TAG}" == "ep100" || "${CK_TAG}" == "best" ]]; then
      PF_VAL=(--save-per-frame "${WORK_ROOT}/per_frame/${ARM}_${CK_TAG}_val_per_frame.csv")
      PF_TEST=(--save-per-frame "${WORK_ROOT}/per_frame/${ARM}_${CK_TAG}_test_per_frame.csv")
    fi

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

    if [[ "${CK_TAG}" == "best" ]]; then
      OUT_SYN="${WORK_ROOT}/probes/synthetic_${ARM}_best.json"
      if [[ ! -f "${OUT_SYN}" ]]; then
        "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py synthetic-probe \
          --config "${CFG}" --checkpoint "${CK_PATH}" --seed "${SEED}" --out "${OUT_SYN}"
      fi
    fi
  done < <("${PYTHON_BIN}" -B scripts/eval_3schemes_suite.py --mode resolve-ckpts --work-dir "${ARM_DIR}")

  OUT_V3A="${WORK_ROOT}/probes/val_3anchor_selection_${ARM}.json"
  if [[ ! -f "${OUT_V3A}" ]]; then
    "${PYTHON_BIN}" -B scripts/probe_frontend_3dgs.py val-3anchor \
      --config "${CFG}" --work-dir "${ARM_DIR}" --arm "${ARM}" --seed "${SEED}" --out "${OUT_V3A}"
  fi

  date '+%F %T' > "${ARM_DIR}/.eval_done"
  rm -rf "${ARM_DIR}/.claim_lock" 2>/dev/null || true
  try_finalize_category "${CAT}"
done

for FINAL_CAT in car ped van cyc; do
  try_finalize_category "${FINAL_CAT}"
done
update_4cat_summary
echo "[FE-Worker] GPU ${GPU_SLOT} finished all available queue tasks at $(date '+%F %T')."
