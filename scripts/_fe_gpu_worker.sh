#!/usr/bin/env bash
# Background single-GPU worker invoked via `setsid` from `r0.sh` (GPU 0) or `r1.sh` (GPU 1).
# Runs the 2x2 Sampler Ablation (Experiments B, C, D x 4 Front-End Arms on Van & Pedestrian = 24 runs)
# in isolated `work_dirs/sampler_ablation/` without touching existing Experiment A results.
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
echo "[FE-Worker] Started Sampler 2x2 Ablation at $(date '+%F %T') | PID=$$ | GPU=${GPU_SLOT}"
echo "[FE-Worker] LD=[${LD_LIBRARY_PATH:-}] TMPDIR=${TMPDIR} PYTHON=${PYTHON_BIN} KITTI_DATA_DIR=${KITTI_DATA_DIR}"
echo "=================================================================="

"${PYTHON_BIN}" -B -c "import torch; assert torch.cuda.is_available(); x=torch.randn(1000,1000,device='cuda').sum().item(); print(f'[CUDA Pre-check OK] torch={torch.__version__} sum={x:.2f}')"

"${PYTHON_BIN}" -B tests/test_frontend_3dgs.py

# 24 tasks: Van (B/C/D x 4 arms, ~3.5h dual-GPU) first for fast signal, then Pedestrian (B/C/D x 4 arms, ~9.5h dual-GPU)
TASKS=(
  "van:expB_unif:arm0_hard_mean:configs/frontend_3dgs/sampler_ablation/kitti_van_expB_unif_arm0_hard_mean.py"
  "van:expB_unif:arm1_ctrl_a_geom:configs/frontend_3dgs/sampler_ablation/kitti_van_expB_unif_arm1_ctrl_a_geom.py"
  "van:expB_unif:arm2_ctrl_b0_trilinear:configs/frontend_3dgs/sampler_ablation/kitti_van_expB_unif_arm2_ctrl_b0_trilinear.py"
  "van:expB_unif:arm3_method_b_3dgs:configs/frontend_3dgs/sampler_ablation/kitti_van_expB_unif_arm3_method_b_3dgs.py"
  "van:expC_maug:arm0_hard_mean:configs/frontend_3dgs/sampler_ablation/kitti_van_expC_maug_arm0_hard_mean.py"
  "van:expC_maug:arm1_ctrl_a_geom:configs/frontend_3dgs/sampler_ablation/kitti_van_expC_maug_arm1_ctrl_a_geom.py"
  "van:expC_maug:arm2_ctrl_b0_trilinear:configs/frontend_3dgs/sampler_ablation/kitti_van_expC_maug_arm2_ctrl_b0_trilinear.py"
  "van:expC_maug:arm3_method_b_3dgs:configs/frontend_3dgs/sampler_ablation/kitti_van_expC_maug_arm3_method_b_3dgs.py"
  "van:expD_unif_maug:arm0_hard_mean:configs/frontend_3dgs/sampler_ablation/kitti_van_expD_unif_maug_arm0_hard_mean.py"
  "van:expD_unif_maug:arm1_ctrl_a_geom:configs/frontend_3dgs/sampler_ablation/kitti_van_expD_unif_maug_arm1_ctrl_a_geom.py"
  "van:expD_unif_maug:arm2_ctrl_b0_trilinear:configs/frontend_3dgs/sampler_ablation/kitti_van_expD_unif_maug_arm2_ctrl_b0_trilinear.py"
  "van:expD_unif_maug:arm3_method_b_3dgs:configs/frontend_3dgs/sampler_ablation/kitti_van_expD_unif_maug_arm3_method_b_3dgs.py"
  "ped:expB_unif:arm0_hard_mean:configs/frontend_3dgs/sampler_ablation/kitti_ped_expB_unif_arm0_hard_mean.py"
  "ped:expB_unif:arm1_ctrl_a_geom:configs/frontend_3dgs/sampler_ablation/kitti_ped_expB_unif_arm1_ctrl_a_geom.py"
  "ped:expB_unif:arm2_ctrl_b0_trilinear:configs/frontend_3dgs/sampler_ablation/kitti_ped_expB_unif_arm2_ctrl_b0_trilinear.py"
  "ped:expB_unif:arm3_method_b_3dgs:configs/frontend_3dgs/sampler_ablation/kitti_ped_expB_unif_arm3_method_b_3dgs.py"
  "ped:expC_maug:arm0_hard_mean:configs/frontend_3dgs/sampler_ablation/kitti_ped_expC_maug_arm0_hard_mean.py"
  "ped:expC_maug:arm1_ctrl_a_geom:configs/frontend_3dgs/sampler_ablation/kitti_ped_expC_maug_arm1_ctrl_a_geom.py"
  "ped:expC_maug:arm2_ctrl_b0_trilinear:configs/frontend_3dgs/sampler_ablation/kitti_ped_expC_maug_arm2_ctrl_b0_trilinear.py"
  "ped:expC_maug:arm3_method_b_3dgs:configs/frontend_3dgs/sampler_ablation/kitti_ped_expC_maug_arm3_method_b_3dgs.py"
  "ped:expD_unif_maug:arm0_hard_mean:configs/frontend_3dgs/sampler_ablation/kitti_ped_expD_unif_maug_arm0_hard_mean.py"
  "ped:expD_unif_maug:arm1_ctrl_a_geom:configs/frontend_3dgs/sampler_ablation/kitti_ped_expD_unif_maug_arm1_ctrl_a_geom.py"
  "ped:expD_unif_maug:arm2_ctrl_b0_trilinear:configs/frontend_3dgs/sampler_ablation/kitti_ped_expD_unif_maug_arm2_ctrl_b0_trilinear.py"
  "ped:expD_unif_maug:arm3_method_b_3dgs:configs/frontend_3dgs/sampler_ablation/kitti_ped_expD_unif_maug_arm3_method_b_3dgs.py"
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

resolve_exp_root() {
  local CAT="$1"
  local EXP="$2"
  echo "$(resolve_work_base)/sampler_ablation/fe3dgs_${CAT}_${EXP}_100ep"
}

update_sampler_2x2_summary() {
  local WORK_BASE
  WORK_BASE="$(resolve_work_base)"
  mkdir -p "${WORK_BASE}/sampler_ablation"
  local SUM_LOCK="${WORK_BASE}/sampler_ablation/.sum2x2_lock"
  if claim_arm "${SUM_LOCK}"; then
    "${PYTHON_BIN}" -B scripts/summarize_sampler_ablation.py --work-base "${WORK_BASE}" || true
    rm -rf "${SUM_LOCK}" 2>/dev/null || true
  fi
}

try_finalize_exp() {
  local CAT="$1"
  local EXP="$2"
  local WORK_ROOT
  WORK_ROOT="$(resolve_exp_root "${CAT}" "${EXP}")"
  for A in arm0_hard_mean arm1_ctrl_a_geom arm2_ctrl_b0_trilinear arm3_method_b_3dgs; do
    [[ -f "${WORK_ROOT}/${A}/.eval_done" ]] || return 0
  done

  local ANA_LOCK="${WORK_ROOT}/.analysis_lock"
  if mkdir "${ANA_LOCK}" 2>/dev/null; then
    echo "[FE-Worker] All 4 arms of [${CAT}/${EXP}] complete! Running 7-DoF box-decompose & 4-figure report..."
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
    echo "[FE-Worker] [${CAT}/${EXP}] Report ready: ${WORK_ROOT}/analysis/Frontend_3DGS_4Arm_Report.md"
  fi
  update_sampler_2x2_summary
}

for item in "${TASKS[@]}"; do
  IFS=':' read -r CAT EXP ARM CFG <<< "${item}"
  WORK_ROOT="$(resolve_exp_root "${CAT}" "${EXP}")"
  ARM_DIR="${WORK_ROOT}/${ARM}"
  mkdir -p "${ARM_DIR}" "${WORK_ROOT}/eval_json" "${WORK_ROOT}/per_frame" "${WORK_ROOT}/probes"

  if [[ -f "${ARM_DIR}/.eval_done" ]]; then
    continue
  fi

  if ! claim_arm "${ARM_DIR}/.claim_lock"; then
    echo "[FE-Worker] [${CAT}/${EXP}/${ARM}] already claimed by peer GPU, moving to next task..."
    continue
  fi

  echo "[FE-Worker] >>> Claimed [${CAT}/${EXP}/${ARM}] on GPU ${GPU_SLOT} at $(date '+%F %T')"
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
  try_finalize_exp "${CAT}" "${EXP}"
done

for FINAL_CAT in van ped; do
  for FINAL_EXP in expB_unif expC_maug expD_unif_maug; do
    try_finalize_exp "${FINAL_CAT}" "${FINAL_EXP}"
  done
done
update_sampler_2x2_summary
echo "[FE-Worker] GPU ${GPU_SLOT} finished all Sampler 2x2 Ablation tasks at $(date '+%F %T')."
