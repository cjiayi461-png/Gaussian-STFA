#!/usr/bin/env bash
# Short launcher bound strictly to single GPU 1 (`CUDA_VISIBLE_DEVICES=1`).
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TMPDIR="/2TB/cjy/tmp"
export XDG_CACHE_HOME="/2TB/cjy/.cache"
export TORCH_HOME="/2TB/cjy/.cache/torch"
export HF_HOME="/2TB/cjy/.cache/hf"
export MODELSCOPE_CACHE="/2TB/cjy/ms_cache"
export MPLCONFIGDIR="/2TB/cjy/.cache/matplotlib"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$MODELSCOPE_CACHE" "$MPLCONFIGDIR" \
         "/2TB/cjy/logs/Gaussian-STFA" "/2TB/cjy/work_dirs/Gaussian-STFA" "/2TB/cjy/ms_cache"

if command -v nvidia-smi >/dev/null 2>&1; then
  USED_MIB="$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  if [[ "${ALLOW_SHARED_GPU:-0}" != "1" ]] && [[ -n "${USED_MIB}" ]] && (( USED_MIB > 1000 )); then
    echo "[r1.sh] ABORT: Physical GPU 1 already in use (${USED_MIB} MiB > 1000 MiB)."
    exit 1
  fi
fi

bash "${REPO_ROOT}/w.sh" --stop-old

TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="/2TB/cjy/logs/Gaussian-STFA/fe3dgs_gpu1_${TS}.log"

setsid bash "${REPO_ROOT}/scripts/_fe_gpu_worker.sh" 1 > "${LOG_FILE}" 2>&1 < /dev/null &
BG_PID=$!
printf "%s\t%s\n" "${BG_PID}" "${LOG_FILE}" > "/2TB/cjy/ms_cache/fe3dgs_gpu1.state"

echo "[r1.sh] Launched Front-End 3DGS single-GPU worker on GPU 1 | PID=${BG_PID}"
echo "[r1.sh] Tail log: tail -f ${LOG_FILE}"
