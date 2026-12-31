#!/usr/bin/env bash
set -euo pipefail

unset LD_LIBRARY_PATH
slot="${1:?GPU index required}"
[[ "$slot" == 0 || "$slot" == 1 ]] || exit 2
export CUDA_VISIBLE_DEVICES="$slot"
command -v nvidia-smi >/dev/null
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export TMPDIR="/2TB/cjy/tmp"
export XDG_CACHE_HOME="/2TB/cjy/.cache"
export TORCH_HOME="/2TB/cjy/.cache/torch"
export HF_HOME="/2TB/cjy/.cache/hf"
export MODELSCOPE_CACHE="/2TB/cjy/ms_cache"
export MPLCONFIGDIR="/2TB/cjy/.cache/matplotlib"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$MODELSCOPE_CACHE" "$MPLCONFIGDIR" \
         "/2TB/cjy/logs/Gaussian-STFA" "/2TB/cjy/work_dirs/Gaussian-STFA" "/2TB/cjy/ms_cache"

USED_MIB="$(nvidia-smi -i "$slot" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
PIDS="$(nvidia-smi -i "$slot" --query-compute-apps=pid --format=csv,noheader,nounits)"
if [[ -n "$PIDS" || ! "$USED_MIB" =~ ^[0-9]+$ ]] || (( USED_MIB > 1000 )); then
  echo "[rp${slot}.sh] ABORT: GPU ${slot} not confirmed idle (${USED_MIB} MiB, PIDs: ${PIDS})."
  exit 1
fi

bash "${REPO_ROOT}/w.sh" --stop-old

TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="/2TB/cjy/logs/Gaussian-STFA/pedfix_gpu${slot}_${TS}.log"

setsid bash "${REPO_ROOT}/scripts/_van_fix_worker.sh" "$slot" ped > "${LOG_FILE}" 2>&1 < /dev/null &
BG_PID=$!
printf "%s\t%s\n" "${BG_PID}" "${LOG_FILE}" > "/2TB/cjy/ms_cache/pedfix_gpu${slot}.state"

echo "[rp${slot}.sh] Launched Ped Fix400 single-GPU worker on GPU ${slot} | PID=${BG_PID}"
echo "[rp${slot}.sh] Tail log: tail -f ${LOG_FILE}"
