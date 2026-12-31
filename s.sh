#!/usr/bin/env bash
# Short status dashboard: GPU usage, surviving training & watch_up processes, arm progress, and latest log tails.
set -uo pipefail

echo "================ 1. GPU Occupancy ================"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
else
  echo "nvidia-smi not found"
fi

echo ""
echo "================ 2. Live Processes ==============="
ps -eo pid,ppid,etime,cmd | grep -E "(_fe_gpu_worker\.sh|_van_fix_worker\.sh|run_lab_3schemes|train\.py|eval_ablation\.py|probe_frontend_3dgs\.py|watch_up\.py)" | grep -v "grep -E" || echo "(no active training or watch_up processes)"
echo ""
echo "================ 2b. Disk & Mount Health ========="
df -h / /2TB 2>/dev/null | head -n 4
mount | grep ' on / ' 2>/dev/null || true

echo ""
echo "================ 3. Full-Power Aligned Queue (Cyc/Van/Ped 400ep + Car 200ep) ==========="
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_BASE="${REPO_ROOT}/work_dirs"
[[ "${REPO_ROOT}" == /2TB/cjy/* ]] || WORK_BASE="/2TB/cjy/work_dirs/Gaussian-STFA-FE"
for SPEC in "cyc:400" "van:400" "ped:400" "car:200"; do
  CAT="${SPEC%%:*}"
  EP_MAX="${SPEC#*:}"
  WR="${WORK_BASE}/fullpower_aligned/fe3dgs_${CAT}_fp${EP_MAX}ep"
  for ARM in arm0_hard_mean arm3_method_b_3dgs; do
    STATUS="pending"
    AD="${WR}/${ARM}"
    if [[ -f "${AD}/.eval_done" ]]; then
      STATUS="DONE ($(cat "${AD}/.eval_done"))"
    elif [[ -d "${AD}/.claim_lock" ]]; then
      STATUS="RUNNING ($(tr '\n' ' ' < "${AD}/.claim_lock/gpu" 2>/dev/null || true) PID=$(tr '\n' ' ' < "${AD}/.claim_lock/pid" 2>/dev/null || true))"
    elif [[ -f "${AD}/epoch_${EP_MAX}.pth" ]]; then
      STATUS="TRAIN_DONE (pending eval/probe)"
    elif [[ -f "${AD}/last_checkpoint" ]]; then
      STATUS="PARTIAL ($(basename "$(cat "${AD}/last_checkpoint")"))"
    fi
    printf "  [%-3s/fp%sep] %-24s : %s\n" "${CAT}" "${EP_MAX}" "${ARM}" "${STATUS}"
  done
done

echo ""
echo "================ 3b. Van Specialist Fix Queue (van_fix400: rv0.sh / rv1.sh) ==========="
VFIX_WR="${WORK_BASE}/van_fix400/fe3dgs_van_fix400ep"
for ARM in arm0_hard_mean arm3_method_b_3dgs; do
  STATUS="pending"
  AD="${VFIX_WR}/${ARM}"
  if [[ -f "${AD}/.eval_done" ]]; then
    STATUS="DONE ($(cat "${AD}/.eval_done"))"
  elif [[ -d "${AD}/.claim_lock" ]]; then
    STATUS="RUNNING ($(tr '\n' ' ' < "${AD}/.claim_lock/gpu" 2>/dev/null || true) PID=$(tr '\n' ' ' < "${AD}/.claim_lock/pid" 2>/dev/null || true))"
  elif [[ -f "${AD}/epoch_400.pth" ]]; then
    STATUS="TRAIN_DONE (pending eval/probe)"
  elif [[ -f "${AD}/last_checkpoint" ]]; then
    STATUS="PARTIAL ($(basename "$(cat "${AD}/last_checkpoint")"))"
  fi
  printf "  [van/fix400] %-24s : %s\n" "${ARM}" "${STATUS}"
done

echo ""
echo "================ 4. Latest Log Tails ============="
for LF in $(ls -1t /2TB/cjy/logs/Gaussian-STFA/fe3dgs_gpu*.log /2TB/cjy/logs/Gaussian-STFA/vanfix_gpu*.log 2>/dev/null | head -n 3); do
  echo "--- ${LF} ---"
  tail -n 8 "${LF}"
done

if [[ -f "/2TB/cjy/Gaussian-STFA/run.log" ]]; then
  echo "--- /2TB/cjy/Gaussian-STFA/run.log ---"
  tail -n 5 "/2TB/cjy/Gaussian-STFA/run.log"
fi

if [[ -f "/2TB/cjy/logs/watch_up.log" ]]; then
  echo "--- /2TB/cjy/logs/watch_up.log ---"
  tail -n 6 "/2TB/cjy/logs/watch_up.log"
fi
