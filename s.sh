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
ps -eo pid,ppid,etime,cmd | grep -E "(_fe_gpu_worker\.sh|run_lab_3schemes|train\.py|eval_ablation\.py|watch_up\.py)" | grep -v "grep -E" || echo "(no active training or watch_up processes)"
echo ""
echo "================ 2b. Disk & Mount Health ========="
df -h / /2TB 2>/dev/null | head -n 4
mount | grep ' on / ' 2>/dev/null || true

echo ""
echo "================ 3. Arm Queue Progress ==========="
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for CAT in car ped van cyc; do
  FOUND_WR=""
  for WR in "${REPO_ROOT}/work_dirs/frontend_3dgs_${CAT}_100ep" "/2TB/cjy/work_dirs/Gaussian-STFA-FE/frontend_3dgs_${CAT}_100ep" "/2TB/cjy/work_dirs/Gaussian-STFA/fe3dgs_${CAT}_100ep"; do
    if [[ -d "${WR}" ]]; then
      FOUND_WR="${WR}"
      break
    fi
  done
  for ARM in arm0_hard_mean arm1_ctrl_a_geom arm2_ctrl_b0_trilinear arm3_method_b_3dgs; do
    STATUS="pending"
    if [[ -n "${FOUND_WR}" ]]; then
      AD="${FOUND_WR}/${ARM}"
      if [[ -f "${AD}/.eval_done" ]]; then
        STATUS="DONE ($(cat "${AD}/.eval_done"))"
      elif [[ -d "${AD}/.claim_lock" ]]; then
        STATUS="RUNNING ($(tr '\n' ' ' < "${AD}/.claim_lock/gpu" 2>/dev/null || true) PID=$(tr '\n' ' ' < "${AD}/.claim_lock/pid" 2>/dev/null || true))"
      elif [[ -f "${AD}/epoch_100.pth" ]]; then
        STATUS="TRAIN_DONE (pending eval/probe)"
      elif [[ -f "${AD}/last_checkpoint" ]]; then
        STATUS="PARTIAL ($(basename "$(cat "${AD}/last_checkpoint")"))"
      fi
    fi
    printf "  [%-3s] %-24s : %s\n" "${CAT}" "${ARM}" "${STATUS}"
  done
done

echo ""
echo "================ 4. Latest Log Tails ============="
for LF in $(ls -1t /2TB/cjy/logs/Gaussian-STFA/fe3dgs_gpu*.log 2>/dev/null | head -n 2); do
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
