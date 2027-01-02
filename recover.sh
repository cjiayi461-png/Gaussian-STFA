#!/usr/bin/env bash
# Explicit recovery for a failed Van F3 worker. No system-wide process matching.
set -euo pipefail
cd -P "$(dirname "$0")"
lab=/2TB/cjy
[[ "$PWD" == "$lab/"* ]] || exit 1
unset LD_LIBRARY_PATH
pid="${1:?Usage: bash recover.sh FAILED_TRAIN_PID}"
[[ "$pid" =~ ^[1-9][0-9]+$ ]] || exit 2
arm="$PWD/work_dirs/van_fix400/fe3dgs_van_fix400ep/arm3_method_b_3dgs"
state="$lab/ms_cache/fix400_queue.state"
[[ "$(realpath -m "$arm")" == "$arm" && -d "$arm" ]] || exit 1
read -r worker log < "$lab/ms_cache/vanfix_gpu0.state"
read -r queue _ < "$state"
[[ "$log" == "$lab/logs/Gaussian-STFA/vanfix_gpu0_"*.log && -f "$log" ]] || exit 1
tail -n 4 "$log" | grep -Eq 'RuntimeError: index_add_?.*Number of indices' || {
  echo "Expected Van scatter error not found. Stopping."; exit 1;
}
echo "Checking failed Van F3 PID $pid against $log"
if [[ -d /proc/$pid ]]; then
  # Check live identity and the specific failed stdout before signalling just the trainer.
  [[ -O /proc/$pid && /proc/$pid/fd/1 -ef "$log" && /proc/$pid/cwd -ef "$PWD" ]]
  [[ "$(ps -o ppid= -p "$pid" | tr -d ' ')" == "$worker" ]]
  [[ "$(ps -o ppid= -p "$worker" | tr -d ' ')" == "$queue" ]]
  mapfile -d '' -t args < "/proc/$pid/cmdline"
  [[ "${args[3]}" == train.py && "${args[4]}" == configs/frontend_3dgs/van_fix400/kitti_van_fix400_arm3_method_b_3dgs.py ]]
  [[ "${args[5]}" == --work-dir && "${args[6]}" == "$arm" ]]
  echo "Sending TERM to failed Van F3 trainer $pid only"
  kill -TERM "$pid"
fi
(
  exec 8>"$state.lock"
  flock -w 30 8 || { echo "Queue lock still held. Check pstree -ap $queue"; exit 1; }
  [[ ! -d /proc/$pid && ! -d /proc/$worker && ! -d /proc/$queue ]] || exit 1
  if [[ ! -f "$arm/.eval_done" && ! -f "$arm/epoch_400.pth" && ! -f "$arm/last_checkpoint" ]]; then
    [[ -f "$arm/.claim_lock/pid" && "$(cat "$arm/.claim_lock/pid")" == "$worker" ]] || {
      echo "Old claim does not match. No files moved."; exit 1;
    }
    backup="$lab/failed_runs/van_f3_${pid}_$(date +%Y%m%d_%H%M%S)"
    [[ "$(realpath -m "$backup")" == "$backup" && ! -e "$backup" ]] || exit 1
    mkdir -p "$lab/failed_runs"
    mv -T "$arm" "$backup"
    echo "Preserved failed attempt in $backup. No full checkpoint: Van F3 starts fresh."
  fi
)
exec bash q.sh
