#!/usr/bin/env bash
# One detached lab queue. Keep fd 9 across setsid and workers, never in watch_up.
set -euo pipefail
unset LD_LIBRARY_PATH
cd -P "$(dirname "$0")"
lab=/2TB/cjy
[[ "$PWD" == "$lab/"* ]] || { echo "Run from a checkout under $lab"; exit 1; }
umask 077
if [[ $# == 0 ]]; then
  if [[ ${CUDA_VISIBLE_DEVICES+x} && "$CUDA_VISIBLE_DEVICES" != 0,1 ]]; then
    echo "Dual GPU queue requires both devices. Check your allocation."; exit 1
  fi
  exec /usr/bin/env -i HOME="$lab/.queue_home" LANG=C.UTF-8 \
    PATH="$lab/envs/stfa_cjy/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 \
    TMPDIR="$lab/tmp" XDG_CACHE_HOME="$lab/.cache" /bin/bash ./q.sh --launch
fi
logs="$lab/logs/Gaussian-STFA"
state="$lab/ms_cache/fix400_queue.state"
base="$lab/work_dirs/Gaussian-STFA-FE"
[[ "$PWD" != "$lab/"* ]] || base="$PWD/work_dirs"

if [[ "$1" == --launch ]]; then
  for path in "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CACHE_HOME/kitti_preload" \
              "$logs" "$lab/ms_cache" "$base" "$base/van_fix400" "$base/ped_fix400" "$lab/envs/stfa_cjy"; do
    [[ "$(realpath -m "$path")" == "$lab/"* ]] || { echo "Path outside $lab: $path"; exit 1; }
  done
  for tool in flock setsid nvidia-smi pgrep; do command -v "$tool" >/dev/null; done
  [[ -x "$lab/envs/stfa_cjy/bin/python" && -d "$lab/kitti_link" ]] || {
    echo "Missing lab environment or KITTI link"; exit 1;
  }
  mkdir -p "$logs" "$lab/ms_cache" "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
  "$lab/envs/stfa_cjy/bin/python" -I -B -c 'import sys; assert sys.prefix == sys.argv[1], sys.prefix' "$lab/envs/stfa_cjy"
  bash w.sh --stop-old
  exec 9>"$state.lock"
  if ! flock -n 9; then
    echo "Queue already active. See $state"
    exit 0
  fi
  log="$logs/fix400_queue_$(date +%Y%m%d_%H%M%S)_$$.log"
  setsid bash ./q.sh --worker >>"$log" 2>&1 </dev/null &
  printf '%s\t%s\n' "$!" "$log" > "$state"
  echo "Queue PID=$!  Log: $log"
  exit 0
fi
[[ "$1" == --worker ]] && flock -n 9 || exit 2
trap 'rc=$?; echo "$(date -Is) queue exit=$rc"' EXIT
export SIAMMO_BATCH_SIZE=128

idle() {
  local slot used pids rc
  # Existing queues may briefly have no CUDA context between jobs.
  if pgrep -f '(^|[ /])(_fe_gpu_worker|_van_fix_worker)\.sh([ ]|$)' >/dev/null; then
    return 1
  else
    rc=$?
    [[ $rc == 1 ]] || return 1
  fi
  for slot in 0 1; do
    used=$(nvidia-smi -i "$slot" --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
    pids=$(nvidia-smi -i "$slot" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    [[ -z "$pids" && "$used" =~ ^[0-9]+$ ]] && (( used <= 1000 )) || return 1
  done
}

complete() {
  [[ -f "$root/arm0_hard_mean/.eval_done" && -f "$root/arm3_method_b_3dgs/.eval_done" ]]
}

for cat in van ped; do
  root="$base/${cat}_fix400/fe3dgs_${cat}_fix400ep"
  if complete; then echo "$cat already complete"; continue; fi
  echo "$(date -Is) waiting for both GPUs before $cat"
  until idle && sleep 30 && idle; do sleep 120; done
  if complete; then echo "$cat completed while waiting"; continue; fi
  workers=()
  for slot in 0 1; do
    log="$logs/${cat}fix_gpu${slot}_$(date +%Y%m%d_%H%M%S)_$$.log"
    bash scripts/_van_fix_worker.sh "$slot" "$cat" >"$log" 2>&1 &
    workers+=("$!")
    printf '%s\t%s\n' "$!" "$log" > "$lab/ms_cache/${cat}fix_gpu${slot}.state"
    echo "$(date -Is) $cat GPU=$slot PID=$! log=$log"
  done
  failed=0
  for pid in "${workers[@]}"; do
    wait "$pid" || { echo "worker $pid failed ($?)"; failed=1; }
  done
  if (( failed )) || ! complete; then
    echo "STOP: $cat failed or missing .eval_done. Check worker logs before restarting."
    exit 1
  fi
  echo "$(date -Is) $cat both arms evaluated"
done
echo "Van and Ped Fix400 complete"
