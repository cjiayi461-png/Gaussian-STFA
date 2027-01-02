#!/usr/bin/env bash
# Detached GPU 1 recovery queue. Keep fd 9 across setsid and workers, never in watch_up.
set -euo pipefail
unset LD_LIBRARY_PATH
cd -P "$(dirname "$0")"
lab=/2TB/cjy
[[ "$PWD" == "$lab/"* ]] || { echo "Run from a checkout under $lab"; exit 1; }
umask 077
if [[ $# == 0 ]]; then
  if [[ ${CUDA_VISIBLE_DEVICES+x} && "$CUDA_VISIBLE_DEVICES" != 1 && "$CUDA_VISIBLE_DEVICES" != 0,1 ]]; then
    echo "Recovery queue requires GPU 1. Check your allocation."; exit 1
  fi
  exec /usr/bin/env -i HOME="$lab/.queue_home" LANG=C.UTF-8 \
    PATH="$lab/envs/stfa_cjy/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 \
    TMPDIR="$lab/tmp" XDG_CACHE_HOME="$lab/.cache" /bin/bash ./q.sh --launch
fi
base="$PWD/work_dirs/gpu1_recovery"
logs="$base/logs"
state="$lab/ms_cache/fix400_gpu1.state"

# Replace only a verified, sleeping GPU 1 scheduler, never an active worker.
if [[ "$1" == reload ]]; then
  [[ ${2:-} =~ ^[1-9][0-9]*$ && -s "$state" ]] || exit 2
  read -r pid log < "$state"
  [[ "$pid" == "$2" && "$log" == "$logs"/fix400_gpu1_*.log ]] || {
    echo "Queue identity changed. Run bash q.sh status"; exit 1;
  }
  if [[ -d "/proc/$pid" ]]; then
    proc="/proc/$pid"
    refuse() { echo "Not a sleeping GPU 1 scheduler. Left it running. Check bash q.sh status"; exit 1; }
    [[ -O "$proc" && "$proc/cwd" -ef "$PWD" && "$proc/fd/1" -ef "$log" &&
       "$proc/fd/9" -ef "$state.lock" ]] || refuse
    [[ "$(tr '\0' ' ' < "$proc/cmdline")" == "bash ./q.sh --worker " ]] || refuse
    child=$(cat "$proc/task/$pid/children")
    [[ "$child" =~ ^([0-9]+)[[:space:]]*$ ]] || refuse
    child="${BASH_REMATCH[1]}"
    [[ "$(tr '\0' ' ' < "/proc/$child/cmdline")" == "sleep 120 " ]] || refuse
    [[ "$(tail -n 1 "$log")" == *"waiting for GPU 1 "* || "$(tail -n 1 "$log")" == *"retry in 120s"* ]] || refuse
    kill -TERM "$pid"
    if [[ -O "/proc/$child" && "/proc/$child/fd/9" -ef "$state.lock" &&
          "$(tr '\0' ' ' < "/proc/$child/cmdline")" == "sleep 120 " ]]; then
      kill -TERM "$child" || true
    fi
  fi
  flock -w 130 "$state.lock" true || { echo "Queue lock still busy"; exit 1; }
  exec bash ./q.sh
fi

if [[ "$1" == status ]]; then
  [[ -s "$state" ]] || { echo "No GPU 1 queue state"; exit 1; }
  read -r pid log < "$state"
  [[ "$log" == "$logs"/fix400_gpu1_*.log ]] || exit 1
  echo "Queue PID=$pid"
  tail -n 8 "$log"
  latest=$(grep ' GPU=1 PID=' "$log" | tail -1 || true)
  if [[ -n "$latest" ]]; then
    worker_log="${latest##* log=}"
    [[ "$worker_log" == "$logs/"*.log ]] && tail -n 8 "$worker_log"
  fi
  exit 0
fi

if [[ "$1" == --launch ]]; then
  for path in "$base" "$logs" "$base/van_fix400" "$base/ped_fix400"; do
    [[ "$(realpath -m "$path")" == "$path" ]] || { echo "Unexpected recovery symlink: $path"; exit 1; }
  done
  for path in "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CACHE_HOME/kitti_preload" \
              "$logs" "$lab/ms_cache" "$base" "$base/van_fix400" "$base/ped_fix400" "$lab/envs/stfa_cjy"; do
    [[ "$(realpath -m "$path")" == "$lab/"* ]] || { echo "Path outside $lab: $path"; exit 1; }
  done
  for tool in flock setsid nvidia-smi pgrep timeout; do command -v "$tool" >/dev/null; done
  [[ -x "$lab/envs/stfa_cjy/bin/python" && -d "$lab/kitti_link" ]] || {
    echo "Missing lab environment or KITTI link"; exit 1;
  }
  mkdir -p "$logs" "$lab/ms_cache" "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
  "$lab/envs/stfa_cjy/bin/python" -I -B -c 'import sys; assert sys.prefix == sys.argv[1], sys.prefix' "$lab/envs/stfa_cjy"
  uuid=$(timeout -k 5 20 nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader,nounits) || {
    echo "Cannot identify GPU 1. No fallback to GPU 0."; exit 1;
  }
  [[ "$uuid" =~ ^GPU-[a-fA-F0-9-]+$ ]] || { echo "Invalid GPU 1 UUID: $uuid"; exit 1; }
  export CUDA_VISIBLE_DEVICES="$uuid"
  # The old queue may still own its lock. Never touch its state or processes.
  exec 9>"$state.lock"
  if ! flock -n 9; then
    echo "Queue or upload already active. No new queue started. See $state"
    exit 0
  fi
  log="$logs/fix400_gpu1_$(date +%Y%m%d_%H%M%S)_$$.log"
  setsid bash ./q.sh --worker >>"$log" 2>&1 </dev/null &
  printf '%s\t%s\n' "$!" "$log" > "$state"
  echo "GPU 1 ($uuid) queue PID=$!  Log: $log"
  exit 0
fi
[[ "$1" == --worker ]] && flock -n 9 || exit 2
trap 'rc=$?; echo "$(date -Is) queue exit=$rc"' EXIT
export SIAMMO_BATCH_SIZE=128

idle() {
  local used pids rc current workers
  if workers=$(pgrep -f '(^|[ /])(_fe_gpu_worker|_van_fix_worker)\.sh[ ]+1([ ]|$)'); then
    echo "GPU 1 worker PID(s): $workers"; return 1
  else
    rc=$?
    [[ $rc == 1 ]] || { echo "pgrep failed (rc=$rc)"; return 1; }
  fi
  current=$(timeout -k 5 20 nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader,nounits) || {
    echo "GPU 1 UUID query failed (rc=$?)"; return 1;
  }
  [[ "$current" == "$CUDA_VISIBLE_DEVICES" ]] || { echo "GPU 1 identity changed: $current"; return 1; }
  used=$(timeout -k 5 20 nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits) || {
    echo "GPU 1 memory query failed (rc=$?)"; return 1;
  }
  pids=$(timeout -k 5 20 nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits) || {
    echo "GPU 1 compute query failed (rc=$?)"; return 1;
  }
  used="${used//[[:space:]]/}"
  [[ -z "${pids//[[:space:]]/}" ]] || { echo "GPU 1 compute PID(s): $pids"; return 1; }
  [[ "$used" =~ ^[0-9]+$ ]] && (( 10#$used <= 1000 )) || {
    echo "GPU 1 memory busy or unreadable: $used MiB"; return 1;
  }
  echo "$(date -Is) GPU 1 idle ($used MiB, no compute PIDs)"
}

# Explicit allowlist: never schedule Van F0, even if its eval marker is missing.
for task in van:arm3_method_b_3dgs ped:arm0_hard_mean ped:arm3_method_b_3dgs; do
  IFS=: read -r cat arm <<< "$task"
  root="$base/${cat}_fix400/fe3dgs_${cat}_fix400ep"
  [[ "$(realpath -m "$root/$arm")" == "$root/$arm" ]] || exit 1
  done_file="$root/$arm/.eval_done"
  if [[ -f "$done_file" ]]; then echo "$task already complete"; continue; fi
  echo "$(date -Is) waiting for GPU 1 ($CUDA_VISIBLE_DEVICES) before $task"
  until idle && sleep 30 && idle; do echo "$(date -Is) retry in 120s"; sleep 120; done
  if [[ -f "$done_file" ]]; then echo "$task completed while waiting"; continue; fi
  log="$logs/${cat}fix_gpu1_${arm}_$(date +%Y%m%d_%H%M%S)_$$.log"
  bash scripts/_van_fix_worker.sh 1 "$cat" "$arm" >"$log" 2>&1 &
  pid=$!
  printf '%s\t%s\n' "$pid" "$log" > "$lab/ms_cache/recovery_${cat}fix_gpu1.state"
  echo "$(date -Is) $task GPU=1 PID=$pid log=$log"
  if ! wait "$pid" || [[ ! -f "$done_file" ]]; then
    echo "STOP: $task failed or missing .eval_done. Check $log before restarting."
    exit 1
  fi
  echo "$(date -Is) $task evaluated"
done
echo "GPU 1 recovery queue complete"
