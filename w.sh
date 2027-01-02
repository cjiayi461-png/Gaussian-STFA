#!/usr/bin/env bash
# Manual ModelScope upload. Training launchers may only disable the old daemon.
set -euo pipefail
unset LD_LIBRARY_PATH
root="$(cd "$(dirname "$0")" && pwd -P)"
cache=/2TB/cjy/ms_cache
mkdir -p "$cache"
state="$cache/gaussian_stfa_upload_state.json"
python=/2TB/cjy/envs/stfa_cjy/bin/python
[[ -x "$python" ]] || python=python3

if [[ "${1:-}" == --gpu1 ]]; then
  shift
  [[ $# == 0 || ( $# == 1 && "$1" == --dry-run ) ]] || exit 2
  exec 8>"$cache/fix400_gpu1.state.lock"
  flock -n 8 || { echo "GPU 1 queue or upload active"; exit 1; }
  export MODELSCOPE_CACHE="$cache"
  exec "$python" -B -u "$root/watch_up.py" --once --gpu1 --repo-root "$root" \
    --uploader /2TB/cjy/u --state-file "$cache/gpu1_upload_state.json" "$@"
fi

# Match the exact legacy launcher argv, never a trainer or a manual upload.
"$python" -B - "$root" "$state" <<'PY'
import os, signal, sys, time
from pathlib import Path
root, state = sys.argv[1:]
for proc in Path('/proc').glob('[0-9]*'):
    try:
        if proc.stat().st_uid != os.getuid():
            continue
        args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        if '--interval' not in args or '--state-file' not in args or '--repo-root' not in args:
            continue
        if args[args.index('--state-file') + 1] != state:
            continue
        if os.path.realpath(args[args.index('--repo-root') + 1]) != root:
            continue
        if not any(a.endswith('/watch_up.py') and os.path.realpath(a) == root + '/watch_up.py' for a in args):
            continue
        pid = int(proc.name)
        os.kill(pid, signal.SIGTERM)
        print('Stopped legacy auto-upload daemon', pid)
        for _ in range(50):
            if not (proc / 'cmdline').read_bytes():
                break
            time.sleep(0.1)
        else:
            sys.exit('Legacy daemon still active')
    except (FileNotFoundError, ProcessLookupError, IndexError):
        continue
PY
[[ "${1:-}" != --stop-old ]] || exit 0
[[ $# == 0 || ( $# == 1 && "$1" == --dry-run ) ]] || exit 2
exec 7>"$cache/fix400_gpu1.state.lock"
flock -n 7 || { echo "GPU 1 queue or upload active"; exit 1; }
exec 8>"$cache/fix400_queue.state.lock"
flock -n 8 || { echo "Queue or upload still active. Wait for completion."; exit 1; }
if pgrep -f '(^|[ /])(_fe_gpu_worker|_van_fix_worker)\.sh([ ]|$)' >/dev/null; then
  echo "Training workers still active. Wait for completion."
  exit 1
fi
export MODELSCOPE_CACHE="$cache"
exec "$python" -B -u "$root/watch_up.py" --once --repo-root "$root" \
  --uploader /2TB/cjy/u --state-file "$state" "$@"
