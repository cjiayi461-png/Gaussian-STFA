#!/usr/bin/env bash
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed "s|/2TB/cjy|$tmp|g" w.sh > "$tmp/w.sh"
sed "s|/2TB/cjy|$tmp|g;s/default=10.0/default=0.01/" watch_up.py > "$tmp/watch_up.py"
cd "$tmp"
mkdir -p work_dirs
echo abc > work_dirs/out.log
printf '#!/bin/bash\necho "$1" >> calls\n[[ ! -f fail ]]\n' > u
chmod +x u
echo 'import time; time.sleep(20)' > legacy.py
cp watch_up.py new.py
cp legacy.py watch_up.py
python3 "$tmp/watch_up.py" --repo-root "$tmp" --state-file "$tmp/ms_cache/gaussian_stfa_upload_state.json" --interval 600 &
old=$!
python3 "$tmp/legacy.py" --interval 600 &
other=$!
sleep 0.2
bash w.sh --stop-old
if kill -0 "$old" 2>/dev/null; then exit 1; fi
kill -0 "$other"
kill "$other"
mv new.py watch_up.py
bash w.sh --dry-run
[[ ! -e calls ]]
touch fail
if bash w.sh; then exit 1; fi
rm fail
bash w.sh
bash w.sh
[[ $(wc -l < calls) == 2 ]]
exec 7>ms_cache/fix400_queue.state.lock
flock -n 7
mkdir -p work_dirs/gpu1_recovery
echo result > work_dirs/gpu1_recovery/new.log
ln -s "$tmp/work_dirs/out.log" work_dirs/gpu1_recovery/old.log
bash w.sh --gpu1
bash w.sh --gpu1
[[ $(wc -l < calls) == 3 && $(tail -1 calls) == */gpu1_recovery/new.log ]]
echo PASS
