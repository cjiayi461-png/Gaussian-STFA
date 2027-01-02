#!/usr/bin/env bash
set -euo pipefail
lab=$(mktemp -d)
trap 'rm -rf "$lab"' EXIT
mkdir -p "$lab/repo" "$lab/ms_cache" "$lab/logs/Gaussian-STFA"
sed "s|^lab=.*|lab=$lab|" recover.sh > "$lab/repo/recover.sh"
cd "$lab/repo"
export arm="$PWD/work_dirs/van_fix400/fe3dgs_van_fix400ep/arm3_method_b_3dgs"
export log="$lab/logs/Gaussian-STFA/vanfix_gpu0_test.log" cache="$lab/ms_cache"
mkdir -p "$arm/.claim_lock"
echo 'touch new_queue' > q.sh
cat > train.py <<'PY'
import os,time
print('RuntimeError: index_add_(): Number of indices (30720) should be equal to source size(dim): (2498)')
open('pid','w').write(str(os.getpid()))
time.sleep(10)
PY
cat > worker <<'SH'
echo "$$ $log" > "$cache/vanfix_gpu0.state"
echo "$$" > "$arm/.claim_lock/pid"
python3 -B -u train.py configs/frontend_3dgs/van_fix400/kitti_van_fix400_arm3_method_b_3dgs.py --work-dir "$arm" > "$log"
exit $?
SH
cat > queue <<'SH'
echo "$$ log" > "$cache/fix400_queue.state"
exec 9>"$cache/fix400_queue.state.lock"
flock 9
bash worker
exit $?
SH
bash queue &
job=$!
for i in {1..40}; do [[ ! -s pid ]] || break; sleep 0.05; done
if bash recover.sh "$$"; then exit 1; fi
[[ ! -e new_queue ]]
bash recover.sh "$(cat pid)"
wait "$job" || true
[[ -e new_queue && ! -d "$arm" && -d "$lab/failed_runs" ]]
echo PASS
