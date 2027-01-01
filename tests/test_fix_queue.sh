#!/usr/bin/env bash
# Exercise the detached queue with fake GPUs and workers, entirely under /tmp.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed "s|^lab=.*|lab=$tmp/lab|" q.sh > "$tmp/q.sh"
mkdir -p "$tmp/lab/repo"
mv "$tmp/q.sh" "$tmp/lab/repo/"
cd "$tmp"
cd lab
mkdir -p envs/stfa_cjy/bin kitti_link repo/scripts ms_cache
ln -s /bin/true envs/stfa_cjy/bin/python
cd repo
ln -s ../ms_cache ms_cache
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH=/unrelated PYTHONUSERBASE=/unrelated LD_LIBRARY_PATH=/unrelated
echo '[[ "$1" == --stop-old ]]' > w.sh
printf '#!/bin/bash\nexit 1\n' > pgrep
printf '#!/bin/bash\n/bin/sleep 0.05\n' > sleep
cat > nvidia-smi <<'MOCK'
#!/bin/bash
if [[ "$*" == *memory.used* ]]; then echo 22; elif [[ -f busy ]]; then echo 123; fi
MOCK
chmod +x pgrep sleep nvidia-smi
mv pgrep sleep nvidia-smi ../envs/stfa_cjy/bin/
cat > scripts/_van_fix_worker.sh <<'MOCK'
set -eu
[[ "$HOME" == "${PWD%/*}/.queue_home" && "$PYTHONNOUSERSITE" == 1 ]]
[[ -z "${PYTHONPATH:-}${LD_LIBRARY_PATH:-}${PYTHONUSERBASE:-}" ]]
arm=arm0_hard_mean
if [[ $1 == 1 ]]; then arm=arm3_method_b_3dgs; /bin/sleep 0.1; fi
dir="work_dirs/${2}_fix400/fe3dgs_${2}_fix400ep/$arm"
[[ ! -f "$dir/.eval_done" ]] || exit 0
echo "$2 $1" >> events
if [[ -f fail && $2 == van && $1 == 1 ]]; then exit 7; fi
mkdir -p "$dir"
touch "$dir/.eval_done"
MOCK
finish() {
  read -r pid log < ms_cache/fix400_queue.state
  for i in {1..100}; do
    if grep -q 'queue exit=' "$log"; then break; fi
    /bin/sleep 0.05
  done
  cat "$log"
  grep -q "queue exit=$1" "$log"
  /bin/sleep 0.1
}
touch busy fail
bash q.sh
/bin/sleep 0.25
bash q.sh | grep 'already active'
[[ ! -f events ]]
rm busy
finish 1
! grep -q ped events
rm fail
bash q.sh
finish 0
[[ $(cut -d' ' -f1 events | xargs) == 'van van van ped ped' ]]
bash q.sh
finish 0
[[ $(wc -l < events) == 5 ]]
echo PASS
