#!/usr/bin/env bash
# Exercise the detached queue with fake GPUs and workers, entirely under /tmp.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed "s|^lab=.*|lab=$tmp/lab|" q.sh > "$tmp/q.sh"
mkdir -p "$tmp/lab/repo"
mv "$tmp/q.sh" "$tmp/lab/repo/"
mkdir -p "$tmp/lab/repo/scripts"
sed "s|/2TB/cjy|$tmp/lab|g" scripts/_van_fix_worker.sh > "$tmp/lab/repo/scripts/_van_fix_worker.sh"
cd "$tmp"
cd lab
mkdir -p envs/stfa_cjy/bin kitti_link repo/scripts ms_cache

cd repo
ln -s ../ms_cache ms_cache
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH=/unrelated PYTHONUSERBASE=/unrelated LD_LIBRARY_PATH=/unrelated
echo '[[ "$1" == --stop-old ]]' > w.sh
printf '#!/bin/bash\nexit 1\n' > pgrep
printf '#!/bin/bash\nif [[ -e busy && "$1" == 120 ]]; then exec -a sleep /bin/sleep 120; fi\n/bin/sleep 0.05\n' > sleep
cat > nvidia-smi <<'MOCK'
#!/bin/bash
if [[ "$*" == *query-gpu=uuid* ]]; then
  [[ "$2" == 1 && ! -f missing ]] || exit 1
  echo GPU-abcd-1234; exit 0
fi
[[ "$2" == 1 ]] || exit 1
if [[ "$*" == *memory.used* ]]; then echo " 1 "; elif [[ -f busy ]]; then echo 123; fi
MOCK
chmod +x pgrep sleep nvidia-smi
mv pgrep sleep nvidia-smi ../envs/stfa_cjy/bin/
cat > ../envs/stfa_cjy/bin/python <<'MOCK'
#!/bin/bash
set -eu
[[ "$HOME" == "${PWD%/*}/.queue_home" && "$PYTHONNOUSERSITE" == 1 ]]
[[ -z "${LD_LIBRARY_PATH:-}${PYTHONUSERBASE:-}" ]]
if [[ "$1" == -I ]]; then [[ -z "${PYTHONPATH:-}" ]]; exit; fi
[[ "$CUDA_VISIBLE_DEVICES" == GPU-abcd-1234 && "$PYTHONPATH" == "$PWD" ]]
if [[ "$*" == *" train.py "* ]]; then
  echo "$4" >> events
  if [[ -f fail && "$4" == *van* ]]; then exit 7; fi
  touch "$6/epoch_400.pth"
elif [[ "$*" == *resolve-ckpts* ]]; then
  printf 'ep400\tstub.pth\n'
fi
MOCK
chmod +x ../envs/stfa_cjy/bin/python
finish() {
  read -r pid log < ms_cache/fix400_gpu1.state
  for i in {1..100}; do
    if grep -q 'queue exit=' "$log"; then break; fi
    /bin/sleep 0.05
  done
  cat "$log"
  grep -q "queue exit=$1" "$log"
  /bin/sleep 0.1
}
exec 7>ms_cache/fix400_queue.state.lock
flock -n 7
echo OLD > ms_cache/fix400_queue.state
old=work_dirs/van_fix400/fe3dgs_van_fix400ep
mkdir -p "$old/arm3_method_b_3dgs/.claim_lock" "$old/arm0_hard_mean" "$old/eval_json"
touch "$old/arm0_hard_mean/.eval_done" "$old/eval_json/arm0_hard_mean_ep100_test.json"
touch missing
if bash q.sh; then exit 1; fi
rm missing
if CUDA_VISIBLE_DEVICES=0 bash q.sh; then exit 1; fi
touch busy fail
CUDA_VISIBLE_DEVICES=1 bash q.sh
/bin/sleep 0.25
bash q.sh | grep 'already active'
[[ ! -f events ]]
read -r waiting log < ms_cache/fix400_gpu1.state
grep -q 'GPU 1 compute PID(s): 123' "$log"
if bash q.sh reload 999999; then exit 1; fi
rm busy
bash q.sh reload "$waiting"
read -r restarted _ < ms_cache/fix400_gpu1.state
[[ "$waiting" != "$restarted" ]]
finish 1
[[ $(wc -l < events) == 1 ]]
rm fail
bash q.sh
finish 0
bash q.sh status | grep 'GPU 1 recovery queue complete'
sed 's|.*/||' events > actual
diff -u - actual <<'EXPECTED'
kitti_van_fix400_arm3_method_b_3dgs.py
kitti_van_fix400_arm3_method_b_3dgs.py
kitti_ped_fix400_arm0_hard_mean.py
kitti_ped_fix400_arm3_method_b_3dgs.py
EXPECTED
new=work_dirs/gpu1_recovery/van_fix400/fe3dgs_van_fix400ep
[[ -L "$new/arm0_hard_mean" && -f "$new/eval_json/arm0_hard_mean_ep100_test.json" ]]
[[ -d "$old/arm3_method_b_3dgs/.claim_lock" && ! -e "$old/arm3_method_b_3dgs/epoch_400.pth" ]]
[[ "$(cat ms_cache/fix400_queue.state)" == OLD ]]
bash q.sh
finish 0
[[ $(wc -l < events) == 4 ]]
echo PASS
