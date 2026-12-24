#!/usr/bin/env bash
# Detached tmux runner on Gaussian-STFA GCP L4:
# 1. Verify checkpoint slimming policy unit test
# 2. Safely prune redundant historical 40ep epoch_*.pth weights (preserving best_*, ep25/30/40/95, last_checkpoint)
# 3. Resume baseline (Ep40 -> Ep125) and gaussian (Ep40 -> Ep125) under identical Cosine LR schedule
# 4. Run full Valid + Test + 4 causal interventions + #4/#106/zero-echo/>2m anatomy evaluation
# 5. Wait up to 15 min for host transfer confirmation, then auto shutdown preserving disk.
set -Eeuo pipefail
umask 077

REPO_DIR="$1"
PY="$2"
KITTI_DIR="$3"

cd "$REPO_DIR"
ulimit -Sn 65536
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

OUT_ROOT="$REPO_DIR/work_dirs/ep125_resume"
mkdir -p "$OUT_ROOT"
echo $$ > "$OUT_ROOT/queue_ep125.pid"

mark(){
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$OUT_ROOT/status.log"
}
fail(){
  s=$?
  trap - ERR
  mark "FAILED line=$1 exit=$s"
  exit "$s"
}
trap 'fail $LINENO' ERR

mark "df_before_prune"
df -h / | tee -a "$OUT_ROOT/disk_audit.log"

mark "test_checkpoint_policy"
"$PY" -B -u tests/test_checkpoint_policy.py > "$OUT_ROOT/test_checkpoint_policy.log" 2>&1

mark "prune_40ep_redundant_weights"
"$PY" -B -u scripts/prune_checkpoints.py "$REPO_DIR/work_dirs" \
  --keep 15 25 30 40 95 \
  --manifest "$OUT_ROOT/prune_40ep_manifest.csv" \
  --apply | tee -a "$OUT_ROOT/prune_40ep.log"

mark "df_after_prune"
df -h / | tee -a "$OUT_ROOT/disk_audit.log"

S1_ROOT="$REPO_DIR/work_dirs/prelim_stage1_e40_s42"
for arm in baseline gaussian; do
  EP40="$S1_ROOT/$arm/epoch_40.pth"
  test -f "$EP40"
  if [[ ! -f "$OUT_ROOT/$arm/epoch_125.pth" ]]; then
    mark "train_ep125 $arm"
    "$PY" -B -u scripts/train_ep125_resume.py \
      --arm "$arm" \
      --kitti-dir "$KITTI_DIR" \
      --ep40-ckpt "$EP40" \
      --work-dir "$OUT_ROOT/$arm" \
      --batch-size 128 \
      --seed 42 >> "$OUT_ROOT/train_${arm}.log" 2>&1
  fi
  mark "done_train $arm"
done

if [[ ! -f "$OUT_ROOT/COMPLETE_EP125.json" ]]; then
  mark "eval_ep125_suite"
  "$PY" -B -u scripts/eval_ep125_suite.py \
    --kitti-dir "$KITTI_DIR" \
    --resume-root "$OUT_ROOT" \
    --stage1-40ep-root "$S1_ROOT" > "$OUT_ROOT/eval_ep125_suite.log" 2>&1
fi

mark "COMPLETE_EP125"
sync

for n in $(seq 1 90); do
  if [[ -f "$OUT_ROOT/drive_received.flag" ]]; then break; fi
  sleep 10
done

mark "shutdown"
sync
sudo -n /sbin/shutdown -h now
