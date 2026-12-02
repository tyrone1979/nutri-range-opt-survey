#!/usr/bin/env bash
set -euo pipefail
cd /home/zhaolei/nutri-range-opt-survey
LOG=results/logs/family_smoke_v2.log
OUT=results/raw/family_labels_smoke_v2.csv
while pgrep -f 'scripts/run_family_labels.py' >/dev/null; do
  # only wait while smoke/train/holdout of this chain; check log mode
  if grep -q 'mode=smoke' "$LOG" 2>/dev/null || [[ ! -f "$OUT" ]]; then
    n=0
    [[ -f ${OUT}.partial.csv ]] && n=$(wc -l < ${OUT}.partial.csv)
    echo "$(date '+%H:%M:%S') smoke partial=$n"
    sleep 60
  else
    break
  fi
done
# Wait specifically for smoke process end: poll until OUT exists and no run_family_labels
while pgrep -f 'scripts/run_family_labels.py' >/dev/null; do
  sleep 30
done
if [[ ! -f "$OUT" ]]; then
  echo "smoke failed" >&2
  tail -n 50 "$LOG" >&2 || true
  exit 1
fi
echo "smoke done rows=$(wc -l < "$OUT"); starting train_fit_v2"
nohup env FAMILY_MODE=train_fit FAMILY_REPS=5 FAMILY_WORKERS=24 FAMILY_MEAL=0 \
  FAMILY_OUT=results/raw/family_labels_train_fit_v2.csv \
  PYTHONPATH=. /home/zhaolei/anaconda3/envs/re/bin/python -u scripts/run_family_labels.py \
  > results/logs/family_train_fit_v2.log 2>&1 &
echo TRAIN_PID=$!
