#!/usr/bin/env bash
set -euo pipefail
cd /home/zhaolei/nutri-range-opt-survey
pkill -f 'scripts/run_same_family_labels.py' || true
pkill -f 'wait_eval_same_family_v2' || true
sleep 2
rm -f /home/zhaolei/nutri-range-opt-survey/..partial.csv
rm -f results/raw/family_labels_same_family_v2.csv
rm -f results/raw/family_labels_same_family_v2.csv.partial.csv
mkdir -p results/logs results/raw
nohup env SAME_FAMILY_REPS=30 SAME_FAMILY_WORKERS=24 SAME_FAMILY_MEAL=0 \
  SAME_FAMILY_OUT=results/raw/family_labels_same_family_v2.csv \
  PYTHONPATH=. /home/zhaolei/anaconda3/envs/re/bin/python -u scripts/run_same_family_labels.py \
  > results/logs/family_same_family_v2.log 2>&1 &
echo LABEL_PID=$!
sleep 8
nohup bash scripts/wait_eval_same_family_v2.sh > results/logs/wait_eval_same_family_v2.log 2>&1 &
echo WAIT_PID=$!
sleep 3
pgrep -af run_same_family_labels || true
tail -n 15 results/logs/family_same_family_v2.log || true
tail -n 5 results/logs/wait_eval_same_family_v2.log || true
