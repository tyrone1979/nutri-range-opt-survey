#!/usr/bin/env bash
set -euo pipefail
cd /home/zhaolei/nutri-range-opt-survey
mkdir -p results/logs results/raw
# archive note only; do not delete v1 CSVs
nohup env FAMILY_MODE=smoke FAMILY_REPS=3 FAMILY_WORKERS=24 FAMILY_MEAL=0 \
  FAMILY_OUT=results/raw/family_labels_smoke_v2.csv \
  PYTHONPATH=. /home/zhaolei/anaconda3/envs/re/bin/python -u scripts/run_family_labels.py \
  > results/logs/family_smoke_v2.log 2>&1 &
echo SMOKE_PID=$!
sleep 6
pgrep -af 'FAMILY_MODE=smoke|family_labels_smoke_v2|run_family_labels' | head -5 || true
tail -n 15 results/logs/family_smoke_v2.log || true
