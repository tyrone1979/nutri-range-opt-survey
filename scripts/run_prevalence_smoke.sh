#!/bin/bash
cd ~/nutri-range-opt-survey || exit 1
pkill -f prevalence_certificates.py || true
sleep 1
mkdir -p results/logs results/prereg
export PREVALENCE_LIMIT=40
export PREVALENCE_TRIES=40
export PREVALENCE_ROWS=2500
export PREVALENCE_OUT=results/prereg/target_prevalence_smoke.json
export PYTHONPATH=.
nohup ~/anaconda3/envs/re/bin/python -u scripts/prevalence_certificates.py \
  > results/logs/prevalence_smoke.log 2>&1 < /dev/null &
echo "PID:$!"
sleep 2
pgrep -af prevalence_certificates || echo "FAILED_TO_START"
