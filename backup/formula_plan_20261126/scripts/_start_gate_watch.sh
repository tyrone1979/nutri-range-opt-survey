#!/usr/bin/env bash
set -euo pipefail
cd /home/zhaolei/nutri-range-opt-survey
pkill -f '_chain_v2_after_smoke' || true
pkill -f 'watch_train_fit_v2_gates' || true
sleep 1
chmod +x scripts/watch_train_fit_v2_gates.sh
# strip CRLF if any
sed -i 's/\r$//' scripts/watch_train_fit_v2_gates.sh
nohup bash scripts/watch_train_fit_v2_gates.sh > results/logs/gate_train_fit_v2_watch.nohup 2>&1 &
echo WATCH_PID=$!
sleep 4
pgrep -af 'watch_train_fit_v2|run_family_labels' | head -8 || true
tail -n 20 results/logs/gate_train_fit_v2_watch.log 2>/dev/null || true
tail -n 10 results/logs/gate_train_fit_v2_watch.nohup 2>/dev/null || true
# quick status of complete targets
PYTHONPATH=. /home/zhaolei/anaconda3/envs/re/bin/python -u scripts/gate_train_fit_batch.py || true
