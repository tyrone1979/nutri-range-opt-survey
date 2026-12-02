#!/usr/bin/env bash
# Watch train_fit_v2 partial; at checkpoints 80/150/300/500/800 complete targets run G1a.
# On fail: kill labeling and stop chain. On final pass: allow holdout later.
set -euo pipefail
cd /home/zhaolei/nutri-range-opt-survey
PY=/home/zhaolei/anaconda3/envs/re/bin/python
LOG=results/logs/gate_train_fit_v2_watch.log
PARTIAL=results/raw/family_labels_train_fit_v2.csv.partial.csv
CHECKPOINTS=(80 150 300 500 800)
declare -A DONE_CP=()

echo "$(date '+%F %T') watch start" | tee -a "$LOG"
while pgrep -f 'scripts/run_family_labels.py' >/dev/null; do
  for cp in "${CHECKPOINTS[@]}"; do
    if [[ -n "${DONE_CP[$cp]:-}" ]]; then
      continue
    fi
    export GATE_MIN_COMPLETE=$cp
    export GATE_MIN_PP=0.05
    set +e
    $PY -u scripts/gate_train_fit_batch.py >>"$LOG" 2>&1
    rc=$?
    set -e
    if [[ $rc -eq 2 ]]; then
      # not enough complete targets
      :
    elif [[ $rc -eq 0 ]]; then
      DONE_CP[$cp]=pass
      echo "$(date '+%F %T') CHECKPOINT $cp PASS" | tee -a "$LOG"
      if [[ $cp -eq 800 ]]; then
        echo "$(date '+%F %T') all train gates passed" | tee -a "$LOG"
        exit 0
      fi
    else
      echo "$(date '+%F %T') CHECKPOINT $cp FAIL -> kill train_fit" | tee -a "$LOG"
      pkill -f 'scripts/run_family_labels.py' || true
      pkill -f '_chain_v2_after_smoke' || true
      echo STOPPED > results/formula/gate_train_fit_v2_STOPPED
      exit 1
    fi
  done
  sleep 90
done

# process ended: final gate on whatever completed (or full csv)
if [[ -f results/raw/family_labels_train_fit_v2.csv ]]; then
  # promote final csv as partial for gate script path — copy if needed
  cp -f results/raw/family_labels_train_fit_v2.csv "$PARTIAL" || true
fi
export GATE_MIN_COMPLETE=80
set +e
$PY -u scripts/gate_train_fit_batch.py >>"$LOG" 2>&1
rc=$?
set -e
echo "$(date '+%F %T') final_gate rc=$rc" | tee -a "$LOG"
exit $rc
