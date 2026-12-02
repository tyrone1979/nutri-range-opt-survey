from pathlib import Path

text = """#!/usr/bin/env bash
set -euo pipefail
cd ~/nutri-range-opt-survey
OUT=results/raw/family_labels_same_family_v2.csv
LOG=results/logs/family_same_family_v2.log
while pgrep -f scripts/run_same_family_labels.py >/dev/null; do
  if [[ -f ${OUT}.partial.csv ]]; then
    n=$(wc -l < ${OUT}.partial.csv)
  else
    n=0
  fi
  echo "$(date '+%H:%M:%S') waiting same_family_v2 partial_lines=$n"
  sleep 120
done
if [[ ! -f "$OUT" ]]; then
  echo "ERROR: missing $OUT" >&2
  tail -n 40 "$LOG" >&2 || true
  exit 1
fi
echo "finished rows=$(wc -l < "$OUT")"
PYTHONPATH=. /home/zhaolei/anaconda3/envs/re/bin/python -u scripts/eval_same_family.py | tee results/logs/eval_same_family_v2.log
"""
Path("scripts/wait_eval_same_family_v2.sh").write_text(text, encoding="utf-8", newline="\n")
print("wrote wait_eval_same_family_v2.sh")
