from pathlib import Path

text = """#!/usr/bin/env bash
set -euo pipefail
cd ~/nutri-range-opt-survey
OUT=results/raw/family_labels_same_family.csv
LOG=results/logs/family_same_family.log
while pgrep -f scripts/run_same_family_labels.py >/dev/null; do
  n=$(wc -l < results/raw/family_labels_same_family.csv.partial.csv 2>/dev/null || echo 0)
  echo "$(date '+%H:%M:%S') waiting same_family partial_lines=$n"
  sleep 120
done
if [[ ! -f "$OUT" ]]; then
  echo "ERROR: missing $OUT after job exit" >&2
  tail -n 40 "$LOG" >&2 || true
  exit 1
fi
echo "same_family finished rows=$(wc -l < "$OUT")"
PYTHONPATH=. /home/zhaolei/anaconda3/envs/re/bin/python -u scripts/eval_same_family.py | tee results/logs/eval_same_family.log
"""
Path("scripts/wait_eval_same_family.sh").write_text(text, encoding="utf-8", newline="\n")
print("wrote wait_eval_same_family.sh")
