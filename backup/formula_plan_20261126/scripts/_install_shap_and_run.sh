#!/usr/bin/env bash
set -euo pipefail
cd ~/nutri-range-opt-survey
/home/zhaolei/anaconda3/envs/re/bin/pip install -q shap
PYTHONPATH=. /home/zhaolei/anaconda3/envs/re/bin/python -u scripts/run_family_shap.py
