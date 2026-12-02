#!/bin/bash
# Move pre-formula-plan artifacts into backup/. Safe for running train_fit
# (does not touch family_labels_*, run_family_labels deps, data/, or current prereg).
set -euo pipefail
ROOT="${1:-$HOME/nutri-range-opt-survey}"
cd "$ROOT"
STAMP=pre_formula_plan_20261124
B="backup/$STAMP"
mkdir -p "$B"/{root_scripts,scripts,results,configs,docs,manuscript,misc,prereg_old}

move() {
  local src="$1" dst="$2"
  if [ -e "$src" ] || [ -L "$src" ]; then
    mkdir -p "$(dirname "$dst")"
    mv "$src" "$dst"
    echo "moved $src -> $dst"
  fi
}

# --- root one-off / old campaign modules ---
for f in \
  analyze_e2.py analyze_target_coverage.py bench_nhanes.py bench_others.py \
  cluster_analysis.png config_debug.yaml \
  e2_sparsity.py e3_dimension.py e4_alignment.py \
  estimate_feasibility.py exact_milp.py feasibility_geometry.py \
  run_budget_sensitivity.py run_dynamics_probe.py run_e2.py run_e3.py \
  run_e5_synthetic.py run_exact.py run_exact_multi_pool.py \
  sparsity_ops.py target_analysis.py target_analysis_stratified.py \
  watch_e2_and_analyze.py watch_then_e2_full.py _nutriswap_ga.py
do
  move "$f" "$B/root_scripts/$f"
done

# --- scripts: keep only formula-label pipeline ---
KEEP_SCRIPTS="make_split_4019.py make_label_pool.py run_family_labels.py _archive_non_formula.sh"
for f in scripts/*; do
  base=$(basename "$f")
  [ "$base" = "__pycache__" ] && continue
  keep=0
  for k in $KEEP_SCRIPTS; do
    [ "$base" = "$k" ] && keep=1 && break
  done
  if [ "$keep" -eq 0 ] && [ -e "$f" ]; then
    move "$f" "$B/scripts/$base"
  fi
done

# --- results ---
for d in archive_pre_swevo_correction cases cases_multi cases_transfer \
  e0_analysis e4_analysis figures statistics stats tables target_analysis reproducibility
do
  move "results/$d" "$B/results/$d"
done
move "results/target_coverage.csv" "$B/results/target_coverage.csv"

# raw: move all except family_labels*
if [ -d results/raw ]; then
  mkdir -p "$B/results/raw"
  for f in results/raw/*; do
    base=$(basename "$f")
    case "$base" in
      family_labels*) ;;
      *) move "$f" "$B/results/raw/$base" ;;
    esac
  done
fi

# logs: move all except family_*
if [ -d results/logs ]; then
  mkdir -p "$B/results/logs"
  for f in results/logs/*; do
    base=$(basename "$f")
    case "$base" in
      family_*) ;;
      *) move "$f" "$B/results/logs/$base" ;;
    esac
  done
fi

# prereg: keep formula plan files only
for f in results/prereg/*; do
  base=$(basename "$f")
  case "$base" in
    algo_four_families.json|features.json|label_protocol.json|baselines.json|split_4019.json|label_pool.json) ;;
    *) move "$f" "$B/prereg_old/$base" ;;
  esac
done

# configs / docs / manuscript extras / misc dirs
move configs "$B/configs"
move docs "$B/docs"
move figs "$B/misc/figs"
move output "$B/misc/output"
move literature "$B/misc/literature"
[ -d manuscript/tevc ] && move manuscript/tevc "$B/manuscript/tevc"
[ -d manuscript/templates ] && move manuscript/templates "$B/manuscript/templates"
[ -d manuscript/journal_research ] && move manuscript/journal_research "$B/manuscript/journal_research"

cat > "$B/README.md" << EOF
# Backup: pre formula-plan ($STAMP)

Moved here when switching SWEVO mainline to:
feature formula + SHAP + family labels (NSGA2/RVEA/MA/RandomRepair).

Kept in repo root: common/baselines/e1_scaling/run_benchmark pipeline,
scripts/{make_split_4019,make_label_pool,run_family_labels},
results/prereg/{algo_four_families,features,label_protocol,baselines,split_4019,label_pool},
results/raw/family_labels_*, results/logs/family_*, data/, manuscript/swevo/.
EOF

echo "DONE backup at $B"
