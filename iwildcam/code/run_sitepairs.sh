#!/usr/bin/env bash
# Site-pair extension (see SITEPAIRS_ANALYSIS_PLAN.md).
# Step 1 writes a frozen design from metadata only. COMMIT design_pairs/ + the plan + this script to GitHub
# before step 3, so the analysis is registered before any model is trained.
set -euo pipefail
TASK_ROOT="${TASK_ROOT:-/root/autodl-tmp/iwildcam_replication}"
cd "${PROJECT_DIR:-$TASK_ROOT/code/iwildcam_replication}"
mkdir -p "$TASK_ROOT/logs"
STEP="${1:-all}"
if [[ "$STEP" == "prepare" || "$STEP" == "all" ]]; then
  python iwildcam_sitepairs.py prepare --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/10_pairs_prepare.log"
  [[ "$STEP" == "all" ]] && { echo; echo "Now commit design_pairs/ and the plan, then run: bash run_sitepairs.sh run"; exit 0; }
fi
if [[ "$STEP" == "run" ]]; then
  python iwildcam_sitepairs.py extract --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/11_pairs_extract.log"
  python iwildcam_sitepairs.py train   --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/12_pairs_train.log"
  python iwildcam_sitepairs.py analyze --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/13_pairs_analyze.log"
  echo; echo "Send back: results_pairs/pairs_report.md, pair_effects.csv, pairs_summary.csv, pairs_figure.png, heads_pairs.csv"
fi
