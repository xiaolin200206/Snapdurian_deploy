#!/usr/bin/env bash
# Controls for the iWildCam replication: other new sites vs the species-matched source site.
# Uses the frozen design and the already-extracted features; trains only linear heads (minutes on one GPU).
set -euo pipefail
TASK_ROOT="${TASK_ROOT:-/root/autodl-tmp/iwildcam_replication}"
PROJECT_DIR="${PROJECT_DIR:-$TASK_ROOT/code/iwildcam_replication}"
cd "$PROJECT_DIR"
python iwildcam_controls.py --task-root "$TASK_ROOT" --seeds 0 1 2 --epochs 30 --bootstrap 2000 \
  2>&1 | tee "$TASK_ROOT/logs/07_controls.log"
echo; echo "Send back: results/controls_report.md, results/controls_edge_summary.csv, results/controls_results.csv"
