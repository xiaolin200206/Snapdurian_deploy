#!/usr/bin/env bash
# Species-matched control (see SPECIES_CONTROL_PLAN.md).
#   bash run_species_control.sh prepare   # metadata only; then commit design_species/ and the plan
#   bash run_species_control.sh run       # extract, train, analyze
set -euo pipefail
TASK_ROOT="${TASK_ROOT:-/root/autodl-tmp/iwildcam_replication}"
cd "${PROJECT_DIR:-$TASK_ROOT/code/iwildcam_replication}"
mkdir -p "$TASK_ROOT/logs"
case "${1:-}" in
  prepare)
    python iwildcam_species_control.py prepare --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/14_species_prepare.log"
    ;;
  run)
    python iwildcam_species_control.py extract --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/15_species_extract.log"
    python iwildcam_species_control.py train   --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/16_species_train.log"
    python iwildcam_species_control.py analyze --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/17_species_analyze.log"
    ;;
  *) echo "Usage: bash run_species_control.sh prepare|run"; exit 1 ;;
esac
