#!/usr/bin/env bash
# Few places against many places (see PLACES_TEST_PLAN.md).
#   bash run_places_test.sh prepare   # metadata only; then commit design_places/ and the plan
#   bash run_places_test.sh run       # extract, train, analyze
set -euo pipefail
TASK_ROOT="${TASK_ROOT:-/root/autodl-tmp/iwildcam_replication}"
cd "${PROJECT_DIR:-$TASK_ROOT/code/iwildcam_replication}"
mkdir -p "$TASK_ROOT/logs"
case "${1:-}" in
  prepare)
    python iwildcam_places_test.py prepare --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/22_places_prepare.log"
    ;;
  run)
    python iwildcam_places_test.py extract --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/23_places_extract.log"
    python iwildcam_places_test.py train   --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/24_places_train.log"
    python iwildcam_places_test.py analyze --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/25_places_analyze.log"
    ;;
  *) echo "Usage: bash run_places_test.sh prepare|run"; exit 1 ;;
esac
