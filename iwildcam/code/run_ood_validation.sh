#!/usr/bin/env bash
# One-time validation on the out-of-distribution locations (see OOD_VALIDATION_PLAN.md).
#   bash run_ood_validation.sh prepare   # metadata only; then commit design_ood/ and the plan
#   bash run_ood_validation.sh run       # extract, train, analyze
set -euo pipefail
TASK_ROOT="${TASK_ROOT:-/root/autodl-tmp/iwildcam_replication}"
cd "${PROJECT_DIR:-$TASK_ROOT/code/iwildcam_replication}"
mkdir -p "$TASK_ROOT/logs"
case "${1:-}" in
  prepare)
    python -c "import scipy"
    python iwildcam_ood_validation.py prepare --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/18_ood_prepare.log"
    ;;
  run)
    python iwildcam_ood_validation.py extract --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/19_ood_extract.log"
    python iwildcam_ood_validation.py train   --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/20_ood_train.log"
    python iwildcam_ood_validation.py analyze --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/21_ood_analyze.log"
    ;;
  *) echo "Usage: bash run_ood_validation.sh prepare|run"; exit 1 ;;
esac
