#!/usr/bin/env bash
set -euo pipefail

TASK_ROOT="${TASK_ROOT:-/root/autodl-tmp/iwildcam_replication}"
PROJECT_DIR="${PROJECT_DIR:-$TASK_ROOT/code/iwildcam_replication}"
PYTHON="${PYTHON:-python}"

mkdir -p "$TASK_ROOT/logs" "$TASK_ROOT/results"

"$PYTHON" "$PROJECT_DIR/iwildcam_replication.py" finetune \
  --task-root "$TASK_ROOT" \
  --steps first \
  --seeds 0 1 2 \
  --epochs 6 \
  --batch-size 32 \
  --workers 12 \
  2>&1 | tee "$TASK_ROOT/logs/05_finetune.log"

"$PYTHON" "$PROJECT_DIR/iwildcam_replication.py" summarize \
  --task-root "$TASK_ROOT" \
  --stage finetune \
  --bootstrap 2000 \
  2>&1 | tee "$TASK_ROOT/logs/06_finetune_summary.log"

echo
echo "End-to-end confirmation complete. Inspect:"
echo "  $TASK_ROOT/results/finetune_report.md"
echo "  $TASK_ROOT/results/finetune_edge_summary.csv"
echo "  $TASK_ROOT/results/finetune_differences.png"

