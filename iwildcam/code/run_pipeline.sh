#!/usr/bin/env bash
set -euo pipefail

TASK_ROOT="${TASK_ROOT:-/root/autodl-tmp/iwildcam_replication}"
PROJECT_DIR="${PROJECT_DIR:-$TASK_ROOT/code/iwildcam_replication}"
PYTHON="${PYTHON:-python}"

mkdir -p "$TASK_ROOT/logs" "$TASK_ROOT/results"

"$PYTHON" "$PROJECT_DIR/iwildcam_replication.py" prepare \
  --task-root "$TASK_ROOT" \
  --budget 200 \
  --corpus-size 12000 \
  --val-size 2000 \
  2>&1 | tee "$TASK_ROOT/logs/01_prepare.log"

"$PYTHON" "$PROJECT_DIR/iwildcam_replication.py" extract \
  --task-root "$TASK_ROOT" \
  --batch-size 64 \
  --workers 12 \
  2>&1 | tee "$TASK_ROOT/logs/02_extract.log"

"$PYTHON" "$PROJECT_DIR/iwildcam_replication.py" linear \
  --task-root "$TASK_ROOT" \
  --seeds 0 1 2 \
  --epochs 30 \
  2>&1 | tee "$TASK_ROOT/logs/03_linear.log"

"$PYTHON" "$PROJECT_DIR/iwildcam_replication.py" summarize \
  --task-root "$TASK_ROOT" \
  --stage linear \
  --bootstrap 2000 \
  2>&1 | tee "$TASK_ROOT/logs/04_linear_summary.log"

echo
echo "Linear replication complete. Inspect:"
echo "  $TASK_ROOT/results/linear_report.md"
echo "  $TASK_ROOT/results/linear_edge_summary.csv"
echo "  $TASK_ROOT/results/linear_differences.png"
echo
echo "End-to-end confirmation is intentionally separate. Run:"
echo "  bash $PROJECT_DIR/run_finetune.sh"

