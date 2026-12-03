#!/usr/bin/env bash
# Linear heads trained to convergence: 100 epochs, best epoch on corpus validation loss.
# Run A reproduces the main settings' batch (1024); run B uses batch 512 as in the first control run.
set -euo pipefail
TASK_ROOT="${TASK_ROOT:-/root/autodl-tmp/iwildcam_replication}"
cd "${PROJECT_DIR:-$TASK_ROOT/code/iwildcam_replication}"
python iwildcam_controls.py --task-root "$TASK_ROOT" --seeds 0 1 2 --epochs 100 --batch-size 1024 --bootstrap 2000 --tag _e100_b1024 2>&1 | tee "$TASK_ROOT/logs/08_converged_b1024.log"
python iwildcam_controls.py --task-root "$TASK_ROOT" --seeds 0 1 2 --epochs 100 --batch-size 512  --bootstrap 2000 --tag _e100_b512  2>&1 | tee "$TASK_ROOT/logs/09_converged_b512.log"
echo; echo "Send back: results/controls_*_e100_b1024.* and results/controls_*_e100_b512.*"
