#!/usr/bin/env bash
# Calibration of the places curve on the camera data. Not a test (see iwildcam_places_curve.py).
set -euo pipefail
TASK_ROOT="${TASK_ROOT:-/root/autodl-tmp/iwildcam_replication}"
cd "${PROJECT_DIR:-$TASK_ROOT/code/iwildcam_replication}"
mkdir -p "$TASK_ROOT/logs"
n=26
for step in extract train analyze; do
  python iwildcam_places_curve.py "$step" --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/${n}_curve_${step}.log"
  n=$((n + 1))
done
