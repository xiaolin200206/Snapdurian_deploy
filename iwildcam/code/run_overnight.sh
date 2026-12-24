#!/usr/bin/env bash
# Robustness checks, to be left running (see OVERNIGHT_PLAN.md). Downloads the second model, waits for the places curve,
# then extracts, trains and writes one report.
set -euo pipefail
TASK_ROOT="${TASK_ROOT:-/root/autodl-tmp/iwildcam_replication}"
cd "${PROJECT_DIR:-$TASK_ROOT/code/iwildcam_replication}"
mkdir -p "$TASK_ROOT/logs"
python iwildcam_overnight.py weights --task-root "$TASK_ROOT"
while pgrep -f '^bash run_places_curve.sh' > /dev/null; do echo "$(date +%H:%M) waiting for the places curve"; sleep 120; done
[[ -f "$TASK_ROOT/results_curve/curve_report.md" ]] || echo "Note: no curve report found; the checks below do not need it."
n=29
for step in extract train analyze; do
  python iwildcam_overnight.py "$step" --task-root "$TASK_ROOT" 2>&1 | tee "$TASK_ROOT/logs/${n}_overnight_${step}.log"
  n=$((n + 1))
done
cd "$TASK_ROOT"
python -m zipfile -c "$TASK_ROOT/../night_results.zip" results_curve results_overnight logs/2[6-9]_*.log logs/3[01]_*.log
echo "=== ALL DONE: download night_results.zip ==="
