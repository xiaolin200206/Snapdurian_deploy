#!/usr/bin/env bash
# The registered satellite test (see FMOW_PLAN.md). Trains and scores once per image model.
set -euo pipefail
ROOT="${ROOT:-/root/autodl-tmp}"
cd "$(dirname "$0")"
mkdir -p "$ROOT/logs_fmow"
n=3
for b in resnet50 vit; do
  python fmow_places.py train --root "$ROOT" --backbone $b 2>&1 | tee "$ROOT/logs_fmow/0${n}_train_$b.log"
  python fmow_places.py analyze --root "$ROOT" --backbone $b 2>&1 | tee "$ROOT/logs_fmow/0$((n + 1))_analyze_$b.log"
  n=$((n + 2))
done
cd "$ROOT"
python -m zipfile -c "$ROOT/fmow_results.zip" results_fmow logs_fmow
echo "=== ALL DONE: download fmow_results.zip ==="
