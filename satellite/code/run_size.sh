#!/usr/bin/env bash
# The registered archive-size test (see SIZE_PLAN.md). Extracts features, then trains and scores once per image model.
set -euo pipefail
ROOT="${ROOT:-/root/autodl-tmp}"
cd "$(dirname "$0")"
mkdir -p "$ROOT/logs_size"
n=1
for b in resnet50 vit; do
  python fmow_size.py extract --root "$ROOT" --backbone $b 2>&1 | tee "$ROOT/logs_size/0${n}_extract_$b.log"
  python fmow_size.py train --root "$ROOT" --backbone $b 2>&1 | tee "$ROOT/logs_size/0$((n + 1))_train_$b.log"
  python fmow_size.py analyze --root "$ROOT" --backbone $b 2>&1 | tee "$ROOT/logs_size/0$((n + 2))_analyze_$b.log"
  n=$((n + 3))
done
cd "$ROOT"
python -m zipfile -c "$ROOT/size_results.zip" results_size logs_size
echo "=== ALL DONE: download size_results.zip ==="
