#!/usr/bin/env bash
# The registered village-wealth test (see POVERTY_PLAN.md). Waits for the download and for a running satellite test first.
set -euo pipefail
ROOT="${ROOT:-/root/autodl-tmp}"
cd "$(dirname "$0")"
CODE="$PWD"
mkdir -p "$ROOT/logs_poverty"
echo "Waiting for the download and the satellite test ..."
while pgrep -x wget >/dev/null || pgrep -f "^bash run_size.sh" >/dev/null; do sleep 30; done
cat > /tmp/check_files.py <<'PY'
import json, os, sys
bad = [x["path"] for x in json.load(open("api.json")) if x["path"].endswith(".parquet")
       and (not os.path.exists(os.path.basename(x["path"])) or os.path.getsize(os.path.basename(x["path"])) != x["size"])]
print("Incomplete files:", len(bad), bad[:3])
sys.exit(1 if bad else 0)
PY
cd "$ROOT/poverty"
for i in 1 2 3 4 5; do
  if python /tmp/check_files.py; then break; fi
  if [ "$i" = 5 ]; then echo "=== DOWNLOAD NOT COMPLETE ==="; exit 1; fi
  wget -c -nv --tries=20 --waitretry=5 -i list.txt > wget_again.log 2>&1 || true
done
cd "$CODE"
python -c "import pyarrow, scipy, pandas" 2>/dev/null || pip install -q pyarrow scipy pandas -i https://mirrors.aliyun.com/pypi/simple/
python poverty_places.py extract --root "$ROOT" 2>&1 | tee "$ROOT/logs_poverty/01_extract.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
n=2
for b in resnet50 vit; do
  python poverty_places.py train --root "$ROOT" --backbone $b 2>&1 | tee "$ROOT/logs_poverty/0${n}_train_$b.log"
  python poverty_places.py analyze --root "$ROOT" --backbone $b 2>&1 | tee "$ROOT/logs_poverty/0$((n + 1))_analyze_$b.log"
  n=$((n + 2))
done
cd "$ROOT"
python -m zipfile -c "$ROOT/poverty_results.zip" results_poverty logs_poverty
echo "=== POVERTY DONE: download poverty_results.zip ==="
