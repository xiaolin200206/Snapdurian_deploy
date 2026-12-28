#!/usr/bin/env bash
# The hospital test (PLAN.md).
#   bash run_hospitals.sh first     download, features, the archives before any visit, and the forecast made from them
#   then the forecast goes to the public repository, and after  git pull  on this machine:
#   bash run_hospitals.sh second    the visits, which decide the test
# If the machine stops, start the same line again: finished parts are not run a second time.
set -uo pipefail
ROOT="${ROOT:-/root/autodl-tmp}"
cd "$(dirname "$0")" || exit 1
LOG="$ROOT/logs_hospitals"
mkdir -p "$LOG"
PY="${PY:-python}"
stop() { echo "=== STOPPED at $1: send the last lines above to Claude ==="; exit 1; }
step() { local log="$1"; shift; "$@" 2>&1 | tee -a "$LOG/$log"; }

"$PY" -c "import scipy, pandas, PIL" 2>/dev/null || "$PY" -m pip install -q scipy pandas pillow -i https://mirrors.aliyun.com/pypi/simple/
"$PY" - <<'PY' || stop "the check of the machine"
import shutil, torch, torchvision, os
assert torch.cuda.is_available(), "No graphics card visible: start the machine with a GPU"
print("Ready:", torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0), "| free disk", round(shutil.disk_usage(os.environ.get("ROOT", "/root/autodl-tmp")).free / 1e9), "GB")
PY
sha256sum design/design.json | tee "$LOG/00_hash.log"
CPUS=$("$PY" - <<'PY'
import os
n = len(os.sched_getaffinity(0))
for f in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
    try:
        x = open(f).read().split()
        quota, period = x[0], x[1] if len(x) > 1 else open(f.replace("quota", "period")).read()
        if quota not in ("max", "-1"):
            n = min(n, round(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
print(max(1, min(n, 16)))
PY
)

both() {  # both image models at the same time
  local command="$1" status=0
  for b in resnet50 vit; do "$PY" hospitals.py "$command" --root "$ROOT" --backbone $b > "$LOG/${command}_$b.log" 2>&1 & done
  while [ -n "$(jobs -rp)" ]; do sleep 20; for b in resnet50 vit; do tail -n 1 "$LOG/${command}_$b.log"; done; done
  for b in resnet50 vit; do [ -f "$ROOT/results_hospitals/${command}_$b.npz" ] || { tail -n 15 "$LOG/${command}_$b.log"; status=1; }; done
  return $status
}

case "${1:-}" in
first)
  step 01_download.log "$PY" hospitals.py download --root "$ROOT" || stop "the download"
  for i in $(seq 40); do
    "$PY" -c "from torchvision import models as m; m.resnet50(weights=m.ResNet50_Weights.IMAGENET1K_V2); m.vit_b_16(weights=m.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1); print('=== WEIGHTS OK ===')" && break
    [ "$i" = 40 ] && stop "the download of the image models"
    sleep 15
  done
  step 02_extract.log "$PY" hospitals.py extract --root "$ROOT" --workers "$CPUS" || stop "the features"
  both archives || stop "the archives"
  step 03_forecast.log "$PY" hospitals.py forecast --root "$ROOT" || stop "the forecast"
  (cd "$ROOT" && rm -f hospital_first.zip && "$PY" -m zipfile -c hospital_first.zip results_hospitals/forecast.json results_hospitals/archives_resnet50.npz results_hospitals/archives_vit.npz logs_hospitals)
  echo "=== FIRST PART DONE: download $ROOT/hospital_first.zip and send it to Claude. Leave the machine on. ==="
  ;;
second)
  both visits || stop "the visits"
  step 04_analyze.log "$PY" hospitals.py analyze --root "$ROOT" || stop "the analysis"
  (cd "$ROOT" && rm -f hospital_results.zip && "$PY" -m zipfile -c hospital_results.zip results_hospitals logs_hospitals)
  echo "=== ALL DONE: download $ROOT/hospital_results.zip and send it to Claude ==="
  ;;
*) echo "Use:  bash run_hospitals.sh first   or   bash run_hospitals.sh second"; exit 1 ;;
esac
