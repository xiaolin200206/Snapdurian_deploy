#!/usr/bin/env bash
# The predictions fixed in PLAN.md are put to the test. Run it once on every machine that still holds data:
#   bash run_locked.sh
# It does each part for which this machine has the data. A part that stops does not stop the others, and the script can be started again:
# finished tests and finished networks are not run a second time.
set -uo pipefail
ROOT="${ROOT:-/root/autodl-tmp}"
TASK_ROOT="${TASK_ROOT:-$ROOT/iwildcam_replication}"
cd "$(dirname "$0")" || exit 1
LOG="$ROOT/logs_locked"
mkdir -p "$LOG"
if [ -x "$TASK_ROOT/env/bin/python" ]; then PY="$TASK_ROOT/env/bin/python"; else PY=python; fi
"$PY" -c "import scipy, pandas" 2>/dev/null || "$PY" -m pip install -q scipy pandas -i https://mirrors.aliyun.com/pypi/simple/
sha256sum predictions.csv villages/design.json cameras/design.json ../iwildcam/design_places/design_places.json | tee "$LOG/00_hashes.log"
found=0
step() { local log="$1"; shift; "$@" 2>&1 | tee -a "$LOG/$log"; }

cpus() {  # processors this machine may use: a rented container shows all those of its host, so its quota is read as well
  "$PY" - <<'PY'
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
print(max(1, min(n, 32)))
PY
}

weights() {  # the download can be slow: try again until it is there
  for _ in $(seq 40); do
    "$PY" -c "from torchvision import models as m; m.resnet50(weights=m.ResNet50_Weights.IMAGENET1K_V2); m.vit_b_16(weights=m.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1); print('=== WEIGHTS OK ===')" && return 0
    sleep 15
  done
  return 1
}

villages() {
  if [ ! -f "$ROOT/features_poverty/poverty.npz" ]; then
    weights || return 1
    step 1_villages_extract.log "$PY" ../poverty/code/poverty_places.py extract --root "$ROOT" || return 1
  fi
  for b in resnet50 vit; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 step "1_villages_train_$b.log" "$PY" villages_shares.py train --root "$ROOT" --backbone $b --workers "$(cpus)" || return 1
    step "1_villages_analyze_$b.log" "$PY" villages_shares.py analyze --root "$ROOT" --backbone $b || return 1
  done
}

cameras() {
  for s in extract train analyze; do step "2_cameras_$s.log" "$PY" cameras_shares.py $s --task-root "$TASK_ROOT" || return 1; done
}

network() {
  for s in pixels train analyze; do step "3_network_$s.log" "$PY" cameras_network.py $s --task-root "$TASK_ROOT" || return 1; done
}

pack() {  # pack NAME RESULT_FOLDER
  (cd "$ROOT" && if [ -d "$TASK_ROOT/$2" ]; then rm -rf "$2" && cp -r "$TASK_ROOT/$2" .; fi && "$PY" -m zipfile -c "$1" "$2" logs_locked)
}

report() {  # report PART STATUS ZIP
  if [ "$2" = 0 ]; then echo "=== $1 DONE: download $3 ==="; else echo "=== $1 STOPPED: send the last lines above to Claude ==="; fi
}

if [ -f "$ROOT/features_poverty/poverty.npz" ] || ls "$ROOT"/poverty/*.parquet >/dev/null 2>&1; then
  found=1
  echo "=== PART 1: VILLAGES ==="
  [ -d "$ROOT/design_poverty" ] || cp -r ../poverty/design_poverty "$ROOT/design_poverty"
  villages; status=$?
  [ $status = 0 ] && pack locked_villages.zip results_locked_villages
  report "PART 1" $status locked_villages.zip
fi

if [ -f "$TASK_ROOT/data/iwildcam_v2.0/metadata.csv" ]; then
  found=1
  for d in design_pairs design_species design_ood design_places design_curve design_overnight; do
    [ -d "$TASK_ROOT/$d" ] || cp -r "../iwildcam/$d" "$TASK_ROOT/$d"
  done
  weights
  echo "=== PART 2: CAMERAS, UNEQUAL SHARES ==="
  cameras; status=$?
  [ $status = 0 ] && pack locked_cameras.zip results_locked_cameras
  report "PART 2" $status locked_cameras.zip
  echo "=== PART 3: CAMERAS, WHOLE NETWORK ==="
  network; status=$?
  [ $status = 0 ] && pack locked_network.zip results_locked_network
  report "PART 3" $status locked_network.zip
fi

[ "$found" = 1 ] || { echo "=== NO DATA HERE: this machine has neither features_poverty nor iwildcam_v2.0. Tell Claude. ==="; exit 1; }
echo "=== ALL DONE ON THIS MACHINE ==="
