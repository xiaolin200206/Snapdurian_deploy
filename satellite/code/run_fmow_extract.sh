#!/usr/bin/env bash
# Frozen image features for the satellite experiment. No model is trained and nothing is scored here.
set -euo pipefail
ROOT="${ROOT:-/root/autodl-tmp}"
cd "$(dirname "$0")"
python -c "import pandas, scipy, PIL" 2>/dev/null || pip install -q pandas scipy pillow -i https://mirrors.aliyun.com/pypi/simple/
python - <<'PY'
import torch, torchvision
assert torch.cuda.is_available(), "No GPU visible: start the instance with a GPU"
print("Ready:", torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))
PY
mkdir -p "$ROOT/logs_fmow"
python fmow_places.py extract --root "$ROOT" --backbone resnet50 2>&1 | tee "$ROOT/logs_fmow/01_extract_resnet50.log"
python fmow_places.py extract --root "$ROOT" --backbone vit 2>&1 | tee "$ROOT/logs_fmow/02_extract_vit.log"
echo "=== FEATURES DONE ==="
