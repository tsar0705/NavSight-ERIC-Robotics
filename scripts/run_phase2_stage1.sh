#!/usr/bin/env bash
set -euo pipefail
NAVSIGHT_PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
NAVSIGHT_ENV="${1:-$HOME/.venvs/navsight-phase2-gpu}"
NAVSIGHT_PYTHON="$NAVSIGHT_ENV/bin/python"
cd "$NAVSIGHT_PROJECT"
"$NAVSIGHT_PYTHON" -m pip install --no-cache-dir -r requirements.txt -r requirements-dev.txt
"$NAVSIGHT_PYTHON" -m pip install -e . --no-deps --no-build-isolation
"$NAVSIGHT_PYTHON" -m pip check
"$NAVSIGHT_PYTHON" scripts/audit_wsl_gpu.py
"$NAVSIGHT_PYTHON" -m pip freeze > results/phase2/gpu/requirements-wsl-lock.txt
"$NAVSIGHT_PYTHON" scripts/phase2_train.py --name gpu_smoke --epochs 1 --batch 8 --device 0 --native-cache
"$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --model models/baseline_v1/best.pt --name baseline_val_320 --imgsz 320 --native-cache
"$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --model models/baseline_v1/best.pt --name baseline_val_640 --imgsz 640 --native-cache
"$NAVSIGHT_PYTHON" scripts/phase2_train.py --name b_highres_frozen --epochs 30 --batch 8 --freeze 10 --lr0 0.0003 --native-cache
"$NAVSIGHT_PYTHON" scripts/phase2_train.py --name c_highres_unfrozen --model models/phase2/candidates/b_highres_frozen_best.pt --epochs 30 --batch 8 --freeze 0 --lr0 0.0001 --native-cache
