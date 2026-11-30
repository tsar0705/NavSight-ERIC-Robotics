#!/usr/bin/env bash
set -euo pipefail
NAVSIGHT_PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
NAVSIGHT_PYTHON="${1:-$HOME/.venvs/navsight-phase2-gpu}/bin/python"
cd "$NAVSIGHT_PROJECT"
"$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --model models/baseline_v1/best.pt --name baseline_320_newtest --imgsz 320 --split test --data configs/phase2/dataset_v2.yaml --manifest results/phase2/dataset/manifest_v2.json --native-cache
"$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --model models/baseline_v1/best.pt --name baseline_320_historical --imgsz 320 --split test --data configs/phase2/dataset_v2_historical.yaml --manifest results/phase2/dataset/manifest_v2.json --native-cache
"$NAVSIGHT_PYTHON" scripts/phase2_operating_points.py --name baseline_newtest_320 --model models/baseline_v1/best.pt --split test --imgsz 320 --thresholds results/phase2/operating_points/selected_val/thresholds.yaml
bash scripts/evaluate_strict_holdout.sh "${1:-$HOME/.venvs/navsight-phase2-gpu}"
bash scripts/run_phase2_artifacts.sh "${1:-$HOME/.venvs/navsight-phase2-gpu}"
