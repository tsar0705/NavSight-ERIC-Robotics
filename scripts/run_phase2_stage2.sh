#!/usr/bin/env bash
set -euo pipefail
NAVSIGHT_PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
NAVSIGHT_PYTHON="${1:-$HOME/.venvs/navsight-phase2-gpu}/bin/python"
cd "$NAVSIGHT_PROJECT"
NAVSIGHT_INITIAL_MODEL="$("$NAVSIGHT_PYTHON" scripts/phase2_select.py --initialization-only)"
"$NAVSIGHT_PYTHON" scripts/phase2_train.py --name d_expanded --model "$NAVSIGHT_INITIAL_MODEL" --data configs/phase2/dataset_v2.yaml --manifest results/phase2/dataset/manifest_v2.json --epochs 40 --batch 8 --freeze 0 --lr0 0.0001 --patience 12 --native-cache
for NAVSIGHT_CANDIDATE in baseline b_highres_frozen c_highres_unfrozen d_expanded; do
  NAVSIGHT_MODEL="models/phase2/candidates/${NAVSIGHT_CANDIDATE}_best.pt"
  if [ "$NAVSIGHT_CANDIDATE" = baseline ]; then NAVSIGHT_MODEL="models/baseline_v1/best.pt"; fi
  "$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --name "${NAVSIGHT_CANDIDATE}_v2val" --model "$NAVSIGHT_MODEL" --data configs/phase2/dataset_v2.yaml --manifest results/phase2/dataset/manifest_v2.json --native-cache
done
"$NAVSIGHT_PYTHON" scripts/phase2_select.py
"$NAVSIGHT_PYTHON" scripts/phase2_operating_points.py --name selected_val --model models/phase2/best.pt
for NAVSIGHT_CANDIDATE in baseline selected; do
  NAVSIGHT_MODEL="models/phase2/best.pt"
  if [ "$NAVSIGHT_CANDIDATE" = baseline ]; then NAVSIGHT_MODEL="models/baseline_v1/best.pt"; fi
  "$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --name "${NAVSIGHT_CANDIDATE}_newtest" --model "$NAVSIGHT_MODEL" --split test --data configs/phase2/dataset_v2.yaml --manifest results/phase2/dataset/manifest_v2.json --native-cache
  "$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --name "${NAVSIGHT_CANDIDATE}_historical" --model "$NAVSIGHT_MODEL" --split test --data configs/phase2/dataset_v2_historical.yaml --manifest results/phase2/dataset/manifest_v2.json --native-cache
done
"$NAVSIGHT_PYTHON" scripts/phase2_operating_points.py --name selected_newtest --model models/phase2/best.pt --split test --thresholds results/phase2/operating_points/selected_val/thresholds.yaml
"$NAVSIGHT_PYTHON" scripts/phase2_operating_points.py --name selected_historical --model models/phase2/best.pt --split historical_test --thresholds results/phase2/operating_points/selected_val/thresholds.yaml
"$NAVSIGHT_PYTHON" scripts/phase2_operating_points.py --name baseline_historical_320 --model models/baseline_v1/best.pt --split historical_test --imgsz 320 --thresholds results/phase2/operating_points/selected_val/thresholds.yaml
