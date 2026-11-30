#!/usr/bin/env bash
set -euo pipefail
NAVSIGHT_PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
NAVSIGHT_PYTHON="${1:-$HOME/.venvs/navsight-phase2-gpu}/bin/python"
cd "$NAVSIGHT_PROJECT"
for NAVSIGHT_SPEC in baseline320 baseline640 selected; do
  NAVSIGHT_MODEL="models/baseline_v1/best.pt"
  NAVSIGHT_SIZE=640
  if [ "$NAVSIGHT_SPEC" = selected ]; then NAVSIGHT_MODEL="models/phase2/best.pt"; fi
  if [ "$NAVSIGHT_SPEC" = baseline320 ]; then NAVSIGHT_SIZE=320; fi
  "$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --name "${NAVSIGHT_SPEC}_strict102" --model "$NAVSIGHT_MODEL" --imgsz "$NAVSIGHT_SIZE" --split test --data configs/phase2/dataset_v2.yaml --manifest results/phase2/dataset/manifest_v2.json --native-cache --test-list results/phase2/dataset/strict_recording_holdout.json
done
"$NAVSIGHT_PYTHON" scripts/score_strict_holdout.py
