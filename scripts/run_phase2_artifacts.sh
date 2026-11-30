#!/usr/bin/env bash
set -euo pipefail
NAVSIGHT_PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
NAVSIGHT_PYTHON="${1:-$HOME/.venvs/navsight-phase2-gpu}/bin/python"
cd "$NAVSIGHT_PROJECT"
"$NAVSIGHT_PYTHON" scripts/phase2_export.py
"$NAVSIGHT_PYTHON" scripts/quantize_model.py --model models/phase2/best.onnx --output models/phase2/navsight_int8.onnx --imgsz 640 --samples 128 --train-images data/v2/images/train --report results/phase2/export/quantization.json
"$NAVSIGHT_PYTHON" scripts/profile_int8.py --model models/phase2/navsight_int8.onnx --imgsz 640 --output results/phase2/export
for NAVSIGHT_BACKEND in best navsight_int8; do
  "$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --model "models/phase2/${NAVSIGHT_BACKEND}.onnx" --name "${NAVSIGHT_BACKEND}_onnx_val" --data configs/phase2/dataset_v2.yaml --manifest results/phase2/dataset/manifest_v2.json --device cpu --native-cache
done
"$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --model models/phase2/best.pt --name selected_fp16_val --data configs/phase2/dataset_v2.yaml --manifest results/phase2/dataset/manifest_v2.json --half --native-cache
"$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --model models/phase2/best.pt --name selected_pt_cpu_val --data configs/phase2/dataset_v2.yaml --manifest results/phase2/dataset/manifest_v2.json --device cpu --native-cache
for NAVSIGHT_BACKEND in best navsight_int8; do
  "$NAVSIGHT_PYTHON" scripts/phase2_evaluate.py --model "models/phase2/${NAVSIGHT_BACKEND}.onnx" --name "${NAVSIGHT_BACKEND}_onnx_strict102" --split test --data configs/phase2/dataset_v2.yaml --manifest results/phase2/dataset/manifest_v2.json --device cpu --native-cache --test-list results/phase2/dataset/strict_recording_holdout.json
done
"$NAVSIGHT_PYTHON" scripts/phase2_benchmark.py
"$NAVSIGHT_PYTHON" main.py infer --source data/raw/roadwork_boston.mp4 --model models/phase2/best.pt --imgsz 640 --device 0 --tracking --optical-flow --birdseye --class-thresholds results/phase2/operating_points/selected_val/thresholds.yaml --output results/phase2/demo/boston_extras
"$NAVSIGHT_PYTHON" scripts/demo_stereo_geometry.py
"$NAVSIGHT_PYTHON" -m pytest -q > results/phase2/tests_wsl.txt
