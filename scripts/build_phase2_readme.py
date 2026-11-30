"""Write concise reviewer entry points from measured Phase 2 summaries."""

import json
from pathlib import Path


def main():
    summary = json.loads(Path("results/phase2/report_summary.json").read_text())
    old, new = summary["baseline_new_test"], summary["selected_new_test"]
    Path("README.md").write_text(
        f"""# NavSight

**Object detection and geometric distance estimation for robotic navigation**

ERIC Robotics technical assignment by **Anantharaman T S**. YOLO11n detects cones, temporary barriers and stop signs. The pipeline provides approximate pinhole depth, image/video/webcam inference, structured JSON, tracking and EMA, sparse cone optical flow, illustrative bird's-eye projection, camera-calibration utilities and a synthetic stereo geometry demonstration.

**Status: local research prototype with documented limitations.** Real distance calibration/validation is pending because physical equipment is unavailable. Public-image metre estimates use assumed intrinsics and object dimensions. This is not a safety-certified autonomous-control system. GitHub publication awaits candidate authorization.

![Actual Phase 2 demo frames](results/phase2/demo/boston_extras/uniform_timestamps.jpg)

Actual inference at fixed timestamps, including mistakes. The Boston clip is qualitative: overlap with ROADWork training scenes is unverified. [Full video](results/phase2/demo/boston_extras/prediction.mp4). BDD/ROADWork attribution and restrictions apply: [notices](THIRD_PARTY_NOTICES.md).

## Measured improvement

The protected **102-image subset** reports baseline-320 AP50–95 **{old["map50_95"]:.4f}**, selected-640 AP50–95 **{new["map50_95"]:.4f}**, selected precision **{new["precision"]:.4f}**, recall **{new["recall"]:.4f}**. It contains22 ROADWork images from videos absent from train/validation and80 COCO image holdouts whose scene independence is unverified. This metadata-only subset was frozen before any test evaluation. Full180 image-holdout results are reported separately because longer ROADWork recordings overlap train/validation. P/R use the evaluation split's mean-F1 point; deployed thresholds use validation only. Selected run: `{summary["selection"]}`. Resolution, training and expansion all contribute; inference-only640 is a separate ablation.

The original 45-image benchmark and all baseline weights/results remain preserved. Historical failure observations influenced development, so its results are labeled historical. V2 contains **1,655 train / 245 validation / 180 new test / 45 historical test** images, including 30 reviewed train-only negative crops. Five missing stop faces were corrected in training/validation. Image/annotation hashes, scene grouping and split limitations are recorded in the manifest.

Actual CUDA training and inference work in an isolated Ubuntu 24.04 WSL2 environment with Python 3.12, Torch 2.10+cu128 and RTX 3050 6 GB. Native Windows CUDA loading remains blocked by application control; no security policy was changed. [Measured model/benchmark report](docs/model_improvement_report.md) includes matched CPU/GPU FP32/FP16 timings, ONNX parity, INT8 accuracy and executed integer-kernel evidence. [Completion and traceability](docs/phase2_completion_report.md) identifies pending requirements.

![New test comparison](results/phase2/figures/new_test_comparison.png)

## Install

Run from the extracted project root. WSL/Linux Python 3.12 was independently verified. For GPU, first install the official pinned CUDA wheels; use the CPU index instead for a CPU-only installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install -e . --no-deps
python -m pip check
python -m pytest -q
```

CPU alternative for the torch installation: `--index-url https://download.pytorch.org/whl/cpu`. On Windows, use `.venv\\Scripts\\Activate.ps1`; native CUDA availability is not implied. The supplied [Colab notebook](notebooks/NavSight_GPU_Training_and_Benchmarking.ipynb) is a portable fallback, statically checked but not claimed as Colab-executed. WSL reproduction details and the exact installed package lock are under `results/phase2/gpu/`.

If WSL reports missing `ensurepip`, the verified non-administrator bootstrap is `curl -L https://bootstrap.pypa.io/virtualenv.pyz -o /tmp/navsight-virtualenv.pyz` followed by `python3 /tmp/navsight-virtualenv.pyz .venv`. Then activate and run the install commands above. This uses official PyPA tooling without inheriting system packages or changing Windows security policy.

## Run

```bash
python main.py infer --source data/samples/bdd_cone.jpg --model models/phase2/best.onnx --imgsz 640 --output results/my_image
python main.py infer --source your_video.mp4 --model models/phase2/best.pt --device 0 --imgsz 640 --tracking --optical-flow --birdseye --class-thresholds results/phase2/operating_points/selected_val/thresholds.yaml --output results/my_video
python main.py infer --source 0 --model models/phase2/best.onnx --imgsz 640 --tracking --show --output results/my_camera
```

Omit `--device 0` for CPU. Selected weights are `models/phase2/best.pt`, `best.onnx` and `navsight_int8.onnx`; [artifact hashes](models/phase2/model_manifest.json). Original default CLI model/size remain compatible with Phase 1; explicitly pass the Phase 2 paths and 640 pixels as above. Outputs include annotated media and JSON/JSONL, confidence, boxes, distance reliability, raw/smoothed estimates and optional motion/BEV records. Optical flow is apparent pixels/frame including camera motion. BEV is illustrative and nonmetric. IoU tracking can fragment identities, and EMA adds lag.

## Reproduce and inspect

- [Model improvement report](docs/model_improvement_report.md): ablations, common validation selection, new/historical test metrics, class/size recall, threshold curves, training and matched benchmarks.
- [Initial audit](docs/phase2_initial_audit.md): baseline protocol corrections and safe GPU diagnosis.
- [Versioned manifest](results/phase2/dataset/manifest_v2.json), [integrity audit](results/phase2/dataset/integrity_audit.json), [annotation decisions](data/annotation_reviews.json).
- `python scripts/restore_phase2_dataset.py --download`: restores exact images/labels from pinned metadata and public sources. Requires network and acceptance of source licenses; full data are excluded from the archive. Never use test images for calibration/training.
- `scripts/run_phase2_stage1.sh`, `run_phase2_stage2.sh`, `run_phase2_final_measurements.sh`: exact experiment sequence. These refuse to overwrite recorded runs; reproduce in a separate checkout/output tree. Stage 1 requires restoring the original `data/processed` via the Phase 1 preparation scripts; the portable notebook restores v2 directly.
- `python scripts/demo_stereo_geometry.py`: explicitly synthetic known-geometry stereo exercise, with CSV and plots.
- [Physical capture procedure](docs/physical_validation_phase2.md), [printable chessboard](results/phase2/physical_validation/chessboard_20mm.svg): prepared, no real measurements claimed.
- `PYTHONPATH=src python scripts/phase2_smoke.py`: source-location, dependency, test, three-backend and video smoke verification in an extracted bundle.

Known limits include incomplete annotation audit, unknown COCO geographic independence, small/occluded misses and sign false positives, assumed physical dimensions/intrinsics, qualitative homography and lack of production safety validation. Preserve failed examples and consult all reliability flags.

## Contact and licensing

Anantharaman T S · GitHub [tsar0705](https://github.com/tsar0705) · [anantharaaman.ts@gmail.com](mailto:anantharaaman.ts@gmail.com) · 8778921236. Candidate approved these public contact details. Repository publication and recruiter email sending remain pending candidate actions.

Code: [AGPL-3.0-or-later](LICENSE), with upstream Ultralytics/model obligations. Dataset and derived-media rights are separate; see [third-party notices](THIRD_PARTY_NOTICES.md). Raw datasets, environments, secrets and source training mosaics are excluded from `NavSight_ERIC_Robotics_Final_Submission.zip`; the original submission ZIP remains unchanged.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
