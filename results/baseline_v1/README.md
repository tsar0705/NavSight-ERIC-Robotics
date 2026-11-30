# NavSight

**Edge-Optimized Object Detection and Geometric Distance Estimation for Robotic Navigation**

ERIC Robotics technical assignment by **Anantharaman T S**. A modular YOLO11n pipeline for cones,
temporary barriers and stop signs, with pinhole depth, image/video/webcam inference, structured output,
camera calibration, real transfer-learning/evaluation evidence and CPU deployment comparisons.

**Status:** local prototype with documented limitations. GitHub publication is pending; this is not a
safety-certified navigation/control system. Public-image metre estimates use assumed intrinsics/sizes.

![Actual BDD prediction](results/predictions/bdd_cone/prediction.jpg)

Actual fine-tuned inference; approximate depth, not measured physical distance. BDD100K/ROADWork
attribution and restrictions: [notices](THIRD_PARTY_NOTICES.md). [Video output](results/demo/boston/prediction.mp4).

## Measured results

Held-out detection: precision=0.7771; recall=0.3755; f1=0.5063; map50=0.4417; map50_95=0.2987. 20 completed fine-tuning epochs on CPU.

- cone: precision 0.7496, recall 0.1762, AP50 0.2172, AP50â€“95 0.0817.
- barrier: precision 0.8254, recall 0.4504, AP50 0.5180, AP50â€“95 0.3349.
- stop_sign: precision 0.7562, recall 0.5000, AP50 0.5898, AP50â€“95 0.4795.


| Configuration | Precision | MB | Test mAP50â€“95 | Predict FPS | E2E FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| pytorch_cpu | FP32 | 5.46 | 0.2987 | 12.74 | 13.18 | 104.34 |
| onnx_cpu | FP32 | 10.50 | 0.2987 | 27.98 | 27.05 | 42.92 |
| int8_cpu | mixed INT8 QDQ | 3.04 | 0.2985 | 25.95 | 23.38 | 63.71 |


- onnx_cpu: 2.196x predict speedup; 54.46% latency reduction; -92.40% artifact-size reduction; +0.00 mAP percentage points.
- int8_cpu: 2.037x predict speedup; 50.90% latency reduction; 44.23% artifact-size reduction; -0.02 mAP percentage points.

INT8 versus ONNX FP32: 0.927x predict throughput, 71.02% smaller artifact, -0.018 mAP50â€“95 percentage points. ONNX FP32 is the measured CPU recommendation; INT8 is a storage option and was slower in the final suite.

GPU FPS: **unmeasured** â€” Windows application control blocked the CUDA PyTorch build. The driver alone
does not establish CUDA availability. [Raw evidence](results/gpu_blocker.txt). Physical distance accuracy
is unvalidated. [Full report](docs/technical_report.md), [benchmark method/results](results/benchmarks/benchmark_report.md).

## Quick start

Python 3.14 was tested on Windows. Use a virtual environment; install CPU PyTorch first, then pinned
dependencies and the package. Other Python 3.11+ systems are not claimed as locally tested.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install -e . --no-deps
python main.py infer --source data/samples/bdd_cone.jpg --model models/best.pt --output results/example
```

Weights are supplied in the local submission ZIP under models/best.pt and best.onnx, with
[SHA256/provenance](models/model_manifest.json). They are excluded from ordinary Git. If reviewing a
source-only checkout, obtain the supplied archive or reproduce training; no external download URL is
claimed. The local CPU environment reused preinstalled CPU PyTorch; application-control restrictions
can affect a fresh wheel installation. See the [reproduction and clean-checkout notes](docs/reproducibility.md).

```bash
python main.py infer --source input.mp4 --model models/best.onnx --device cpu --output results/video
python main.py infer --source 0 --model models/best.pt --device cpu --show --output results/webcam
```

Image output: prediction.jpg + detections.json. Video/webcam: prediction.mp4 + timestamped JSONL.
Use --camera and --dimensions to supply measured camera/object profiles. --imgsz, --conf and --iou
control inference. Model format selects PyTorch/ONNX automatically. Headless saving is default.

## Dataset and transfer learning

Standard BDD100K labels cannot be relabeled wholesale as the requested classes. This project genuinely
uses 368 BDD100K images with ROADWork's extra cone/barrier/barricade annotations, plus 69 COCO explicit
stop-sign images. [Provenance](data/sources.yaml), [mapping](data/class_mapping.yaml), [strategy](docs/dataset_strategy.md).

- train: 327 images; cone 318, barrier 522, stop sign 57 boxes.
- val: 65 images; cone 71, barrier 112, stop sign 10 boxes.
- test: 45 images; cone 51, barrier 63, stop sign 8 boxes.

The 75/15/10 grouped, source-stratified split uses seed 42 and SHA256 deduplication. No near-duplicate
candidates were found by the configured dHash scan. Label completeness, source/class confounding and
only eight stop-sign test boxes limit generalization. COCO's original validation subset is resplit for
this local experiment; these are not official COCO benchmark scores.

```bash
python scripts/download_datasets.py
python scripts/prepare_dataset.py
python scripts/validate_dataset.py
python scripts/check_near_duplicates.py
python scripts/train.py --epochs 1 --imgsz 320 --batch 4 --name smoke --device cpu
python scripts/train.py --epochs 20 --imgsz 320 --batch 8 --freeze 10 --name finetune --device cpu
python scripts/evaluate.py --device cpu
python scripts/export_model.py
python scripts/compare_backends.py
python scripts/quantize_model.py
python scripts/evaluate.py --model models/navsight_int8.onnx --device cpu --name int8_test
```

YOLO11n initializes official COCO weights; a smoke run precedes substantive adaptation. The first ten
layers are frozen to fit CPU constraints. AdamW, mild geometric/HSV augmentation and validation-based
checkpoint selection are used. [Training curves](results/figures/training_curves.png),
[confusion matrix](results/evaluation/pytorch_test/confusion_matrix.png), [failure analysis](results/evaluation/error_analysis.md).
Raw datasets and unneeded checkpoints are not redistributed. [Colab workflow](notebooks/training_colab.ipynb) is prepared, not executed.

## Geometry and calibration

Optical-axis depth **Z = fy H / h** (or fx W / w). Focal length is pixels, physical dimensions metres,
and box dimensions source pixels. Intrinsics scale with full-frame resizing; detector letterbox padding
is restored before geometry. Camera-frame range is separately computed from the selected box centre.
Unknown size, occlusion, truncation and pose can bias estimates. Detector confidence is not distance confidence.

```bash
python scripts/calibrate_camera.py calibration_images --columns 9 --rows 6 --square-m 0.025
python scripts/evaluate_distance.py
python scripts/evaluate_distance.py --csv measured_distances.csv
```

The first distance command validates synthetic arithmetic only. Use independently measured ground truth
for the CSV command. Default intrinsics/dimensions are examples, not physical calibration. [Derivation,
capture procedure, uncertainty and stereo theory](docs/geometry.md).

## Architecture and layout

```mermaid
flowchart LR
 A[Image / video / webcam] --> B[Undistort / letterbox]
 B --> C[Fine-tuned YOLO11n: PyTorch or ONNX]
 C --> D[NMS / original-coordinate boxes]
 D --> E[Geometric depth / range / status]
 E --> F[Overlay and JSON / JSONL]
```

src/navsight contains detection, geometry, calibration, rendering and pipeline modules. scripts contains
repeatable data/training/evaluation/export/quantization/benchmark/audit tools. configs holds documented
camera, object and experiment settings. tests, results, docs and notebooks contain verification/evidence.
The stack is Python, PyTorch, Ultralytics, OpenCV, NumPy, ONNX Runtime, PyYAML, Matplotlib, pytest and Ruff.
Pinned tested dependencies and a measured Windows dependency closure are included. [Detailed architecture](docs/architecture.md).

## Optimization and verification

```bash
python scripts/benchmark_suite.py
python scripts/benchmark.py --device cpu --name pytorch_cpu
python scripts/benchmark.py --model models/best.onnx --device cpu --name onnx_cpu
python scripts/benchmark.py --model models/navsight_int8.onnx --device cpu --name int8_cpu
python scripts/analyze_errors.py
python -m pytest -v
python -m ruff check src scripts tests main.py
python scripts/verify_submission.py
```

Benchmarks separate backend-forward, predict and full geometry/annotation timings, with matched four-thread
CPU settings, warmed execution and recorded latency distributions. Accuracy is re-evaluated after export
and quantization. INT8 calibration uses training data only. [Optimization report](docs/optimization.md),
[test log](results/test_report.txt), [submission verifier](results/submission_verification.json).

Optional extras: stereo/epipolar theory documented; ground-plane ray intersection unit tested. Homography
demo, optical flow, temporal smoothing/tracking, ROS 2, Docker and actual edge-device deployment are deferred.
CI is provided for lightweight tests; remote GitHub Actions execution is not claimed.

## Review before submission

NOT READY â€” MANDATORY REQUIREMENTS REMAIN INCOMPLETE: GitHub upload/release verification and candidate annotation/assessment review remain.
Physical calibration and GPU/target-device measurements are documented limitations. Do not use this pipeline
to control a robot without independent validation. [Limitations](docs/limitations.md), [requirements traceability](docs/requirements_traceability.md),
[reproduction/publishing commands](docs/reproducibility.md), [interview guide](docs/interview_preparation.md), [email draft](docs/submission_email.txt).

## License, references and contact

Source and derived YOLO model obligations: [AGPL-3.0](LICENSE), subject to separate [third-party/data notices](THIRD_PARTY_NOTICES.md).
BDD100K data are restricted to the stated research/not-for-profit terms unless separately licensed;
COCO photographs retain individual licenses. Selected example credits: [data/samples](data/samples/README.md).
References: [BDD100K](https://github.com/bdd100k/bdd100k), [ROADWork](https://github.com/anuragxel/roadwork-dataset),
[COCO](https://cocodataset.org/), [Ultralytics](https://docs.ultralytics.com/), [OpenCV calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html),
[ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

Name: **Anantharaman T S**  
GitHub: [tsar0705](https://github.com/tsar0705)  
Email: anantharaaman.ts@gmail.com  
Phone: 8778921236

The candidate confirmed these contact details and approved their public inclusion. The work used AI
assistance; the candidate must verify assessment rules, understand the implementation and defend the results.
