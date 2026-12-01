# NavSight

**Object detection and geometric distance estimation for robotic navigation**  
**Anantharaman T S · ERIC Robotics Machine Learning Technical Assignment**

NavSight is a lightweight robotic perception prototype that detects traffic cones, temporary barriers and stop signs, estimates camera-relative distance using monocular geometry, and supports PyTorch, ONNX FP32 and mixed INT8 inference.

![Actual cone detections and approximate depth](docs/assets/cone.jpg)

Actual model output after five warm-up predictions; `~` marks assumed geometry, not measured accuracy. The live per-image FPS caption is separate from the repeated benchmark below. [Technical report](docs/technical_report.md) · [Reproduction](docs/reproducibility.md) · [Independent audit](docs/final_submission_audit.md)

## Verified results

YOLO11n transfer learning uses **2,125 image records**: 1,655 training, 245 validation, 180 full holdout and 45 historical test. Thirty training records are derived negative crops, not independent scenes. BDD100K contributes **368 annotated source images through ROADWork's BDD-derived release**, supplemented by main ROADWork and COCO; the full 100,000-image BDD100K dataset was not used.

The 640-pixel checkpoint was selected on validation. Additional experiments completed **30 + 30 + 40 = 100 epochs**, not one continuous training run.

| Protected subset, square preprocessing | Baseline 320 | Selected 640 |
|---|---:|---:|
| mAP50–95 | 0.2389 | **0.3940** |
| Precision | 0.4917 | **0.7633** |
| Recall | 0.2966 | **0.5049** |

The protected **102-image subset is part of the 180-image holdout**, not additional data: **22 ROADWork images** exclude training/validation source videos; **80 COCO images have unverified scene independence**. Full-holdout/common-validation images can share longer ROADWork recordings with training. Historical test observations informed development. The AP gain is **15.51 percentage points**; resolution and training/data changes both contribute. P/R above use the evaluated split's mean-F1 point; deployed thresholds use validation only. [Protocols and per-class/size results](docs/model_improvement_report.md).

| Selected model, batch one at 640 | Predict FPS | Application FPS¹ | File MB |
|---|---:|---:|---:|
| PyTorch CPU FP32 | 13.35 | 15.21 | 5.49 |
| **ONNX CPU FP32** | **23.20** | **20.16** | 10.63 |
| Mixed INT8 ONNX CPU | 15.93 | 15.78 | **3.17** |
| GPU PyTorch FP32 | 67.79 | 67.66 | 5.49 |
| GPU PyTorch FP16 | 70.15 | 71.38 | 5.49 |

¹ Application timing adds geometry/drawing, excludes media I/O and optional extras. Separate timing windows and laptop clock/load drift explain some application aggregates exceeding predict throughput. Same WSL environment, RTX 3050 6 GB, inputs, four CPU threads, rotated trials and CUDA synchronization. **The nominal 3.5% FP16 gain is small relative to trial variation.**

ONNX FP32 is the measured CPU speed choice. INT8 is **70.2% smaller than FP32 ONNX**, but slower; protected mAP50–95 changes from 0.3945 to 0.3858. Calibration uses 128 training images only; actual quantized-kernel execution is verified. [Raw benchmarks](results/phase2/benchmarks/matched_wsl.json).

## Actual examples

<img src="docs/assets/barrier.jpg" alt="Actual barrier predictions and reliability flags" width="49%"> <img src="docs/assets/stop_sign.jpg" alt="Actual stop-sign prediction and approximate depth" width="49%">

Illustrative training/validation/sample scenes, not holdout evidence. All predictions are preserved. Stop photo: **ell brown**, [Gordes – Stop sign](https://www.flickr.com/photos/ell-r-brown/5836914735/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/); overlays are modifications. BDD examples retain research/not-for-profit terms. [Media attribution](docs/assets/README.md).

![Actual tracking, sparse LK vectors and qualitative bird’s-eye view](results/demo/optical_flow/apparent_motion.jpg)

[Full 451-frame video](results/phase2/demo/boston_extras/prediction.mp4), with matching JSONL and a 1048×406 canvas. Bird's-eye geometry is **nonmetric**; vectors are apparent pixels/frame including camera motion. Training-scene overlap is unverified. [Uniform-time frames](results/phase2/demo/boston_extras/uniform_timestamps.jpg) retain missed cones at about six seconds.

![Measured accuracy, speed and model size](results/phase2/figures/accuracy_speed_size.png)

## Method

```mermaid
flowchart LR
    A[Image / video / webcam] --> B[Square letterbox + detector + NMS]
    B --> C[Source-coordinate boxes + geometric depth]
    C --> D[Optional tracking + EMA]
    D --> E[Optional cone LK + qualitative BEV]
    E --> F[Annotated media + JSON / JSONL]
```

Optical depth **Z = fᵧ H / h** uses focal length in pixels, object height in metres and restored source-pixel box height. Camera range is calculated separately. Unknown sizes/invalid boxes are rejected; assumptions, truncation and sensitivity bounds are reported. Occlusion/pose are not automatically known. **Physical distance validation remains pending by candidate request**; camera-to-robot extrinsics are uncalibrated. [Geometry](docs/geometry.md) · [Dataset strategy](docs/dataset_strategy.md).

Optional extras include validated homography, sparse pyramidal LK, IoU tracking/EMA, and an **explicitly synthetic** stereo exercise with essential/fundamental matrices and epipolar checks. These are educational demonstrations, not validated autonomous navigation. [Architecture](docs/architecture.md) · [Stereo evidence](results/phase2/demo/stereo/validation.json).

## Install and run

Python 3.12 on Linux/WSL is independently verified. From the extracted submission root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install -e . --no-deps
python -m pip check
python -m pytest -q
python main.py infer --source data/samples/bdd_cone.jpg --model models/phase2/best.onnx --imgsz 640 --output results/my_image
```

For CUDA use `/whl/cu128` instead of `/whl/cpu`, then add `--device 0` with the PT model. WSL GPU execution works; native Windows CUDA remains blocked by application control. No security policy was disabled. [Bootstrap, exact locks and reproduction](docs/reproducibility.md).

For the exact verified Linux CPU transitive versions, use `requirements-cpu-lock.txt` after installing the CPU Torch wheels, then install the source separately as above.

```bash
python main.py infer --source your_video.mp4 --model models/phase2/best.pt --device 0 --imgsz 640 --tracking --optical-flow --birdseye --class-thresholds configs/phase2/class_thresholds.yaml --output results/my_video
```

**Model availability:** weights are excluded from ordinary Git. The verified local submission ZIP contains `models/phase2/best.pt`, `best.onnx`, `navsight_int8.onnx` and preserved baseline/candidate artifacts. [Hashes](models/phase2/model_manifest.json). [Public source](https://github.com/tsar0705/NavSight-ERIC-Robotics) and [v1.0.0 release](https://github.com/tsar0705/NavSight-ERIC-Robotics/releases/tag/v1.0.0) are published. After cloning, run `python scripts/download_release_models.py` to download and SHA-256 verify the three selected models before inference. [Release plan](docs/release_plan.md).

## Verification and limits

**53 tests pass** in the isolated CPU environment; extracted-archive inference succeeds on all three backends. [Independent audit evidence](results/phase3/independent_evidence_audit.json) · [Mandatory/optional traceability](docs/requirements_traceability.md).

Small-object misses remain weak: historical targets under 32 source pixels improved from **0/27 to 3/27** at confidence 0.25. Labels are not exhaustively audited; COCO geography is unknown; IoU IDs can switch; EMA adds lag. Depth estimates are not measured accuracy. This is not a safety-certified or production-ready system. [Limitations](docs/limitations.md) · [Interview preparation](docs/interview_preparation.md).

## Contact and references

**Anantharaman T S** · GitHub [tsar0705](https://github.com/tsar0705) · [anantharaaman.ts@gmail.com](mailto:anantharaaman.ts@gmail.com) · **8778921236**

[BDD100K](https://bdd-data.berkeley.edu/) · [ROADWork](https://www.cs.cmu.edu/~roadwork/) · [COCO](https://cocodataset.org/) · [Ultralytics](https://docs.ultralytics.com/) · [OpenCV](https://docs.opencv.org/4.x/) · [ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

Code/model distribution follows [AGPL-3.0-or-later](LICENSE) and upstream obligations. Media/datasets retain separate licenses and research, attribution or share-alike conditions; see [notices](THIRD_PARTY_NOTICES.md). No recruiter email has been sent.
