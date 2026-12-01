# NavSight — technical report

**Anantharaman T S · ERIC Robotics Machine Learning Technical Assignment**

## Problem and assignment scope

Detect traffic cones, temporary barriers and stop signs; estimate camera-relative distance from geometric principles; annotate detections; and compare optimization on CPU/GPU. The available original assignment quotation requires BDD100K contribution, real pretrained fine-tuning, modular implementation, an optimization before/after comparison, identity/contact and personal GitHub submission. Epipolar geometry, homography and optical flow are extra credit. Physical ground-truth validation was explicitly kept pending by the candidate and is not converted into a new mandatory company requirement. [Scope matrix](requirements_traceability.md).

## Data and transfer learning

The versioned dataset contains **2,125 image records**: 1,655 training, 245 validation, 180 full holdout and 45 historical test. Thirty training records are derived reviewed negatives, not independent scenes. The 2,095 non-crop images comprise **368 BDD100K-derived ROADWork**, 69 COCO validation, 999 main ROADWork and 659 COCO training images. This is a bounded BDD contribution, not use of all 100,000 images.

Classes are cone=0, temporary barrier/barricade=1 and stop-sign face=2. Composite ROADWork warning graphic category50 is excluded. Five missing stop faces were visually reviewed in original train/validation; eight model proposals were rejected. Full annotation completeness is not established. Exact image/annotation hashes and restoration instructions are supplied. Duplicate raw box rows are retained for provenance but canonicalized identically by the loader and fixed-point scorer: 92 training, three validation and 24 full-test duplicate rows are removed.

YOLO11n starts from official COCO-pretrained weights. The CPU baseline completed 20 epochs at 320 pixels. The controlled progression executed **30 frozen-backbone epochs at 640**, **30 lower-learning-rate unfrozen epochs**, and **40 expanded-data epochs**: 100 additional epochs across three experiments, not one continuous run. Architecture remains unchanged: 2,605,369 loaded parameters, 2,597,537 after runtime convolution/BatchNorm fusion, which is not pruning. AdamW, batch eight, fixed seed and actual experiment/configuration logs are preserved.

CUDA genuinely ran on an RTX 3050 6 GB through an isolated Ubuntu 24.04 WSL2 environment, Python 3.12 and Torch 2.10+cu128. Native Windows application control remains blocked; no Windows security policy was disabled. The host CPU is a 13th Gen Intel Core i5-13450HX, 10 cores/16 logical processors; benchmark CPU execution uses four threads.

## Splits, selection and detection results

Common validation selects the checkpoint using AP50–95 + 0.15 × macro recall. Per-class confidence thresholds—0.2 cone, 0.3 barrier, 0.6 stop sign—maximize validation F1 on a declared grid. No test data selected the model or thresholds.

The protected **102-image subset belongs to the full 180-image holdout**. Its **22 ROADWork images** exclude all videos used by training/validation; **80 COCO images have unknown scene independence**. It was frozen from metadata before test scoring. New ROADWork splits have distinct 30-second groups and checked GPS buffers above 150 m, but the broader image splits/common validation still share longer recordings with training. Historical test failures informed development. Neither the protected subset nor the full holdout is called perfectly independent.

| Evaluation set | Baseline resolution / AP50–95 | Selected 640 AP50–95 |
|---|---:|---:|
| Common validation, 245 images | 640 / 0.2270 | 0.4059 |
| Protected subset, 102 images | 320 / 0.2389 | **0.3940** |
| Full image holdout, 180 images | 320 / 0.2456 | 0.3959 |
| Historical benchmark, 45 images | 320 / 0.2986 | 0.3994 |

The protected gain is **15.51 percentage points**, not a 15.51% relative gain. Resolution, extra training and dataset expansion all contribute. Inference-only upscaling is reported separately. Protected precision/recall change from 0.4917/0.2966 to **0.7633/0.5049**. AP sweeps confidence; these P/R values use the evaluated split's mean-F1 point and are distinct from deployed-threshold TP/FP/FN.

Selected protected per-class AP50–95/recall: cone **0.2572/0.4308**, barrier **0.1624/0.2157**, stop sign **0.7624/0.8681**. The small ROADWork portion and uneven class/source distributions limit inference from these estimates. Fixed-confidence 0.25 historical targets below 32 source pixels improve only **0/27 → 3/27**. Model-height bins change membership with resolution; source-height bins compare the same targets. [Full ablations, class metrics and size denominators](model_improvement_report.md).

## Geometric distance

Similar triangles give **Z=fᵧH/h**, where focal length is in pixels, physical height in metres, and box height in original source pixels. Network letterboxing is reversed before geometry, and camera intrinsics scale with source resizing. For box-centre pixel (u,v), range is **R=Z√(1+((u−cₓ)/fₓ)²+((v−cᵧ)/fᵧ)²)**; optical depth and Euclidean selected-ray range are different quantities.

Public examples use assumed intrinsics and class dimensions. Invalid boxes, unknown sizes, tiny or implausible measurements are rejected; truncation/assumptions are flagged. Sensitivity envelopes vary assumed size/focal length and are not calibrated confidence intervals. Occlusion/pose cannot automatically be inferred from every detection. Camera-to-robot extrinsics are uncalibrated.

Mathematical tests and independent raw-depth recomputation pass, but **no physical distance MAE/MAPE is claimed**. Equipment/captures remain unavailable by candidate instruction. A printable board, procedure and empty CSV exist. Smoothing, synthetic stereo and qualitative BEV do not substitute for physical validation. [Derivation](geometry.md).

## Edge optimization and benchmarking

Selected PT is exported to fixed-shape batch-one 640 ONNX FP32. Raw pre-NMS tensors match on eight real validation images at rtol/atol 1e-3. Static ORT QDQ quantization uses **128 training-only calibration images**, with image hashes and matching letterboxing. Signed INT8 weights/QDQ nodes and actual QLinear runtime kernels are verified; the graph is mixed precision, not all-INT8 or an assembly-level ISA proof.

| Selected 640 configuration | Predict FPS | Application FPS | File MB |
|---|---:|---:|---:|
| PT CPU FP32 | 13.35 | 15.21 | 5.49 |
| ONNX CPU FP32 | **23.20** | **20.16** | 10.63 |
| Mixed INT8 CPU | 15.93 | 15.78 | **3.17** |
| GPU PT FP32 | 67.79 | 67.66 | 5.49 |
| GPU PT FP16 | 70.15 | 71.38 | 5.49 |

ONNX FP32 is the measured CPU speed recommendation. INT8 is **70.2% smaller** than FP32 ONNX but slower, with protected AP50–95 **0.3945 → 0.3858**. GPU FP16's nominal **3.5%** predict gain is small relative to trial variation; no significant universal acceleration or energy reduction is claimed. Checkpoint storage dtype is distinct from runtime dtype, which was inspected through model-input hooks and parameter types.

Timings use the same WSL hardware/environment, decoded inputs, square resolution, confidence/IoU, batch one, four CPU threads, passive pools, 15 warmups, 60 calls × three rotated trials and CUDA synchronization. Model-forward, predict (preprocess/model/NMS/CPU transfer), and application (adds geometry/drawing) scopes are distinct. Application excludes media I/O and optional extras. Scopes are measured in separate windows; some application aggregates exceeding predict FPS reflect clock/load drift, not reduced work. Raw means, medians, p95 and samples are preserved. [Raw benchmark](../results/phase2/benchmarks/matched_wsl.json).

## Extra credit, failures and tests

Homography validates four-point correspondence and renders **qualitative, nonmetric** BEV ground contacts; raised stop faces are excluded. Cone LK uses Shi–Tomasi features, pyramidal forward/backward consistency and lost-feature reinitialization. Its **11,262 accepted vectors across 336 frames** describe apparent pixels/frame including ego-motion, not cone physical velocity. IoU tracking/EMA use class gating, ambiguity handling, expiration and invalid/gap resets; fragmentation, switches and lag remain.

Synthetic known-point stereo verifies **Z=fB/d**, camera matrices, **E=[t]×R**, **F=Kᵣ⁻ᵀEKₗ⁻¹**, and **xᵣᵀFxₗ=0**. Correspondences are synthetic; no unrelated monocular frames are paired. [Stereo evidence](../results/phase2/demo/stereo/validation.json).

All **451 video frames** decode at **1048×406**, matching 451 JSONL records. Explicit right padding preserves the complete odd-width visualization. CPU reruns of frames 30/180/300 match GPU classes/counts, with maximum box difference **0.0062 px** and independent depth recomputation. At six seconds the pipeline still reports zero detections despite visible cones; this failure is retained. Dense scenes can crowd labels.

All **53 tests** pass in a separately installed CPU environment without inherited system/user packages. Pip consistency, lint/format, genuine three-backend inference and extracted-archive video I/O pass. Phase3 fixes the CI dependency installation; hosted Actions remain unverified until publication. [Independent audit](final_submission_audit.md) · [Reproduction](reproducibility.md).

## Conclusion and references

The assignment's local perception, geometry, optimization and extra-credit work is implemented and evidenced, with improved held-out detection and measured backend trade-offs. Physical accuracy, complete annotation quality and production generalization remain unvalidated. This is an educational prototype without safety certification or downstream autonomous-control validation. The candidate authorized public source and release publication. The reviewed perception source is tagged `v1.0.0` at `7b7fb34`; subsequent documentation records public verification without changing models or perception behavior. See the [final audit](final_submission_audit.md) for current remote checks.

Sources: [BDD100K](https://bdd-data.berkeley.edu/), [ROADWork author release](https://github.com/anuragxel/roadwork-dataset), [ROADWork project, ICCV 2025](https://www.cs.cmu.edu/~roadwork/), [COCO](https://cocodataset.org/), [Ultralytics](https://docs.ultralytics.com/), [OpenCV](https://docs.opencv.org/4.x/), [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html). Separate [code/model/media licensing notices](../THIRD_PARTY_NOTICES.md) apply; no blanket commercial data permission is claimed.
