# NavSight Phase 2 model improvement report

Selected candidate: **d_expanded**, sealed on common validation AP50–95 + 0.15 × macro recall. No test metric selected the checkpoint or confidence thresholds. On the protected **102-image subset**, AP50–95 changed from **0.2389** (baseline 320) to **0.3940** (selected 640), a change of **+15.51 percentage points**. Resolution and data/training changes both contribute; the inference-only 640 ablation is reported separately.

## Preserved baseline and protocol

Tag `baseline-v1-verified` preserves commit `34bcafc`. Original models, reports, predictions, metrics and hashes remain under `models/baseline_v1/` and `results/baseline_v1/`. The original submission ZIP is unchanged. Original matched-square historical AP50–95 was 0.2986792. Earlier rectangular-preprocessing numbers must not be mixed with it.

All current AP evaluations use square letterboxing, batch one and the same pinned Ultralytics 8.4.220. P/R in the table use the evaluated split's smoothed mean-F1 point; they are descriptive, not the deployed thresholds. AP sweeps confidence. Fixed-threshold IoU-0.5 matching is reported independently. Candidate checkpoints within training runs use Ultralytics validation fitness; cross-run selection uses the explicitly recorded common-validation score.

## Data

V1 had 437 images (327 train, 65 validation, 45 test). V2 has 2125 images: 1655 train, 245 validation, 180 new test and 45 historical test. Training boxes: cone 2422, barrier 1928, stop sign 615. Thirty training images are reviewed derived negatives, not new independent scenes. Five missing stop-sign faces were added only to original train/validation images after visual review; eight model-proposed faces were rejected. Review is explicitly Codex visual inspection, with candidate review recommended, not a claimed human annotation audit.

Added sources are the author's main ROADWork release (cone, barricade/barrier) and COCO train2017 stop signs. Composite ROADWork category 50 is excluded. Original class/source confounding is reduced, not eliminated: cones/barriers and most stop signs still originate from different source distributions. Selected annotation completeness is not established for all new photos; small occluded objects can remain unlabeled.

The original 45-image test is byte-identical, but historical failures influenced development, so it is not called a fresh holdout. New test selection preceded candidate inspection. Expanded ROADWork splits use distinct recording/30-second groups and GPS buffers; measured minimum cross-split distances are {'train_val': 151.89765107302568, 'train_test': 156.362616936095, 'val_test': 171.12644544913604}. COCO lacks verified scene/geography metadata. Exact hashes and cross-split dHash exclusions provide heuristic leakage protection, not proof of independence. Two dHash candidates were conservatively excluded, not asserted to be confirmed duplicates. Manifest images/labels, dimensions, bounds, groups and protected test hashes passed audit; 2125 pairs were independently restored byte-exactly.

## Training and GPU

All candidates retain the same YOLO11n architecture: 2,605,369 loaded parameters and 2,597,537 after runtime convolution/BatchNorm fusion, verified in CPUFP32, GPUFP32 and GPUFP16. Fusion is not pruning. Actual forward input shapes are batch1×3×640×640. Runtime parameter/input dtype observations are recorded independently of filename/configuration labels.

Raw source-label records contain identical duplicate boxes. Ultralytics' loader removed92 train,3 validation and24 full-test duplicates. Effective unique training boxes are cone2406, barrier1852, stop615; validation388/194/99; full-test359/179/91. Raw manifest counts above preserve source provenance rather than claiming all records are independent objects. Fixed-threshold scoring applies the same float32 normalized-row deduplication before matching, so duplicates do not inflate false negatives. Labels and protected historical hashes are not rewritten. The audit is `duplicate_annotation_audit.json`; historical labels contain no duplicate rows.

Existing Ubuntu 24.04 WSL2 resolved CUDA safely. An isolated Python 3.12 environment, Torch 2.10.0+cu128 and RTX 3050 6 GB passed a known CUDA matrix calculation and actual training/inference. No Windows security controls were changed. Native Windows DLL loading remains blocked. GPU evidence is in `results/phase2/gpu/wsl_system_info.json`; dependency lock and install/run logs are retained.

- b_highres_frozen: 30 epochs, 260.73 s, freeze 10, LR 0.0003, data `configs/phase2/dataset_v1.yaml`.
- c_highres_unfrozen: 30 epochs, 283.60 s, freeze 0, LR 0.0001, data `configs/phase2/dataset_v1.yaml`.
- d_expanded: 40 epochs, 1081.99 s, freeze 0, LR 0.0001, data `configs/phase2/dataset_v2.yaml`.

Runs use 640 pixels, batch 8, AdamW, seed 42, deterministic mode, mosaic 0.5, 2-epoch low-bias warmup and training-only augmentation. B freezes ten layers; C and D unfreeze all trainable layers at lower LR. D starts from the better B/C original-validation score. This is a controlled progression, not an exhaustive hyperparameter search; expanded data and further optimization are not causally isolated.

## Common validation selection

| Configuration | Precision | Recall | AP50 | AP50–95 |
|---|---:|---:|---:|---:|
| b_highres_frozen | 0.6776 | 0.4556 | 0.4722 | 0.3028 |
| c_highres_unfrozen | 0.6863 | 0.4636 | 0.4980 | 0.3225 |
| d_expanded | 0.7149 | 0.5862 | 0.6051 | 0.4059 |
| baseline | 0.5733 | 0.3951 | 0.3959 | 0.2270 |

## Sealed test results

The full 180-image holdout is image-disjoint, GPS-buffered and uses different 30-second groups, but some longer ROADWork source videos overlap training/validation. Before any test evaluation, `strict_recording_holdout.json` was committed to exclude every ROADWork test video ID present in either training or validation, across all sequences/time bins. The resulting strict102 contains22 ROADWork images and80 COCO images. It is a subset, not102 additional images. No model or test metrics defined it. COCO scene/geography remains unknown; only the ROADWork portion has verified full-video exclusion. The small22-image ROADWork portion limits statistical confidence. Common validation still shares longer recordings with training, a limitation of selection. Full180 results are secondary and clearly labeled, not presented as recording-independent.

| Configuration | Precision | Recall | AP50 | AP50–95 |
|---|---:|---:|---:|---:|
| Baseline 320, strict102 | 0.4917 | 0.2966 | 0.3343 | 0.2389 |
| Baseline 640, strict102 | 0.5286 | 0.3532 | 0.3735 | 0.2425 |
| Selected 640, strict102 | 0.7633 | 0.5049 | 0.5575 | 0.3940 |
| Baseline 320, full image180 | 0.4509 | 0.3409 | 0.3548 | 0.2456 |
| Selected 640, full image180 | 0.6839 | 0.5349 | 0.5565 | 0.3959 |
| Baseline 320, historical | 0.7770 | 0.3753 | 0.4416 | 0.2986 |
| Selected 640, historical | 0.7901 | 0.5338 | 0.6400 | 0.3994 |

| Class | Baseline new-test AP50–95 | Selected AP50–95 | Selected recall |
|---|---:|---:|---:|
| cone | 0.0583 | 0.2572 | 0.4308 |
| barrier | 0.0246 | 0.1624 | 0.2157 |
| stop_sign | 0.6337 | 0.7624 | 0.8681 |


![New test comparison](../results/phase2/figures/new_test_comparison.png)

## Operating point and small objects

Deployed-threshold results on strict102 (IoU0.5), distinct from the AP tables:

| Class | Validation threshold | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| cone | 0.20 | 32 | 14 | 33 | 0.696 | 0.492 | 0.577 |
| barrier | 0.30 | 11 | 6 | 40 | 0.647 | 0.216 | 0.324 |
| stop_sign | 0.60 | 72 | 5 | 19 | 0.935 | 0.791 | 0.857 |


Class thresholds were selected by per-class validation F1 on a predeclared grid (ties choose higher confidence): `{'0': 0.2, '1': 0.3, '2': 0.6}`. Test thresholds are fixed. The raw per-image predictions, full sweep, TP/FP/FN and source/model-height strata are saved under `results/phase2/operating_points/`. Lowering confidence can increase recall and false positives; it does not change standard AP into a fixed-point metric.

The following compares fixed confidence 0.25, IoU ≥0.5 on strict102. Source-height groups compare the same targets. Effective model-height groups change membership when resolution changes, so their denominators differ; model heights exclude letterbox padding. Full180 size scores are also retained as secondary evidence.

| Space / height | Baseline320 matches / targets | Recall | Selected640 matches / targets | Recall |
|---|---:|---:|---:|---:|
| source / <16 px | 0 / 8 | 0.000 | 2 / 8 | 0.250 |
| source / 16-31 px | 3 / 41 | 0.073 | 11 / 41 | 0.268 |
| source / 32-63 px | 13 / 53 | 0.245 | 25 / 53 | 0.472 |
| source / 64+ px | 61 / 105 | 0.581 | 82 / 105 | 0.781 |
| model / <16 px | 7 / 112 | 0.062 | 11 / 64 | 0.172 |
| model / 16-31 px | 15 / 29 | 0.517 | 29 / 48 | 0.604 |
| model / 32-63 px | 21 / 27 | 0.778 | 20 / 29 | 0.690 |
| model / 64+ px | 34 / 39 | 0.872 | 60 / 66 | 0.909 |


On the unchanged historical45, source-height <32px matches at confidence0.25 changed from 0 to 3 of 27 targets. This remains weak distant-object performance; the improvement does not solve small-object misses.

![Validation confidence sweep](../results/phase2/figures/validation_threshold_sweep.png)

## Export and quantization

Selected artifacts are `models/phase2/best.pt`, `best.onnx`, and `navsight_int8.onnx`. Eight real validation images passed raw pre-NMS FP32 tensor parity (`True`; rtol/atol 1e-3). ONNX and FP16 validation AP are recorded independently. Static ORT QDQ calibration uses 128 training-only images with exact deployment letterboxing. Graph checks verify QuantizeLinear/DequantizeLinear and signed INT8 weights. Actual integer-kernel execution observed: **True**, ops `{'QLinearConv': 88, 'QLinearMatMul': 2, 'QLinearSoftmax': 1, 'QLinearAdd': 2}`. The graph is mixed precision, not all-INT8; this is runtime operator evidence, not assembly-level ISA inspection. Quantization accuracy/speed tradeoffs must be assessed from measured values rather than the filename.

Backend validation AP50–95: PT 0.40588; ONNX FP32 0.40532; ONNX INT8 0.39977; GPU FP16 0.40401.

## Matched CPU/GPU deployment benchmark

Matched strict102 export accuracy: ONNX FP32 AP50–95 0.39453, INT8 0.38575; change -0.877 percentage points. This accuracy check does not change the sealed checkpoint or calibration data.

`runtime_precision.json` records forward pre-hook observations of actual640 input tensor dtype/device and model parameter dtypes for CPUFP32, GPUFP32 and GPUFP16, independently of configuration labels.

| Backend / resolution | Predict FPS | E2E FPS | Predict mean / p95 ms | Model MB |
|---|---:|---:|---:|---:|
| baseline320_cpu_fp32 / 320 | 26.18 | 27.21 | 38.19 / 60.28 | 5.46 |
| baseline640_cpu_fp32 / 640 | 10.80 | 13.78 | 92.63 / 118.99 | 5.46 |
| pt_cpu_fp32 / 640 | 13.35 | 15.21 | 74.88 / 110.94 | 5.49 |
| onnx_cpu_fp32 / 640 | 23.20 | 20.16 | 43.10 / 51.85 | 10.63 |
| onnx_cpu_int8 / 640 | 15.93 | 15.78 | 62.79 / 76.59 | 3.17 |
| pt_gpu_fp32 / 640 | 67.79 | 67.66 | 14.75 / 24.30 | 5.49 |
| pt_gpu_fp16 / 640 | 70.15 | 71.38 | 14.25 / 22.83 | 5.49 |


ONNX FP32 / PT CPU predict throughput: 1.737×. INT8 / ONNX FP32 throughput: 0.686×; INT8 serialized-size reduction vs ONNX FP32: 70.17%. GPU FP16 / GPU FP32 predict throughput: 1.035×. These are measured ratios for this suite, not hardware-independent expectations.

Measured CPU throughput choice: **onnx_cpu_fp32** on this hardware at640. Use the table's accuracy/size trade-offs for deployment constraints; INT8's smaller file is not evidence of a speedup. GPU FP16 trades a measured validation accuracy difference for its measured latency; no power/energy benefit is claimed without a power measurement.

![Measured accuracy, speed and size](../results/phase2/figures/accuracy_speed_size.png)

| Backend | Scope | Mean ms | Median ms | P95 ms |
|---|---|---:|---:|---:|
| baseline320_cpu_fp32 | backend_forward | 39.75 | 36.67 | 56.28 |
| baseline320_cpu_fp32 | predict | 38.19 | 34.68 | 60.28 |
| baseline320_cpu_fp32 | end_to_end | 36.75 | 35.29 | 47.31 |
| baseline640_cpu_fp32 | backend_forward | 64.15 | 56.60 | 92.49 |
| baseline640_cpu_fp32 | predict | 92.63 | 91.17 | 118.99 |
| baseline640_cpu_fp32 | end_to_end | 72.57 | 69.37 | 96.60 |
| pt_cpu_fp32 | backend_forward | 59.64 | 57.98 | 72.87 |
| pt_cpu_fp32 | predict | 74.88 | 66.61 | 110.94 |
| pt_cpu_fp32 | end_to_end | 65.74 | 63.46 | 79.37 |
| onnx_cpu_fp32 | backend_forward | 39.17 | 38.10 | 44.93 |
| onnx_cpu_fp32 | predict | 43.10 | 42.29 | 51.85 |
| onnx_cpu_fp32 | end_to_end | 49.61 | 47.98 | 67.12 |
| onnx_cpu_int8 | backend_forward | 55.34 | 54.92 | 71.85 |
| onnx_cpu_int8 | predict | 62.79 | 62.55 | 76.59 |
| onnx_cpu_int8 | end_to_end | 63.38 | 62.31 | 85.89 |
| pt_gpu_fp32 | backend_forward | 8.66 | 7.42 | 16.10 |
| pt_gpu_fp32 | predict | 14.75 | 13.61 | 24.30 |
| pt_gpu_fp32 | end_to_end | 14.78 | 13.46 | 24.58 |
| pt_gpu_fp16 | backend_forward | 9.68 | 8.23 | 16.82 |
| pt_gpu_fp16 | predict | 14.25 | 13.15 | 22.83 |
| pt_gpu_fp16 | end_to_end | 14.01 | 12.63 | 21.98 |


Same WSL OS, hardware, decoded validation inputs and four CPU threads; 15 warmups, 60 timed calls × 3 trials per scope, rotated model order, GPU synchronization, passive pools and ORT spinning disabled. Predict includes preprocessing, model, NMS and CPU result transfer. E2E adds geometry and annotation, excludes video I/O and optional extras. Backend-forward timings use actual preprocessed tensors and are separately recorded. FPS here is 1000 / pooled mean latency; p95 uses pooled samples. Model MB is serialized bytes/1e6; PT checkpoints store half weights but CPU runtime is FP32. Baseline 320 and 640 timings isolate resolution cost. Original Windows baseline throughput is historical and is not used for same-OS speedup claims. Laptop clocks, thermal state and background load limit repeatability; do not extrapolate to other edge hardware.

## Perception extensions and physical distance

Concrete retained failure: the uniform-time frame at about6 seconds (frame180) has zero reported detections despite visible cones around the truck. This is a qualitative visual observation, not exhaustively annotated video recall. Better later frames and higher aggregate AP do not remove this failure. Dense frames can also crowd annotation labels; the separate feature preview uses at most six detections for readability, while the full prediction sequence and uniform timestamps remain available.

Actual Boston execution decoded 451 frames and produced 451 JSONL records. Homography frames: 451; flow frames: 336; accepted LK vectors: 11262; tracking IDs: 220. `results/phase2/demo/boston_extras/` contains video, uniform-time failure-preserving frames, JSON and raw/EMA trace. Source-scene overlap with main ROADWork training is unverified; the video is qualitative, never held-out accuracy evidence.

Homography validates quadrilaterals and renders an illustrative BEV with cone/barrier ground contacts. It is not metric ground calibration; raised stop-sign faces are excluded. Sparse cone flow uses tracked ROIs, Shi–Tomasi features, pyramidal LK and forward/backward rejection/reinitialization. Vectors are apparent pixels/frame including ego-motion, not obstacle velocity. Class-gated IoU tracking avoids ambiguous association and expires tracks; IDs can fragment/switch. Per-track EMA resets on invalid depths and missed frames; jitter reduction adds lag and does not establish physical accuracy. Smoothing trace statistics: `{'track_id': 87, 'class_name': 'cone', 'valid_frames': 107, 'contiguous_pairs': 105, 'median_abs_raw_change_m': 0.19049791592692067, 'median_abs_ema_change_m': 0.11605369636784602}`.

The stereo demo is explicitly synthetic rectified known-geometry projection, with actual disparity/depth CSV, plot, stereo image and numeric validation under `results/phase2/demo/stereo/`. No BDD image pair is claimed to be calibrated stereo. Tests cover known depth and nonphysical disparities.

Physical calibration and distance ground-truth validation remain **PENDING by candidate request** because equipment is unavailable. No measured MAE/MAPE is claimed. Assumed-intrinsics/object-height estimates, uncertainty sensitivity intervals and reliability flags remain visible. A printable 20-mm-square board, empty measurement CSV and capture procedure are supplied. Homography, synthetic stereo and smoother traces do not substitute for real distance validation.

## Verification, reproduction and remaining limits

A second CPU-only environment was installed independently from the extracted bundle's pinned requirements, without inherited system/user packages. Its actual imported source is inside the extraction; pip check, all automated tests, selected PT/ONNX/INT8 CPU inference and short video I/O passed. `results/phase2/clean_environment/` contains the environment audit and exact CPU-profile lock; full install and extracted smoke transcripts are retained. This is independent of the CUDA training/benchmark environment. To reproduce from an extracted root, use `bash scripts/verify_clean_environment.sh "$HOME/.venvs/navsight-reproduction" "$PWD"` with a previously nonexistent environment path.

Original 29 tests are retained; new tests cover geometry validation, LK translation/loss, class-gated tracking/EMA, ambiguity, video dimensions, stereo, threshold matching and nested config paths. Exact final test and extracted-ZIP verification records are in the completion report. The WSL environment was created without inherited packages and installed official pinned dependencies. `scripts/phase2_smoke.py` checks source import location, pip consistency, tests, all three inference backends and three-frame video I/O. The portable Colab notebook is supplied and statically validated, but not claimed as Colab-executed.

This remains an educational perception prototype: finite source coverage, incomplete label audit, unknown COCO geographic independence, small-object misses, sign false positives, uncalibrated real distance, illustrative BEV, fragile IoU identities and no safety certification. No autonomous control deployment is claimed. GitHub publication and recruiter email sending remain candidate actions; the repository stays local.
