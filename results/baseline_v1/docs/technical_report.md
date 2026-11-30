# NavSight technical report

Candidate: **Anantharaman T S**. This is an AI-assisted engineering prototype; candidate review and understanding are required.

## Scope and actual execution

NavSight detects cones, temporary physical roadwork barriers/barricades and stop-sign faces, then
estimates optical-axis depth from source-coordinate boxes. It saves readable annotations and structured
JSON/JSONL for images, video and webcam inputs. This report is generated from local experiment artifacts.
It does not imply safety certification, deployment on a robot or measured physical distance accuracy.

## Dataset research and preparation

BDD100K standard detection categories include generic traffic signs, not the three requested labels.
ROADWork's author-hosted annotated discovered subset provides genuine BDD100K road scenes with additional
Cone, Barrier and Barricade annotations. Of 411 acquired images, 368 annotated positives are used. COCO
2017 validation supplies 69 explicit stop-sign images. The overall local dataset has 437 images and
1,212 target boxes. Mapping and licensing are in data/class_mapping.yaml and data/sources.yaml.

- train: 327 images; cone 318, barrier 522, stop sign 57 boxes.
- val: 65 images; cone 71, barrier 112, stop sign 10 boxes.
- test: 45 images; cone 51, barrier 63, stop sign 8 boxes.

Splitting is source-stratified by independent video/image groups, seeded 42, approximately 75/15/10.
SHA256 deduplication precedes splitting. Source images and normalized labels are validated for corruption,
missing files, class IDs and bounds. A difference-hash scan found no near-duplicate candidates at <=5 bits.
The BDD bounded downloader was independently re-executed; all 411 image hashes and annotation content matched.
No unreviewed source image was introduced as a verified negative-only sample.

Source vocabulary differs: stop signs may be unlabeled in BDD/ROADWork and cones/barriers in COCO. The
candidate must review completeness. Class/source confounding, few stop signs and possible geographical
overlap limit conclusions. COCO's pretrained distribution is not a novel external benchmark. We do not
report the results as official COCO or full BDD100K scores.

## Model selection and transfer learning

Official Ultralytics YOLO11n weights (COCO) were used, downloaded from the v8.4.0 assets release.
The loaded unfused three-class checkpoint has 2,605,369 parameters (model manifest); 493/499 tensors transfer.
The construction log reports 2,590,425 before transfer. This pinned Ultralytics loader retains the source
classification-branch hidden width to transfer its features, which explains the changed loaded count.
The nano architecture was selected to reduce compute/storage and support ONNX export. No accuracy
superiority over larger models is claimed. The untouched COCO model lacks cone/barrier classes, so a direct three-class pretrained accuracy baseline is unavailable; no unsupported metrics are fabricated. The deployment baseline is the actual fine-tuned checkpoint. Upstream Ultralytics/derived-weight licensing is AGPL-3.0;
dataset rights are separate, including BDD research/not-for-profit restrictions.

After a one-epoch CPU smoke run, the substantive run completed **20 epochs**, with 320-pixel input,
batch 8, first ten layers frozen, AdamW lr0=.001, seed 42, workers 0, patience 8, mosaic .5 (disabled
for the last five epochs), mild rotation/translation and horizontal flipping. Physical aspect ratios
are restored before geometry. Training duration: **498.2195983999409 seconds**.
The best validation-fitness checkpoint is copied to models/best.pt. The test split does not select the model.
Actual arguments, CSV, checkpoint checksum and dataset-manifest hash are preserved with the experiment.

The machine has an Intel i5-13450HX, 16 GB RAM and visible RTX 3050 Laptop 6 GB. CUDA PyTorch import
failed under Windows application control (4551, shm.dll or dependency). Protections remained enabled.
Actual training is CPU; GPU results are unmeasured. A Colab notebook is prepared, not executed.

## Held-out detection evaluation

precision=0.7771; recall=0.3755; f1=0.5063; map50=0.4417; map50_95=0.2987

- cone: precision 0.7496, recall 0.1762, AP50 0.2172, AP50â€“95 0.0817.
- barrier: precision 0.8254, recall 0.4504, AP50 0.5180, AP50â€“95 0.3349.
- stop_sign: precision 0.7562, recall 0.5000, AP50 0.5898, AP50â€“95 0.4795.


Ultralytics P/R use the evaluated split's smoothed mean-F1 operating point; the displayed F1 is the harmonic mean of
macro precision and recall, not a separately maximized global F1. AP is evaluated on 45 held-out images.
Only eight stop-sign test instances limit that estimate's reliability. Curves/confusion matrices are
real evaluation outputs. scripts/analyze_errors.py separately counts TP/FP/FN at confidence .25, IoU .5,
with descending-confidence greedy same-class matching; it preserves deterministic BDD failure examples.
Small-object counts use original box height <32 px and are not called COCO AP-small.

## Geometry and calibration

Similar triangles yield Z=fy*H/h for height and Z=fx*W/w for width. Intrinsics are pixels, object
dimensions metres, and output Z metres. Ultralytics restores boxes to original image coordinates;
NavSight scales fx/fy/cx/cy to the original source dimensions. Explicit unit tests verify resize invariance.
Camera-frame centre-point coordinates X=(u-cx)Z/fx and Y=(v-cy)Z/fy give range sqrt(XÂ²+YÂ²+ZÂ²).
Depth and range are distinct. Optional combined estimates flag inconsistent dimensions/pose.

Default intrinsics and class sizes are assumed demonstration values, not measurements for the many
public-data cameras. Outputs carry approximate/unreliable/unavailable status and assumption warnings.
Tiny, invalid, out-of-bounds and implausible boxes are rejected; border truncation and known occlusion
are flagged. Occlusion/pose are not automatically inferred from detector confidence. Size/focal
sensitivity intervals are assumption envelopes, not statistical confidence intervals.

OpenCV chessboard calibration detects/subpixel-refines corners, estimates intrinsics and distortion,
and saves reprojection error. A synthetic multi-view checkerboard test executed this workflow and
recovered the supplied intrinsics within its test tolerance. Physical camera calibration was not run.
The 32 deterministic synthetic projection cases have only floating-point arithmetic residuals; their
MAE/RMSE are not physical distance errors. Candidate capture instructions and CSV evaluation are provided.
No real-world distance MAE/RMSE is reported without measured ground truth.

## Optimization and fair timing

| Configuration | Precision | MB | Test mAP50â€“95 | Predict FPS | E2E FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| pytorch_cpu | FP32 | 5.46 | 0.2987 | 12.74 | 13.18 | 104.34 |
| onnx_cpu | FP32 | 10.50 | 0.2987 | 27.98 | 27.05 | 42.92 |
| int8_cpu | mixed INT8 QDQ | 3.04 | 0.2985 | 25.95 | 23.38 | 63.71 |


- onnx_cpu: 2.196x predict speedup; 54.46% latency reduction; -92.40% artifact-size reduction; +0.00 mAP percentage points.
- int8_cpu: 2.037x predict speedup; 50.90% latency reduction; 44.23% artifact-size reduction; -0.02 mAP percentage points.

INT8 versus ONNX FP32: 0.927x predict throughput, 71.02% smaller artifact, -0.018 mAP50â€“95 percentage points. ONNX FP32 is the measured CPU recommendation; INT8 is a storage option and was slower in the final suite.

The final CPU suite rotates model order across trials in a common process and disables inactive thread spinning. It uses matched in-memory inputs, batch one, 320 square resolution,
confidence .25, IoU .7, four intra-op CPU threads, 20 warm-up calls and three trials of 100 samples.
Earlier standalone runs are preserved under results/benchmarks/standalone_previous and showed timing drift; they are excluded from the primary comparison but are not hidden. The deprecated-precision preliminary pass is also retained. Predict latency includes preprocessing, model forward, NMS and output transfer; full E2E adds geometry
and annotation. Backend-forward timing uses preprocessed real tensors, with disk/model initialization
excluded. GPU code synchronizes timing when used, but no GPU timing was executed locally.
Raw samples permit independent recomputation of throughput, mean, median and P95. Artifact sizes are
not runtime RAM, especially because the PyTorch checkpoint stores half-precision weights while inference
is FP32. Desktop/background scheduling introduces variability; no target-edge FPS is extrapolated.

FP32 ONNX uses opset 17 and matching preprocessing/postprocessing. Tensor parity is checked on a real
held-out input. INT8, if executed, uses ORT static QDQ with training-only calibration, verifies graph
operators and INT8 initializers, and is evaluated on the same held-out split. Runtime profiling observed integer CPU operator execution. Regressions are retained.
See docs/optimization.md and raw results for successful/failed configurations. OpenVINO and pruning
are unexecuted optional routes, not claimed achievements.

## Software, tests and reproducibility

The package separates detection, geometry, calibration, visualization, input/output, data conversion
and experiment scripts. The CLI rejects missing models and wrong class mappings, releases video/camera
resources in finally blocks, and supports headless operation. JSON uses finite values and null for
unavailable distances; video timestamps use media time and webcam timestamps use elapsed capture time.
An actual roadwork clip is inferred; source attribution is in data/samples/README.md. No fake screenshots
or detector outputs are generated. Only individually checked CC BY stop photos are bundled as examples;
ND-licensed raw/mosaic imagery is excluded from distribution.

Tests cover arithmetic, invalid inputs, camera scaling, width/combined estimation, reference calibration,
ground-ray intersection, synthetic chessboard calibration, conversion, leakage, structured output and
real backend inference when models are available. Final counts are in results/test_report.txt and JUnit XML.
Ruff formatting/lint and dependency checks are recorded. See docs/reproducibility.md for commands and the
clean-checkout outcome. Model SHA256 and provenance are in models/model_manifest.json. No remote hosted
checkpoint is invented; weights accompany the local submission archive.

## Extra credit, limits and remaining actions

Stereo disparity-depth and epipolar constraints are derived in docs/geometry.md; no real stereo data
are claimed. Ground-plane ray intersection is unit tested but not CLI enabled or physically validated.
Homography demonstrations, optical flow, tracking and temporal smoothing are deferred. No optional
feature is claimed merely because a possible interface was discussed.

Main limits: small/source-confounded data, missing cross-vocabulary labels, sparse stop signs, no
negative-only scenes, assumed geometry, no physical distance experiment, blocked CUDA and untested
actual edge hardware. See docs/limitations.md. Improve annotations/data before enlarging the model;
then physically calibrate, collect measured-distance scenes and benchmark on the intended device.

Contact details were confirmed in chat: Anantharaman T S; tsar0705; anantharaaman.ts@gmail.com;
8778921236. Public contact inclusion was approved. GitHub publication still needs the requested final
confirmation, remote upload and release-artifact verification; no recruiter email was sent.

Final submission verdict: **NOT READY â€” MANDATORY REQUIREMENTS REMAIN INCOMPLETE**, because the required GitHub upload is not yet completed
and the candidate annotation/assessment review remains outstanding. Local technical results above are
independent of that publication status. See docs/requirements_traceability.md.

## References

- BDD100K: https://bdd-data.berkeley.edu/ and https://github.com/bdd100k/bdd100k
- ROADWork, Ghosh et al., ICCV 2025: https://www.cs.cmu.edu/~roadwork/ and https://github.com/anuragxel/roadwork-dataset
- COCO, Lin et al., ECCV 2014: https://cocodataset.org/
- YOLO train/export: https://docs.ultralytics.com/modes/train/ and https://docs.ultralytics.com/modes/export/
- PyTorch install: https://pytorch.org/get-started/locally/
- OpenCV calibration: https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html
- ORT quantization: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
