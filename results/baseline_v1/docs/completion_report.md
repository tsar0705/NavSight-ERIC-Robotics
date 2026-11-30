# Final completion report — NavSight

Candidate: Anantharaman T S. Local implementation and experiments completed 30 November 2026 IST.

## A. Executive summary

Built a modular three-class YOLO11n perception pipeline with actual transfer learning, geometry-based depth/range, calibration, image/video/webcam support, structured JSON, ONNX deployment, static INT8 quantization, measured CPU comparison and automated verification. It is a research prototype; small-object recall is weak, physical distance accuracy is unvalidated, and GitHub publication is pending.

## B. Dataset summary

Genuine BDD100K contribution: 368 images with ROADWork Cone/Barrier/Barricade annotations, including 276 training images. Supplement: 69 COCO explicit stop-sign images. Total 437 images / 1,212 target boxes. All 411 acquired BDD images passed CRC and an independent re-download hash comparison; 43 without target source labels were excluded.

- train: 327 images; cone 318, barrier 522, stop sign 57 boxes.
- val: 65 images; cone 71, barrier 112, stop sign 10 boxes.
- test: 45 images; cone 51, barrier 63, stop sign 8 boxes.

Exact duplicate, label-bound and image checks passed; dHash <=5 produced no candidates. Cross-vocabulary label completeness and geographical independence are not established. Source/class confounding and eight stop-sign test boxes limit generalization.

## C. Training summary

Official COCO-pretrained YOLO11n; CPU PyTorch 2.10.0+cpu. One smoke epoch, then 20 substantive epochs, 320 pixels, batch eight, freeze first ten layers, AdamW, seed 42. Substantive duration 498.22 seconds (8.30 minutes). Best validation-fitness checkpoint: models/best.pt. No untouched-pretrained three-class baseline is fabricated because COCO lacks cone/barrier classes.

## D. Actual detection results

Held-out 45-image test, common square letterbox: precision **0.7771**, recall **0.3755**, macro-P/R harmonic F1 **0.5063**, mAP50 **0.4417**, mAP50–95 **0.2987**. P/R use the evaluated split’s smoothed mean-F1 operating point; fixed-confidence error analysis is separate.

- cone: P 0.7496; R 0.1762; AP50 0.2172; AP50–95 0.0817.
- barrier: P 0.8254; R 0.4504; AP50 0.5180; AP50–95 0.3349.
- stop_sign: P 0.7562; R 0.5000; AP50 0.5898; AP50–95 0.4795.

At confidence .25 / IoU .5: TP 45, FP 24, FN 77; all 27 source boxes under 32 pixels high were missed. The video also retains a pedestrian-warning-sign false positive. Failure examples and raw predictions are preserved.

## E. Actual distance validation

Default camera intrinsics and object sizes are explicitly assumed. Height/width pinhole geometry, source-coordinate scaling, selected-point range, invalid inputs and sensitivity envelopes are implemented. Thirty-two deterministic synthetic projection cases and synthetic multi-view OpenCV chessboard calibration passed. These verify arithmetic/workflow only. Physical calibration and real-world distance MAE/RMSE/MAPE are **not measured**; a capture procedure and CSV evaluation template are supplied.

## F. Actual optimization results

- pytorch_cpu (FP32): 5.46 MB; predict 12.74 FPS, mean 78.49 ms, P95 104.34 ms; E2E 13.18 FPS; test mAP50–95 0.29868.
- onnx_cpu (FP32): 10.50 MB; predict 27.98 FPS, mean 35.75 ms, P95 42.92 ms; E2E 27.05 FPS; test mAP50–95 0.29868.
- int8_cpu (mixed INT8 QDQ): 3.04 MB; predict 25.95 FPS, mean 38.54 ms, P95 63.71 ms; E2E 23.38 FPS; test mAP50–95 0.29850.

ONNX FP32 is the measured CPU recommendation. INT8 is 71.02% smaller than ONNX FP32 but achieved 0.927x its predict throughput (slower), with -0.018 mAP percentage points. QDQ/INT8 graph structure and actual integer CPU kernel execution were verified. Calibration uses 96 training images only.

Timing: common-process rotated trials, four intra-op threads, passive waits, 20 warm-up calls per trial, 3x100 samples per scope. Inputs are identical and loaded before timing. Backend-forward, predict and full geometry/annotation timings are separate. Earlier drifting standalone results remain available; these are desktop observations, not target-edge guarantees.

GPU FPS / FP16: **unmeasured**. RTX 3050 6 GB is visible, but Windows application control blocked CUDA PyTorch import (4551, shm.dll/dependency). Protections were preserved.

## G. Testing and reproduction

Final suite: **29 tests, 29 passed, 0 failed, 0 skipped**, including actual PyTorch/ONNX inference. Ruff lint/format and pip dependency checks passed. Artifact verifier reports zero automatic failures; manual/unavailable checks remain explicit. Video output decodes 451 frames (15.03 s), matching 451 finite JSON records.

Clean local Git checkout: PASS; locked dependencies/package install, both sample backends, dependency check and all 29 tests passed. New venv reused trusted preinstalled CPU PyTorch via system-site-packages, so full fresh-machine isolation and remote GitHub cloning remain unverified. Tested source commit: 974184c783dbf16daf713e20ad78848477c623f8.

## H. Extra credit status

- Ground-plane ray intersection: implemented and unit tested; not CLI enabled or physically validated.
- Stereo/epipolar geometry: mathematical derivation documented; no actual stereo experiment.
- Homography, optical flow, tracking/temporal smoothing, ROS 2 and Docker: optional, not implemented/executed.

## I. Exact deliverable paths

- [Project folder](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics)
- [README](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/README.md)
- [Technical report](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/docs/technical_report.md)
- [Fine-tuned weights](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/models/best.pt)
- [ONNX FP32](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/models/best.onnx)
- [ONNX INT8](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/models/navsight_int8.onnx)
- [Model manifest](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/models/model_manifest.json)
- [Actual demo video](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/results/demo/boston/prediction.mp4)
- [Benchmarks](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/results/benchmarks/comparison.json)
- [Test report](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/results/test_report.txt)
- [Verification report](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/results/submission_verification.json)
- [Source/model ZIP](C:/Users/Dell/Downloads/NavSight-ERIC-Robotics/NavSight_ERIC_Robotics_Submission.zip)

## J. Outstanding candidate actions

- Review annotation completeness, weak small-object recall and qualitative failure cases; improve data/model if assessment expectations demand stronger accuracy.
- Check assessment rules on AI assistance and understand/defend the implementation.
- Physically calibrate/measure objects and collect known distances before claiming real metric accuracy.
- Run GPU/actual-edge experiments in an allowed environment if needed; the Colab notebook is prepared, unexecuted.
- Authorize/complete GitHub publication and verify repository/model-release accessibility. Contact details and public contact inclusion are already confirmed.
- Insert the verified repository URL in docs/submission_email.txt and personally send the submission; no email was sent.

## K. Final verdict

**NOT READY — MANDATORY REQUIREMENTS REMAIN INCOMPLETE**

The local technical deliverables and measured evidence are available for review, but the assignment’s required personal GitHub upload has not been completed/verified. Label quality and low small-object recall also need candidate review. No publication, GPU performance, physical distance accuracy or safety certification is fabricated.
