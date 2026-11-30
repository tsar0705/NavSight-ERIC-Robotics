# Interview preparation — Anantharaman T S

Read the generated technical report and actual artifacts before the interview. Do not quote a planned
experiment as a result. This project used AI-assisted development; inspect and understand every module.

## Two-minute explanation

NavSight is a research perception pipeline for cones, temporary roadwork barriers and stop signs.
It uses a lightweight YOLO11n detector, transfers pretrained COCO features to a three-class task, and
adds pinhole-camera depth estimates to source-coordinate boxes. The BDD100K requirement is met using
ROADWork's additional annotations on BDD100K work-zone images; COCO supplies explicit stop signs.
The data are source-stratified and grouped before splitting, with exact-duplicate checks.

The key engineering distinction is that a bounding box and high detection confidence do not establish
metric distance accuracy. Camera intrinsics and actual object dimensions are needed. Public-image
demonstrations use assumed values and label depth approximate. Synthetic tests verify mathematics,
while physical accuracy remains a candidate measurement task. Deployment formats and reduced precision
are evaluated under matched input conditions, with raw timing evidence and held-out accuracy.
Review results/benchmarks and results/evaluation for the actual executed numbers before presenting them.

## Five-minute walkthrough

1. Explain the assignment and BDD100K taxonomy mismatch; show data/class_mapping.yaml and the manifest.
2. Explain why generic traffic signs cannot be called stop signs; show the explicit COCO category 13.
3. Walk through grouped splitting, deduplication, pretrained transfer learning and validation-based selection.
4. Show one successful and one failed real prediction, then report per-class held-out metrics and small-sample limits.
5. Derive Z = fy H / h, explain source-coordinate restoration and depth versus centre-point range.
6. Show measured optimization/benchmark artifacts and state exactly what the timing includes.
7. Finish with label completeness, source confounding, assumed sizes/intrinsics and physical validation needs.

## Likely questions

1. **Why YOLO?** It supports practical pretrained transfer learning, box prediction and export with one maintained API. Choice does not establish superiority over untested detectors.
2. **Why nano?** It reduces parameter and compute cost for the 6 GB laptop GPU and prospective edge deployment; accuracy still needs measurement on small targets.
3. **Transfer learning?** Initialize learned visual features from a pretrained task, replace/adapt the class head, then optimize on the target labels.
4. **Which weights?** Official Ultralytics yolo11n.pt, initially COCO-pretrained; checksums and the actual derivative are recorded in the model manifest.
5. **How fine-tuned?** See scripts/train.py: AdamW, seed 42, batch 8, 320-pixel inputs, 20-epoch intended run, validation fitness selection and patience 8. Quote actual completed epochs from results.csv.
6. **BDD100K challenge?** Standard detection categories do not directly cover the requested three-class taxonomy. Additional ROADWork annotations solve cone/barrier labeling on real BDD images.
7. **Cone/barrier labels?** ROADWork author release on 368 BDD100K work-zone images, IDs Cone=3, Barricade=6, Barrier=7.
8. **Stop signs?** COCO's explicit stop sign ID 13; generic BDD signs are not relabeled. The subset contains only 75 boxes.
9. **Leakage prevention?** Split source-stratified video/image groups with seed 42 and globally deduplicate SHA256 hashes. Near duplicates/geographical overlap remain a limitation.
10. **Precision/recall?** Precision measures the fraction of predicted positives that are correct; recall measures the fraction of ground-truth positives found, at stated matching and confidence rules.
11. **IoU?** Intersection area divided by union area of prediction and ground-truth boxes.
12. **NMS?** Suppresses highly overlapping lower-confidence predictions according to an IoU threshold, while considering class membership.
13. **mAP50?** Mean per-class area under the precision-recall curve with detections matched at IoU 0.50.
14. **mAP50-95?** AP averaged over IoU thresholds 0.50 to 0.95 in 0.05 increments, then across classes; localization quality matters more.
15. **Distant cones?** Few source pixels, reduced feature resolution and box errors make them difficult. 320-pixel inputs trade recall for speed.
16. **Distance formula?** Similar triangles: h/fy = H/Z, giving Z = fy H/h.
17. **Focal length source?** Defaults are explicitly assumed 800 pixels at 1280x720. FOV/reference methods and chessboard calibration are available; public examples are not physically calibrated.
18. **Calibration?** Estimate intrinsics and lens distortion from known 3D board corners and corresponding image points across varied views.
19. **Depth versus range?** Depth is along the optical axis. Range is the Euclidean distance to the selected reference point; off-axis range exceeds depth.
20. **Unknown object size?** Metric monocular scale is ambiguous. Use measured profiles or report unavailable/approximate rather than imply a universal size.
21. **Occlusion?** A shortened box can overestimate depth. Known occlusion and border truncation produce unreliable status; the detector does not automatically establish occlusion.
22. **Resizing?** Scale fx/fy/cx/cy consistently with image dimensions; the detector restores source boxes before geometry. Cropping requires principal-point adjustment.
23. **Monocular limits?** Unknown scale, orientation, distortion, occlusion and detector box error. There is no physical accuracy claim from synthetic tests.
24. **Validation?** Unit/synthetic projection tests verify arithmetic and invariance. Real MAE/RMSE requires independently measured distances, currently a candidate procedure.
25. **Quantization?** Represent selected weights/activations at reduced precision with calibrated scales, then verify graph structure, runtime and accuracy.
26. **FP32/FP16/INT8?** Floating-point 32-bit, floating-point 16-bit and scaled integer 8-bit representations. An INT8 graph may retain floating-point operations.
27. **Why faster?** Less bandwidth/storage and optimized low-precision kernels can help; dispatch overhead and unsupported operators can negate benefits.
28. **Why accuracy loss?** Rounding, clipping and calibration distribution mismatch perturb features and scores, especially for small/rare objects.
29. **Why ONNX?** A portable computational graph supports an alternative CPU runtime and parity checks against the trained PyTorch model.
30. **Why OpenVINO?** It is an optional Intel deployment route. Do not say it was used unless an executed OpenVINO artifact exists; the core alternative is ONNX Runtime.
31. **FPS measurement?** Frames divided by total timed seconds after warm-up, with identical decoded inputs and separate backend/predict/E2E timing scopes.
32. **Warm-up?** Exclude initialization, allocation, kernel selection and other transient work from steady-state latency.
33. **GPU timing?** Synchronize before and after each measured operation; otherwise asynchronous dispatch can look artificially fast.
34. **P95 latency?** 95% of observed timed samples are no slower than that value; useful for tail behavior but not a real-time guarantee.
35. **Accuracy-speed trade-off?** Compare both held-out AP and measured latency, along with memory/model size and rare-class regressions.
36. **Homography?** A projective 3x3 mapping between views of the same plane. Not a validated full 3D scene transformation.
37. **Bird's-eye use?** Map calibrated ground-contact points into a planar layout; elevated sign faces violate the ground-plane assumption.
38. **Optical flow?** Apparent image-point motion between frames. It is optional and should be described as unimplemented unless actual code/evidence is present.
39. **Camera motion?** It contributes flow even for stationary cones. Flow alone does not establish independent physical object velocity.
40. **Epipolar geometry?** Constrains a corresponding image point to an epipolar line based on relative camera pose; E uses normalized coordinates and F uses pixels.
41. **Stereo depth?** Rectified xL=fX/Z and xR=f(X-B)/Z yield d=fB/Z and Z=fB/d. B is metres and f/d are pixels.
42. **Temporal smoothing?** It can reduce per-track depth jitter with EMA; this is future work unless an actual tracker/smoother was implemented and tested.
43. **Smoothing limits?** Adds response lag, can hide rapid changes and must not retain stale estimates or mix unrelated tracks.
44. **ROS 2?** Wrap frame processing in a node, publish timestamped boxes/depth/status with camera_info and frame IDs; no autonomous control is implemented here.
45. **Jetson?** Reproduce on-device, validate TensorRT/FP16/INT8 compatibility and accuracy, benchmark thermals/power; desktop FPS is not Jetson FPS.
46. **Raspberry Pi?** Start with ONNX/OpenVINO only where supported, lower resolution and measure CPU performance. No Pi performance is inferred from this laptop.
47. **Poor lighting?** Noise, low contrast and motion blur can increase misses and box error; both detection and depth degrade. Night coverage is limited.
48. **Factory robot improvements?** Collect calibrated factory scenes, measure target sizes, add depth sensing, evaluate temporal consistency and integrate independent safety systems.
49. **Actual optimization result?** Read results/benchmarks/comparison.json and the technical report. Quote only configurations that actually completed, including regressions.
50. **More time?** Complete the cross-source label audit, collect more stop signs/negative scenes, validate physical distances, and benchmark on the actual edge target.
