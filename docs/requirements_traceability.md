# Original assignment traceability

Authority: §2 of the original supplied NavSight attachment quotes the ERIC Robotics assignment. No separate company README was available among this chat's files; authenticity of the quotation is not independently established. Phase2 implementation wishes do not convert optional company extras or physical validation into mandatory company requirements.

| Scope | Requirement | Result | Exact evidence / qualification |
|---|---|---|---|
| Mandatory | Detect cones, barriers, stop signs | PASS | src/navsight/detector.py; results/phase2/evaluation/selected_strict102/metrics.json; results/phase3/reviewer_examples.json |
| Mandatory | BDD100K contribution; supplementary data allowed | PASS | 368 BDD-derived ROADWork images; results/phase2/dataset/manifest_v2.json; full BDD100K not used |
| Mandatory | Pretrained model fine-tuning | PASS | results/training/finetune/experiment.json; results/phase2/training/{b_highres_frozen,c_highres_unfrozen,d_expanded}/experiment.json |
| Mandatory | Clean modular implementation | PASS | src/navsight/; main.py; 53 tests; corrected .github/workflows/ci.yml |
| Mandatory | Geometric distance estimation | PASS with limitation | src/navsight/distance_estimator.py; unit tests; camera-relative assumed geometry, physical error unmeasured |
| Mandatory | Distance annotations | PASS | docs/assets/{cone,barrier,stop_sign}.jpg; inference JSON; unreliable boxes labeled |
| Mandatory | Edge optimization: one or more of quantization/pruning/lightweight backbone | PASS | YOLO11n; FP32 ONNX + mixed INT8; results/phase2/export/quantization.json and int8_profile_summary.json; pruning not required |
| Mandatory | CPU/GPU FPS and before/after optimization | PASS | results/phase2/benchmarks/matched_wsl.json; matched backend AP; integer kernels genuinely executed |
| Mandatory | Candidate name and contact in README | PASS | Anantharaman T S; tsar0705; anantharaaman.ts@gmail.com; 8778921236; approval already recorded |
| Mandatory | Personal GitHub submission accessible/executable | PENDING | Target is public but empty; authentication tsar0705 verified; explicit publication authorization pending |
| Optional company extra credit | Epipolar geometry/disparity derivation | PASS | docs/geometry.md; scripts/demo_stereo_geometry.py; synthetic essential/F matrices and epipolar residual |
| Optional company extra credit | Homography/BEV | PASS | src/navsight/homography.py; results/demo/homography/qualitative_birdseye.jpg; nonmetric warning |
| Optional company extra credit | Optical flow | PASS | src/navsight/optical_flow.py; real video 11262 accepted LK vectors across336 frames; apparent motion only |
| Additional requested development | Tracking and EMA | PASS with limitation | src/navsight/tracking.py; temporal_filter.py; real raw/EMA trace; fragmentation/lag remain |
| Additional validation; not mandatory in quoted company scope | Physical distance ground truth | PENDING by candidate request | Zero real measurements; printable board/procedure; not a mandatory failure |
