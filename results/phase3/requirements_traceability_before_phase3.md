# Phase 2 requirements traceability

| Requirement | Status | Evidence / limitation |
|---|---|---|
| Optional pruning / OpenVINO | OPTIONAL NOT IMPLEMENTED | No pruned-model or OpenVINO execution claim; measured PT/ONNX/INT8/GPUFP16 routes supplied |
| Baseline preservation | PASS | results/baseline_v1/snapshot_manifest.json; baseline-v1-verified tag; unchanged original ZIP |
| Initial artifact audit | PASS | docs/phase2_initial_audit.md |
| Safe GPU resolution | PASS | results/phase2/gpu/wsl_system_info.json; actual CUDA/training/inference; native Windows remains blocked |
| Portable Colab fallback | PARTIAL | notebooks/NavSight_GPU_Training_and_Benchmarking.ipynb; code cells statically checked, not Colab-executed |
| Versioned data expansion | PASS | 2125 total images; 1655 train, 245 validation, 180 new test, 45 historical; manifest_v2.json |
| Annotation/negative quality | PARTIAL | 5 reviewed train/val corrections, 30 negative crops; full new-image completeness not established |
| Leakage and test protection | PASS | integrity_audit.json; exact hashes, source groups, GPS buffers; COCO geography limitation documented |
| Controlled model progression | PASS | B/C 30 epochs each; D configured40 with early stopping; inference-only640 ablation; actual experiment.json files |
| Validation-only selection | PASS | results/phase2/selection.json, sealed before test; common AP50-95 + 0.15 macro recall |
| Validation confidence sweep | PASS | results/phase2/operating_points/selected_val; fixed test thresholds; AP separate |
| Small-object analysis | PASS | Source/effective-model <16,16–31,32–63,64+ fixed0.25 recall; model_improvement_report.md |
| Physical camera/depth validation | PARTIAL | Candidate requested pending; real measurements0; procedure, board, emptyCSV prepared |
| Homography | PASS | src/navsight/homography.py; tests and actual video; qualitative nonmetric BEV |
| Sparse cone optical flow | PASS | src/navsight/optical_flow.py; known-motion tests and actual LK vector records; pixels/frame |
| Epipolar/stereo exercise | PASS | results/phase2/demo/stereo; explicitly synthetic known-geometry demonstration, not real stereo validation |
| Tracking and per-object EMA | PASS | Class-gated IoU, expiration, ambiguity, invalid/gap resets; video raw/EMA trace; ID-switch limitations |
| ONNX parity | PASS | results/phase2/export/parity.json; eight real validation inputs |
| INT8 calibration/verification | PASS | Train-only128 images with hashes; QDQ graph/weights and actual CPU integer-kernel profiling |
| CPU/GPU benchmark | PASS | results/phase2/benchmarks/matched_wsl.json; rotated synchronized FP32/FP16/PT/ONNX/INT8 suite |
| Feature demonstration | PASS | results/phase2/demo/boston_extras; decoded frame/JSON agreement; uniform-time frames retain failures |
| Automated tests | PASS | 53 passed in 21.11s; original29 retained; Windows and isolated WSL |
| Fresh isolated environment | PASS | WSL env created without system/user packages; official pinned dependencies; pip check and three-backend smoke |
| Extracted submission smoke | PASS | results/phase2/extracted_smoke/verification.json |
| Final ZIP | PASS | NavSight_ERIC_Robotics_Final_Submission.zip; adjacent archive_verification.json records final CRC/hash/smoke |
| Licensing/publication preparation | PARTIAL | Notices and contact approved; repository remains local until separate publication authorization |
