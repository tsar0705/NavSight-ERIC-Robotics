# Requirements traceability

Status reflects executed evidence, not the existence of source files alone. Metrics are from a small
prototype dataset; PASS does not imply field reliability or certification.

| Requirement | Implementation | Verification / evidence | Status |
|---|---|---|---|
| Environment audit | scripts/audit_environment.py | results/system_info.json; actual CPU runtime and failed CUDA import recorded | PASS |
| Genuine BDD100K contribution | download_datasets.py; prepare_dataset.py | manifest: 276 training BDD images; fresh reacquisition matches all 411 image hashes | PASS |
| Three-class mapping/data | data/class_mapping.yaml; navsight/dataset.py | validated real Cone/Barrier/Barricade/COCO stop-sign boxes; all classes in every split | PASS |
| Complete target annotations | Dataset strategy | Source vocabularies differ; full cross-vocabulary human audit outstanding | PARTIAL |
| No leakage | Grouped split; SHA256 and dHash checks | No exact duplicates or dHash <=5 candidates; geographical overlap not ruled out | PARTIAL |
| Actual transfer learning | scripts/train.py | 20 completed CPU epochs; results.csv, experiment.json, modified checkpoint SHA256 | PASS |
| Cone detection | navsight/detector.py | Real held-out detections in results/predictions/bdd_cone; low cone recall explicitly reported | PASS |
| Barrier detection | navsight/detector.py | Real held-out result in results/predictions/bdd_barrier | PASS |
| Stop-sign detection | navsight/detector.py | Explicit class with real attributed sample predictions; one sample miss retained | PASS |
| Held-out evaluation | scripts/evaluate.py | Same 45-image test split, square letterbox, per-class CSV/confusion matrices | PASS |
| Geometry-based distance | distance_estimator.py | Unit tests; 32 deterministic synthetic cases; resized coordinate invariance | PASS |
| Distance annotation | visualization.py; pipeline.py | Actual model predictions with approximate depth/status; source-matched intrinsics scaling | PASS |
| Camera calibration workflow | calibration.py; calibrate_camera.py | Synthetic rendered multi-view chessboard test executes OpenCV workflow | PASS |
| Physical distance accuracy | Candidate capture/CSV workflow | No measured physical camera/object distances supplied | NOT TESTED |
| Image and structured output | main.py; pipeline.py | Real sample JPG + JSON with finite values, status, depth and range | PASS |
| Video inference | demo.py; pipeline.py | Actual 451-frame Boston clip; MP4 and per-frame JSONL | PASS |
| Webcam input | main.py; pipeline.py | Implemented elapsed capture timestamp / cleanup; no physical camera session executed | NOT TESTED |
| ONNX export/inference | export_model.py; Detector | Actual model integration tests, raw tensor parity, held-out evaluation | PASS |
| INT8 optimization | quantize_model.py | Training-only 96-image calibration; QDQ graph/INT8 initializer counts; executed integer CPU kernels | PASS |
| CPU FPS | benchmark.py | Matched four-thread batch-one input; 20 warm-up, 3x100 measured samples per scope | PASS |
| GPU FPS / FP16 | CUDA execution attempt | Windows application control blocked CUDA PyTorch (4551); no invented GPU numbers | BLOCKED |
| Before/after accuracy and speed | summarize_results.py | comparison.json, raw sample distributions and held-out metrics | PASS |
| Automated tests | tests/ | Real model integration and synthetic/unit test logs; final results/test_report.txt | PASS |
| Clean-checkout reproduction | Documented review run | Separate source checkout/artifact inference; fresh-machine dependency isolation is not established | PARTIAL |
| Candidate full name/contact | README; candidate_confirmation.md | Candidate explicitly confirmed name, username, email and phone; public contact inclusion approved | PASS |
| Homography demo | Deferred | No actual transform demo claimed | OPTIONAL NOT IMPLEMENTED |
| Optical flow/tracking/smoothing | Deferred | No actual tracker/flow output claimed | OPTIONAL NOT IMPLEMENTED |
| Epipolar geometry | docs/geometry.md | Stereo derivation documented; no stereo execution | PARTIAL |
| GitHub-ready local repository | Git, ignore rules, notices, package | Source, model manifest, clean archive and verification evidence | PASS |
| Personal GitHub upload | Candidate publication workflow | No remote push/release verified; requested final publication confirmation remains | BLOCKED |
| Recruiter submission | docs/submission_email.txt | Draft only; never sent automatically | NOT TESTED |

The original assignment requires GitHub upload. Therefore the final submission verdict remains
**NOT READY — MANDATORY REQUIREMENTS REMAIN INCOMPLETE** until publication is authorized/completed and
its reviewer-accessible artifacts are verified. Low small-object recall and label quality also warrant
candidate review before presenting this as the finished assessment.
