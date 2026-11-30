# Execution progress and remaining work

- [x] Read authoritative pasted specification; initial workspace empty, no separate original assignment supplied.
- [x] Audit Windows 11 / i5-13450HX / 10 physical cores / 16 logical cores / 16 GB RAM / visible RTX 3050 6 GB.
- [x] Establish working Python 3.14 CPU environment; preserve application-control protections.
- [x] Acquire CRC-checked BDD100K/ROADWork images and verified-checksum COCO stop annotations; acquire 69 stop images.
- [x] Independently rerun bounded BDD acquisition: all 411 image hashes and annotations match.
- [x] Prepare source-stratified grouped 327/65/45 split; all three classes present; no invalid labels or exact duplicates.
- [x] Run dHash near-duplicate scan; no candidates at Hamming <=5. Full target-label completeness remains a human audit.
- [x] Run one-epoch smoke training, then 20 CPU fine-tuning epochs (320 pixels, batch 8, freeze 10), 498.22 seconds.
- [x] Evaluate held-out 45 images; standardize square letterboxing for all backend comparisons; preserve initial metrics.
- [x] Implement/test pinhole height/width/combined geometry, range, status and sensitivity; execute 32 synthetic cases.
- [x] Execute synthetic multi-view OpenCV chessboard calibration test; physical calibration remains unmeasured.
- [x] Export/load ONNX and pass raw tensor parity; execute actual PyTorch/ONNX model tests.
- [x] Quantize with 96 training images; inspect QDQ/INT8 graph and profile actual integer CPU kernels.
- [x] Evaluate quantized held-out accuracy and benchmark all three CPU backends; retain standalone timing drift and final rotated-order suite.
- [x] Save genuine attributed predictions including a stop-sign miss; decode the 451-frame, 15.03-second real video output and check JSONL.
- [x] Run final automated tests: 29 passed, zero failures/skips. Ruff formatting/lint and pip check pass.
- [x] Confirm candidate contacts and approval for public contact inclusion.
- [x] Write README, technical report, geometry/provenance/optimization/evaluation docs and 50-question interview guide.
- [x] Complete clean local Git-checkout/new CPU environment test: locked install, both backend inferences and 29 tests pass; full fresh-machine isolation is not claimed.
- [x] Complete final artifact verification (zero automatic failures), source ZIP CRC/model-hash checks and final A–K completion report.

## Commands and debugging evidence

Actual executed commands and outputs are preserved in results/*console.log, test_report.txt, system_info.json,
training/{smoke,finetune}/, dataset/, evaluation/ and benchmarks/. Core reproduction commands are in README
and docs/reproducibility.md. All runs occurred at their actual time; no commits or experiments were backdated.

- Python launcher 3.10/3.12 entries were stale. Downloaded Python 3.11 was blocked (4551); use existing 3.14.
- CUDA PyTorch 2.10+cu128 installed but import failed (4551, shm.dll/dependency); CPU fallback works. No GPU numbers invented.
- Exploratory reads of a still-downloading ZIP failed as incomplete. Recover complete BDD members using the central directory and CRC, then verify an independent bounded re-download. Do not call the partial archive complete.
- COCO HTTPS original endpoint failed certificate-hostname validation, alternate S3 endpoint returned 403, and bulk HTTP download was slow. No TLS/auth controls were bypassed; use the public mirror with the original annotation SHA256.
- Dependency audit found an explicitly excluded OpenCV build; pin/install 4.13.0.92 and verify pip check.
- Initial default rectangular PyTorch validation differed from static ONNX preprocessing. Preserve initial metrics; final runs explicitly use rect=False.
- Deprecated half=False API emitted warnings; migrate precision options to quantize and retain the preliminary benchmark separately.
- Standalone timing drift motivated final rotating-order, common-process, passive-wait benchmarking; report regressions as well as improvements.
- Visual QA found label/header and adjacent-box overlap; render all boxes before collision-aware labels, reserve header/footer space, and regenerate real inference outputs.

## Remaining blockers / candidate work

CUDA execution: blocked by application control; Colab workflow prepared but not executed. Physical distance
accuracy, webcam and actual edge-device performance: unmeasured. Dataset cross-vocabulary completeness and
poor small-object recall: require candidate review/improvement. GitHub CLI/authentication/publication is not
verified; exact publishing instructions are supplied. Public repository visibility requires the final
confirmation requested by the original specification. No recruiter email has been sent.
