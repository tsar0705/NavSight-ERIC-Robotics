# Earlier source smoke evidence

These logs preserve the initial source smoke in the CUDA training environment, before the final odd-width video regression case was added. The current 53-test source results are in `../tests_wsl.txt` and `../tests_windows.txt`.

[Latest extracted-source verification](../extracted_smoke/verification.json) uses the separately installed CPU-only environment and includes all 53 tests plus actual PT/ONNX/INT8 and video checks. Exact final ZIP verification is recorded adjacent to the delivered archive in `results/phase2/archive_verification.json`; it is kept outside the ZIP to avoid a recursive archive hash.
