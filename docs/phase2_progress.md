# Phase 2 execution ledger

- [x] Read full Phase 2 request; inspect actual baseline artifacts.
- [x] Preserve baseline results/models/ZIP and tag; use a separate branch.
- [x] Correct historical metric/protocol interpretation in the initial audit.
- [x] Verify existing WSL2 distro and Linux-side NVIDIA device visibility.
- [x] Verify isolated CUDA computation, training and inference.
- [x] Version/expand/correct data while protecting the historical test set.
- [x] Train controlled higher-resolution/unfrozen candidates; select on validation.
- [x] Implement and execute homography, optical flow, stereo and tracking/EMA.
- [x] Select validation operating point and analyze object-size groups.
- [x] Export/quantize/evaluate and benchmark selected model on matching hardware.
- [x] Execute expanded tests, isolated reproduction and extracted-ZIP smoke tests.
- [x] Update reports/traceability/demo and final source/model archive.

All newer artifacts belong under `results/phase2/`, `models/phase2/` and versioned
data/config paths. No unverified detector proposal becomes ground truth. GPU and
physical distance performance require actual execution/measurements.

Verified at this checkpoint: isolated WSL Python 3.12 / Torch 2.10+cu128, RTX 3050
6 GB, known CUDA tensor PASS; B and C completed 30 epochs each. B original-validation
AP50-95 0.39439, C 0.42535. These are validation metrics, not final test claims.
Expanded data: train 1655, validation 245, new test 180, historical test 45.
2125 exact image/annotation pairs restored independently from the manifest;
integrity audit PASS, historical test byte hashes unchanged. New ROADWork minimum
cross-split GPS distances exceed 150 m. COCO geography remains unverified.
Five stop annotations corrected only in train/validation; 30 reviewed negative
crops share their original training groups. Full new annotation completeness is
not established. Two conservative cross-split dHash candidates excluded.
48 Windows tests pass. Physical calibration remains pending by candidate request;
printable board, procedure and empty measurement CSV are prepared.




Physical camera/depth validation remains pending by candidate request (zero real measurements). Strict102 is the primary protected image comparison; longer-video overlap in full180/common validation is disclosed. See the current completion report for exact metrics, verification state and publication actions.
