# Remaining limitations

- Physical camera/depth validation remains pending by candidate request: no equipment or real measurements. Intrinsics and public-image class dimensions are assumed; no measured MAE/MAPE is claimed.
- New labels are source annotations with a bounded visual audit, not exhaustive verified ground truth. Small/occluded objects may be missing. Thirty negative crops are derived training examples, not independent scenes.
- Source/class confounding is reduced, not eliminated. COCO scene/geographic independence is unknown; dHash is heuristic. GPS/scene buffering applies to the new main ROADWork splits, not an invented geographic guarantee for old BDD/COCO.
- Historical test observations influenced development. New test selection precedes model inspection and is kept separate. Boston demonstration scene overlap is unverified; video is qualitative only.
- Small-object misses, occlusions, sign false positives and domain shift remain. Uniform timestamp examples preserve mistakes; AP/P/R do not imply safe autonomous operation.
- Homography is illustrative and nonmetric; raised sign faces are excluded from ground contacts. LK vectors are apparent pixels/frame including ego-motion. Stereo exercise is synthetic, not calibrated real stereo.
- IoU tracking can fragment/switch IDs. Conservative ambiguity handling sacrifices continuity. EMA adds lag, resets on invalid/gap cases, and cannot improve physical calibration.
- Native Windows CUDA DLL loading remains blocked; safe isolated WSL training/inference works. Colab notebook is supplied but not hosted-Colab-executed. Laptop benchmarks do not predict Jetson/RaspberryPi performance.
- This is an educational perception prototype, without safety certification, planning/control integration or production reliability validation. GitHub publication and recruiter email sending remain candidate-controlled.

## Recording-overlap correction

Distinct30-second groups and150m GPS buffers do not establish full-video independence. Some longer ROADWork videos overlap the original v2 training/validation/test image splits. Before any test evaluation, a strict102 subset was frozen and committed, excluding every ROADWork test source-video ID appearing in training or validation across all sequences/time bins. It contains22 ROADWork images plus80 COCO images; COCO scene independence remains unknown. This is a subset of180, not additional data. Strict102 is the primary protected comparison; full180 results are secondary with recording overlap disclosed. Common validation retains longer-video overlap with training. The small22-image ROADWork portion limits statistical confidence.
