# Interview preparation

Explain the pipeline from shared square letterboxing/NMS to depth/reliability, optional class-gated IoU/EMA, cone LK and illustrative BEV. Distinguish optical depth from slant range; z=fH/h depends on calibrated intrinsics, measured object size, pose and box accuracy. No physical accuracy was measured here.

Use the actual [model report](model_improvement_report.md) for metrics, not remembered Phase1 numbers. Explain why inference-only upscaling is an ablation rather than guaranteed improvement; why validation seals model/threshold selection; why historical45 is separate from the new180; and why fixed-point recall differs from AP or evaluated-split mean-F1 P/R.

Describe bounded annotation review:13 pretrained stop proposals,5 accepted train/val faces,8 rejected;30 reviewed negative crops. No automatic pseudo-label ground truth. Explain source/class confounding, GPS groups/buffers and unknown COCO geographic independence.

For deployment, discuss raw ONNX parity, train-only QDQ calibration, mixed precision graph and actual integer-kernel evidence. Compare measured predict/backend/E2E scopes, CPU threads, GPU synchronization, FP16 accuracy and model storage/runtime dtypes. Avoid claiming INT8 is always faster.

Demonstrate actual video overlays and JSON. Explain LK ego-motion, homography nonmetric geometry, IoU ID switches, EMA lag/reset policy and synthetic stereo versus physical validation. State remaining misses/false positives and why this prototype is not production-safe autonomous control.

## Recording-overlap correction

Distinct30-second groups and150m GPS buffers do not establish full-video independence. Some longer ROADWork videos overlap the original v2 training/validation/test image splits. Before any test evaluation, a strict102 subset was frozen and committed, excluding every ROADWork test source-video ID appearing in training or validation across all sequences/time bins. It contains22 ROADWork images plus80 COCO images; COCO scene independence remains unknown. This is a subset of180, not additional data. Strict102 is the primary protected comparison; full180 results are secondary with recording overlap disclosed. Common validation retains longer-video overlap with training. The small22-image ROADWork portion limits statistical confidence.
