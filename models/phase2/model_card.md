# NavSight selected model

Selected candidate: d_expanded. Three classes:0 cone,1 barrier/barricade,2 stop_sign. YOLO11n transfer learning from official COCO weights; source/code obligations AGPL-3.0-or-later and upstream Ultralytics terms apply. Dataset/media rights remain separate.

Input: batch-one RGB square640 letterboxing, pixel normalization0–1. Use shared Ultralytics preprocessing/NMS; output boxes restore source coordinates. Checkpoint stores half weights; CPU PT runtime is FP32. FP32ONNX fixed640 opset17 and mixed-INT8QDQ exports are supplied. Quantization calibration uses128 training-only images, not validation/test.

Training/validation/historical/newimage splits and source licenses are in results/phase2/dataset/manifest_v2.json. Model selection used common validation AP50–95+0.15×macro recall; thresholds use per-class validation F1. Strict102 primary comparison excludes full ROADWork source videos from train/validation, with only22 ROADWork images and80 COCO image holdouts whose scene independence is unknown. Full180 shares some longer recordings and is secondary. Historical45 informed development. Selected strict102 AP50–95:0.39401; descriptive evaluated-split P:0.76329,R:0.50486.

Intended use: educational offline perception and deployment experiments. No safety-certified autonomous navigation/control use. Remaining errors include small/occluded misses, sign false positives, source/domain limitations and incomplete annotation audit. Distance is a separate assumed-geometry estimate, not a learned/calibrated depth model. Physical validation remains pending. BEV is qualitative, LK includes ego-motion, IoU IDs can switch and EMA adds lag.

See docs/model_improvement_report.md for actual training durations, full metrics, size groups, backend accuracy and matched performance measurements. Model hashes/bytes are in model_manifest.json. The final ZIP supplies weights; Git intentionally excludes binary checkpoints. Publication and release-asset hosting require separate candidate authorization.
