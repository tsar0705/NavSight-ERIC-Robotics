# NavSight v1.0.0 — verified release

Published with explicit candidate authorization. Tag `v1.0.0` preserves reviewed perception source `7b7fb34`; subsequent documentation updates record verification. Models remain unchanged.

YOLO11n object detection for cones, temporary barriers and stop-sign faces, monocular geometric depth/range, and CPU/GPU deployment experiments. Protected102 AP50–95 improves0.2389→0.3940; descriptive recall0.2966→0.5049. The protected subset contains only22 ROADWork images with source-video exclusion plus80 COCO images with unknown scene independence. Full180/common validation retain longer-video overlap; historical failures informed development.

The dataset has2125 image records including30 derived training negatives, not2125 independent scenes. BDD100K contributes368 annotated images through ROADWork; additional main ROADWork/COCO sources are documented. Frozen/unfrozen/expanded experiments executed30+30+40 additional epochs, not one continuous100-epoch run. Physical distance validation remains pending; estimates use assumed geometry and are not measured accuracy.

At640, matched predict throughput is23.20 FPS for CPU ONNX FP32,15.93 for mixed INT8,67.79 GPU FP32 and70.15 GPU FP16. INT8 is70.2% smaller than FP32 ONNX but slower, with protected AP0.3945→0.3858. FP16's nominal3.5% gain is small relative to trial variation. Full timing scopes/variation are preserved.

Includes genuine homography/LK/tracking/EMA demonstrations and an explicitly synthetic stereo exercise. The451-frame video/JSONL uses a complete1048×406 canvas. 53 unit/integration tests, independent CPU installation, real three-backend inference and exact archive smoke evidence are supplied. Hosted GitHub Actions status is not claimed before execution.

Release assets: final submission ZIP, detached SHA256SUMS.txt, best.pt, best.onnx and navsight_int8.onnx. Code/models follow AGPL/upstream terms with corresponding complete source. BDD media retain Regents research/not-for-profit notices; COCO examples retain photographer CC BY attribution; website-derived Boston overlays retain ROADWork CMU CC BY-SA4.0 attribution. See THIRD_PARTY_NOTICES.md. No full raw dataset or environment is bundled. No production safety certification or autonomous-control readiness is claimed.
