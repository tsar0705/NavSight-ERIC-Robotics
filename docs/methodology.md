# Methodology choices — Phase 2

Use one lightweight YOLO11n and an explicitly mapped three-class dataset. Preserve the 20-epoch
CPU baseline at 320 pixels. Run an inference-only 640 ablation, then 30 additional frozen-backbone
epochs at 640, 30 lower-learning-rate unfrozen epochs, and an expanded-data run configured for 40
epochs with validation early stopping. Actual completed epochs and durations come from experiment
records. Select candidates on a common validation set using AP50–95 + 0.15 × macro recall; seal
thresholds on validation before evaluating the separate new test. Historical failures informed
development, so the original test is reported as historical rather than fresh.

The choice is practical: maintained training/predict/export APIs, transfer learning from official
COCO weights, and a small network suitable for deployment experiments. Actual accuracy, storage and
CPU latency are measured rather than extrapolated. A larger model, pruning or another backbone is
not added without a fair trained/evaluated comparison. GPU FP16 is evaluated and benchmarked in
Phase 2; OpenVINO remains optional and unexecuted. No pruning claim is made.

All distance formulas operate on restored source-coordinate boxes with matching intrinsics.
Object-scale ambiguity is explicit. Calibration assumptions and quality status are returned separately
from detector confidence. Optional ground-plane intersection is unit tested. A synthetic known-geometry
stereo demonstration is executed; actual stereo/physical distance validation remains pending.
Homography, sparse cone LK, class-gated tracking and per-object EMA are implemented, tested and
demonstrated on video with their qualitative, ego-motion and identity/lag limitations made explicit.

Logs, package pins, dataset manifest/hash, seeds, actual training configuration, per-sample benchmark
latencies and model checksums preserve provenance. Never infer successful inference from an exported
file's existence: model tests, tensor parity, actual visual output and held-out metrics are separate checks.
