# Methodology choices

Use a single lightweight pretrained YOLO11n, an explicitly mapped three-class dataset, and validation
selection before held-out evaluation. The first ten pretrained layers are frozen in the substantive
CPU run to reduce backpropagation cost; neck/head layers adapt to the requested classes. The smoke
run is separate and not presented as the final model. Resolution 320, batch eight and 20 epochs are
resource-driven settings, not a claim that they maximize small-object accuracy.

The choice is practical: maintained training/predict/export APIs, transfer learning from official
COCO weights, and a small network suitable for deployment experiments. Actual accuracy, storage and
CPU latency are measured rather than extrapolated. A larger model, pruning or another backbone is
not added without a fair trained/evaluated comparison. OpenVINO and GPU FP16 remain unexecuted routes.

All distance formulas operate on restored source-coordinate boxes with matching intrinsics.
Object-scale ambiguity is explicit. Calibration assumptions and quality status are returned separately
from detector confidence. Optional ground-plane intersection is unit tested; stereo derivation is
documented theory, while homography/flow/tracking are deferred.

Logs, package pins, dataset manifest/hash, seeds, actual training configuration, per-sample benchmark
latencies and model checksums preserve provenance. Never infer successful inference from an exported
file's existence: model tests, tensor parity, actual visual output and held-out metrics are separate checks.
