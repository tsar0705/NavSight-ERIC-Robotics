# Architecture

```mermaid
flowchart LR
    Input[Image / video / webcam] --> Camera[Scale camera model / optional undistortion]
    Camera --> Detector[Shared square letterbox + PT / ONNX / mixed INT8 + NMS]
    Detector --> Threshold[Validation-selected class thresholds]
    Threshold --> Geometry[Pinhole depth + range + reliability flags]
    Geometry --> Track[Optional class-gated IoU IDs + per-track EMA]
    Track --> Flow[Optional sparse cone LK vectors]
    Flow --> View[Annotation + optional illustrative BEV]
    View --> Output[Media + JSON / JSONL]
```

`detector.py` shares preprocessing/NMS across backends and rejects an unexpected class mapping. `distance_estimator.py` keeps optical depth distinct from slant range and signals small/truncated/assumed-geometry cases. `tracking.py` conservatively associates same-class boxes; `temporal_filter.py` resets invalid or interrupted estimates. `optical_flow.py` checks forward/backward feature consistency in tracked cone ROIs. `homography.py` validates source/destination quads and maps only cone/barrier ground contacts.

Optional features default off. Video output uses the actual visualization dimensions, including the side-by-side BEV. Processing FPS includes enabled processing/drawing before caption rendering; benchmark E2E excludes media I/O and optional extras. Stream state resets for each input. No module converts apparent pixel flow into physical velocity, and illustrative BEV coordinates are not metres.

Experiment scripts write versioned artifacts under results/phase2 and models/phase2. Dataset paths are resolved from project roots; WSL native caches verify manifest image/annotation hashes before use. See the [model report](model_improvement_report.md) for actual metrics and limits.
