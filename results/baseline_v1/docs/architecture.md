# Architecture

```mermaid
flowchart TD
  A[Image / video / webcam] --> B[Optional calibrated undistortion]
  B --> C[Ultralytics resize / letterbox]
  C --> D{Trained YOLO11n backend}
  D --> E[PyTorch CPU / CUDA]
  D --> F[ONNX Runtime CPU]
  D --> G[Optional OpenVINO]
  E --> H[NMS and source-coordinate boxes]
  F --> H
  G --> H
  H --> I[Class mapping validation]
  I --> J[Pinhole depth and range / status / sensitivity]
  J --> K[Readable overlay]
  J --> L[JSON / per-frame JSONL]
  K --> M[Image / MP4]
```

`Detector` uses the same Ultralytics preprocessing/postprocessing for supported model formats to
reduce implementation drift. A model with any class mapping other than cone/barrier/stop_sign is rejected.
The model file extension selects its backend. `Pipeline` handles camera scaling, geometry and resource
cleanup; the CLI supports headless saved inference by default and optional display. It sends no movement
or braking commands. It is not a complete navigation stack.

Dataset acquisition, deterministic conversion, training, held-out evaluation, export and benchmarking
are separate scripts. Machine-generated result files preserve measured provenance. The model is selected
on validation fitness; the test split is reserved for final reporting.
