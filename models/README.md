# Models

Run the documented training workflow to produce `best.pt`, then export to ONNX. Generated artifacts
are excluded from ordinary Git by default; the local submission archive can include them with the
applicable AGPL notices. `model_manifest.json` records SHA256, size, classes and actual provenance.

Only use trusted checkpoints: PyTorch model loading may deserialize executable data. The default
pretrained source is Ultralytics' official YOLO11n asset. No external hosted fine-tuned download is
claimed unless verified. A reviewer must receive the local archive weights or reproduce training.
