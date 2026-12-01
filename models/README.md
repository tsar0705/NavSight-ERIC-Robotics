# Models

Run the documented training workflow to produce `best.pt`, then export to ONNX. Generated artifacts
are excluded from ordinary Git by default; the local submission archive can include them with the
applicable AGPL notices. `model_manifest.json` records SHA256, size, classes and actual provenance.

Only use trusted checkpoints: PyTorch model loading may deserialize executable data. The default
pretrained source is Ultralytics' official YOLO11n asset. The published selected-model downloads are verified against the tracked SHA-256 manifest.


Selected models are published in [v1.0.0](https://github.com/tsar0705/NavSight-ERIC-Robotics/releases/tag/v1.0.0). Run `python scripts/download_release_models.py` from the repository root to retrieve and verify all three selected artifacts against the tracked manifest.
