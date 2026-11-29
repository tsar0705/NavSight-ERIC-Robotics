"""Actual inference over attributed samples and the independently sourced Boston clip."""

from pathlib import Path

import torch
import yaml

from navsight.detector import Detector
from navsight.distance_estimator import Camera
from navsight.pipeline import Pipeline

if __name__ == "__main__":
    torch.set_num_threads(4)
    detector = Detector("models/best.pt")
    pipeline = Pipeline(
        detector,
        Camera(**yaml.safe_load(Path("configs/camera.yaml").read_text())),
        yaml.safe_load(Path("configs/object_dimensions.yaml").read_text()),
    )
    for source in sorted(Path("data/samples").glob("*.jpg")):
        pipeline.run(str(source), Path("results/predictions") / source.stem)
    source = Path("data/raw/roadwork_boston.mp4")
    if not source.exists():
        import requests

        r = requests.get("https://www.cs.cmu.edu/~roadwork/static/videos/boston.mp4", timeout=60)
        r.raise_for_status()
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(r.content)
    pipeline.run(str(source), "results/demo/boston")
