import argparse
import json
from dataclasses import asdict
from pathlib import Path

import yaml

from navsight.calibration import calibrate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("--columns", type=int, default=9)
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--square-m", type=float, required=True)
    p.add_argument("--output", type=Path, default=Path("configs/calibrated_camera.yaml"))
    a = p.parse_args()
    camera, report = calibrate(sorted(a.images.glob("*.jpg")), a.columns, a.rows, a.square_m)
    config = asdict(camera)
    config["distortion"] = report["distortion"]
    a.output.write_text(yaml.safe_dump(config))
    a.output.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
