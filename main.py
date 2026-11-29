"""Image, video and webcam CLI. Run from the repository root."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("infer")
    p.add_argument("--source", required=True)
    p.add_argument("--model", default="models/best.pt")
    p.add_argument("--camera", default="configs/camera.yaml")
    p.add_argument("--dimensions", default="configs/object_dimensions.yaml")
    p.add_argument("--output", default="results/predictions")
    p.add_argument("--device", default="cpu")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--half", action="store_true")
    p.add_argument("--show", action="store_true")
    args = parser.parse_args()
    import yaml

    from navsight.detector import Detector
    from navsight.distance_estimator import Camera
    from navsight.pipeline import Pipeline

    try:
        if args.imgsz <= 0 or not 0 < args.conf < 1 or not 0 < args.iou <= 1:
            raise ValueError("Use positive image size and confidence/IoU thresholds in (0,1]")
        camera = Camera(**yaml.safe_load(Path(args.camera).read_text()))
        dimensions = yaml.safe_load(Path(args.dimensions).read_text())
        if not isinstance(dimensions, dict):
            raise ValueError("Object dimension configuration must be a class-to-profile mapping")
        Pipeline(
            Detector(args.model, args.device, args.imgsz, args.conf, args.iou, args.half), camera, dimensions
        ).run(args.source, args.output, args.show)
    except (ValueError, OSError, TypeError, KeyError, yaml.YAMLError) as e:
        parser.exit(2, f"NavSight: {e}\n")


if __name__ == "__main__":
    main()
