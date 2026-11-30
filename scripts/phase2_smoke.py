"""Execute packaged source, three real backends and a short video IO smoke test."""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import cv2

import navsight


def main():
    root = Path(__file__).resolve().parents[1]
    assert Path(navsight.__file__).resolve().is_relative_to(root), "Wrong source checkout imported"
    output = root / "results/phase2/smoke"
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ | {"PYTHONPATH": str(root / "src"), "PYTHONNOUSERSITE": "1"}
    steps = []

    def run(arguments):
        result = subprocess.run(
            [sys.executable, *arguments], cwd=root, env=environment, capture_output=True, text=True
        )
        log = output / f"step_{len(steps)}.log"
        log.write_text(result.stdout + result.stderr)
        steps.append(dict(arguments=arguments, exit_code=result.returncode, log=log.name))
        if result.returncode:
            raise RuntimeError(f"Smoke step failed; see {log}")

    run(["-m", "pip", "check"])
    run(["-m", "pytest", "-q"])
    source = "data/samples/bdd_cone.jpg"
    for backend in ("best.pt", "best.onnx", "navsight_int8.onnx"):
        run(
            [
                "main.py",
                "infer",
                "--source",
                source,
                "--model",
                f"models/phase2/{backend}",
                "--imgsz",
                "640",
                "--output",
                str(output / backend.replace(".", "_")),
            ]
        )
    image = cv2.imread(str(root / source))
    assert image is not None
    video = output / "synthetic_repeated_frame_smoke.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (image.shape[1], image.shape[0]))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(image)
    writer.release()
    run(
        [
            "main.py",
            "infer",
            "--source",
            str(video),
            "--model",
            "models/phase2/best.onnx",
            "--imgsz",
            "640",
            "--tracking",
            "--optical-flow",
            "--birdseye",
            "--output",
            str(output / "video"),
        ]
    )
    records = [json.loads(line) for line in (output / "video/detections.jsonl").read_text().splitlines()]
    assert len(records) == 3
    report = dict(
        status="PASS",
        source=str(navsight.__file__),
        root=str(root),
        executable=sys.executable,
        isolated_environment=sys.prefix != sys.base_prefix,
        os=platform.platform(),
        steps=steps,
        video_frames=3,
        video_note="Repeated real sample frame; IO smoke only, no motion accuracy claim",
    )
    (output / "verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
