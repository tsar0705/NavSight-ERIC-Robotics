"""Comparable batch-one predict timings and full geometry/annotation pipeline timings.

Input images loaded before timing. Predict includes preprocess, forward, NMS and GPU->CPU transfer.
These are application latency measurements, not isolated tensor-kernel measurements.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from navsight.detector import Detector
from navsight.distance_estimator import Camera
from navsight.pipeline import Pipeline


def synchronize(device):
    if device != "cpu":
        import torch

        torch.cuda.synchronize()


def measure(fn, images, warmup, iterations, repetitions, device):
    for i in range(warmup):
        fn(images[i % len(images)])
    trials = []
    for _ in range(repetitions):
        latencies = []
        for i in range(iterations):
            synchronize(device)
            start = time.perf_counter()
            fn(images[i % len(images)])
            synchronize(device)
            latencies.append(time.perf_counter() - start)
        trials.append(
            dict(
                fps=iterations / sum(latencies),
                mean_ms=1000 * np.mean(latencies),
                median_ms=1000 * np.median(latencies),
                p95_ms=1000 * np.percentile(latencies, 95),
                samples_ms=[1000 * x for x in latencies],
            )
        )
    return trials


def prepare_context(a, images):
    import torch

    detector = Detector(a.model, a.device, a.imgsz, half=a.half)
    camera = Camera(**yaml.safe_load(Path("configs/camera.yaml").read_text()))
    pipeline = Pipeline(detector, camera, yaml.safe_load(Path("configs/object_dimensions.yaml").read_text()))
    detector.predict(images[0])  # Initialize backend before preparing its fixed tensor input.
    backend = detector.model.predictor.model
    torch.set_num_threads(a.threads)  # Model initialization may reset the framework default.
    if Path(a.model).suffix == ".onnx":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = a.threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        backend.backend.session = ort.InferenceSession(
            a.model, sess_options=options, providers=["CPUExecutionProvider"]
        )
        backend.backend.session_options = options
    from ultralytics.data.augment import LetterBox

    tensors = {}
    for image in images:
        resized = LetterBox(new_shape=(a.imgsz, a.imgsz), auto=False)(image=image)
        array = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        tensors[id(image)] = torch.from_numpy(array).to(
            device=backend.device, dtype=torch.float16 if backend.fp16 else torch.float32
        )

    def forward(image):
        with torch.inference_mode():
            return backend(tensors[id(image)])

    return detector, pipeline, forward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/best.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--half", action="store_true")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--name", default="pytorch_cpu")
    a = p.parse_args()
    import torch

    torch.set_num_threads(a.threads)
    cv2.setNumThreads(a.threads)
    images = [cv2.imread(str(f)) for f in sorted(Path("data/processed/images/test").glob("*.jpg"))[:12]]
    if not images or any(i is None for i in images):
        raise ValueError("Benchmark requires readable held-out input images")
    detector, pipeline, forward = prepare_context(a, images)
    report = dict(
        options=vars(a),
        input_files=[p.name for p in sorted(Path("data/processed/images/test").glob("*.jpg"))[:12]],
        predict=measure(detector.predict, images, a.warmup, a.iterations, a.repetitions, a.device),
        backend_forward=measure(forward, images, a.warmup, a.iterations, a.repetitions, a.device),
        end_to_end=measure(pipeline.process, images, a.warmup, a.iterations, a.repetitions, a.device),
        model_bytes=Path(a.model).stat().st_size,
        timing_scope="In-memory decoded input; batch=1; predict includes preprocessing/NMS/CPU output; E2E adds depth/annotation",
        cpu_threads=a.threads,
        onnx_threads=a.threads if Path(a.model).suffix == ".onnx" else None,
    )
    out = Path("results/benchmarks")
    out.mkdir(parents=True, exist_ok=True)
    (out / (a.name + ".json")).write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("predict", "end_to_end", "backend_forward")},
            indent=2,
        )
    )
    print("Predict mean FPS:", np.mean([t["fps"] for t in report["predict"]]))


if __name__ == "__main__":
    main()
