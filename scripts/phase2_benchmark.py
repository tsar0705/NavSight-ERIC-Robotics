"""Rotated, synchronized batch-one CPU/GPU application and tensor timings."""

import argparse
import json
import os
import platform
from pathlib import Path
from types import SimpleNamespace


def main():
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["KMP_BLOCKTIME"] = "0"
    import cv2
    import torch
    from benchmark import measure, prepare_context

    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--name", default="matched_wsl")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    paths = sorted(Path("data/v2/images/val").glob("*.jpg"))[:12]
    images = [cv2.imread(str(p)) for p in paths]
    if not images or any(i is None for i in images):
        raise ValueError("12 readable validation images required")
    specs = [
        ("baseline320_cpu_fp32", "models/baseline_v1/best.pt", "cpu", False),
        ("baseline640_cpu_fp32", "models/baseline_v1/best.pt", "cpu", False),
        ("pt_cpu_fp32", "models/phase2/best.pt", "cpu", False),
        ("onnx_cpu_fp32", "models/phase2/best.onnx", "cpu", False),
        ("onnx_cpu_int8", "models/phase2/navsight_int8.onnx", "cpu", False),
    ]
    if not args.cpu_only:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --cpu-only and report limitation")
        specs.extend(
            [
                ("pt_gpu_fp32", "models/phase2/best.pt", "0", False),
                ("pt_gpu_fp16", "models/phase2/best.pt", "0", True),
            ]
        )
    contexts, reports = {}, {}
    for name, model, device, half in specs:
        options = SimpleNamespace(
            model=model,
            device=device,
            imgsz=320 if name.startswith("baseline320") else args.imgsz,
            half=half,
            threads=4,
        )
        detector, pipeline, forward = prepare_context(options, images)
        contexts[name] = dict(predict=detector.predict, backend_forward=forward, end_to_end=pipeline.process)
        reports[name] = dict(
            options=vars(options),
            predict=[],
            backend_forward=[],
            end_to_end=[],
            model_bytes=Path(model).stat().st_size,
        )
    for scope in ("predict", "backend_forward", "end_to_end"):
        for repetition in range(args.repetitions):
            order = specs[repetition % len(specs) :] + specs[: repetition % len(specs)]
            for position, (name, _, device, _) in enumerate(order):
                trial = measure(contexts[name][scope], images, 15, args.iterations, 1, device)[0]
                trial.update(repetition=repetition, order_position=position)
                reports[name][scope].append(trial)
                print(scope, name, repetition, round(trial["fps"], 2), flush=True)
    result = dict(
        hardware=dict(
            os=platform.platform(),
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        ),
        input_files=[str(p) for p in paths],
        iterations=args.iterations,
        warmup_per_trial=15,
        repetitions=args.repetitions,
        confidence_threshold=0.25,
        nms_iou=0.7,
        timing_scope="Same OS/hardware and inputs; batch one, square resize (size in each options record), synchronized GPU, rotated trials; decoded inputs in memory; no video IO. E2E includes geometry and drawing, excludes optional extras.",
        thread_policy="4 Torch/OpenCV/ORT threads, passive pools, ORT spinning disabled",
        results=reports,
    )
    out = Path("results/phase2/benchmarks")
    out.mkdir(parents=True, exist_ok=True)
    destination = out / (args.name + ".json")
    if destination.exists():
        raise ValueError("Refuse to overwrite benchmark")
    destination.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
