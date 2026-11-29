"""Rotate model order across trials to reduce time/order drift; inactive pools do not spin."""

import json
import os
from pathlib import Path
from types import SimpleNamespace


def main():
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["KMP_BLOCKTIME"] = "0"
    import cv2
    import torch
    from benchmark import measure, prepare_context

    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    paths = sorted(Path("data/processed/images/test").glob("*.jpg"))[:12]
    images = [cv2.imread(str(p)) for p in paths]
    if not images or any(i is None for i in images):
        raise ValueError("Readable held-out benchmark images required")
    specs = [
        ("pytorch_cpu", "models/best.pt"),
        ("onnx_cpu", "models/best.onnx"),
        ("int8_cpu", "models/navsight_int8.onnx"),
    ]
    contexts = []
    reports = {}
    for name, model in specs:
        args = SimpleNamespace(
            model=model,
            device="cpu",
            imgsz=320,
            half=False,
            threads=4,
            warmup=20,
            iterations=100,
            repetitions=3,
            name=name,
        )
        detector, pipeline, forward = prepare_context(args, images)
        contexts.append(dict(predict=detector.predict, backend_forward=forward, end_to_end=pipeline.process))
        reports[name] = dict(
            options=vars(args),
            input_files=[p.name for p in paths],
            predict=[],
            backend_forward=[],
            end_to_end=[],
            model_bytes=Path(model).stat().st_size,
            cpu_threads=4,
            onnx_threads=4 if model.endswith(".onnx") else None,
            timing_scope="Interleaved rotated trials. Predict includes preprocess/NMS/CPU output; E2E adds geometry/annotation; backend-forward uses preprocessed actual tensors.",
            thread_wait_policy="OMP_WAIT_POLICY=PASSIVE, KMP_BLOCKTIME=0; ORT intra/inter-op spinning disabled",
        )
    for scope in ("predict", "backend_forward", "end_to_end"):
        for repetition in range(3):
            order = [(repetition + i) % 3 for i in range(3)]
            for index in order:
                name = specs[index][0]
                trial = measure(contexts[index][scope], images, 20, 100, 1, "cpu")[0]
                trial["repetition"] = repetition
                trial["order_position"] = order.index(index)
                reports[name][scope].append(trial)
                print(scope, name, repetition, round(trial["fps"], 2), flush=True)
    out = Path("results/benchmarks")
    for name, report in reports.items():
        (out / (name + ".json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
