"""Observe actual model-input and parameter dtypes, independently of benchmark labels."""

import json
from collections import Counter
from pathlib import Path

import cv2
import torch

from navsight.detector import Detector


def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    image = cv2.imread("data/samples/bdd_cone.jpg")
    assert image is not None
    records = []
    for name, device, half in (("cpu_fp32", "cpu", False), ("gpu_fp32", "0", False), ("gpu_fp16", "0", True)):
        detector = Detector("models/phase2/best.pt", device=device, imgsz=640, half=half)
        loaded_parameters = sum(p.numel() for p in detector.model.model.parameters())
        detector.predict(image)
        backend = detector.model.predictor.model
        model = backend.backend.model
        observed = []

        def capture(module, args):
            observed.append(
                dict(dtype=str(args[0].dtype), device=str(args[0].device), shape=list(args[0].shape))
            )

        hook = model.register_forward_pre_hook(capture)
        detector.predict(image)
        hook.remove()
        dtypes = dict(Counter(str(p.dtype) for p in model.parameters()))
        expected = "torch.float16" if half else "torch.float32"
        assert observed and all(row["dtype"] == expected for row in observed)
        assert set(dtypes) == {expected}
        assert bool(backend.fp16) == half
        assert all(row["device"].startswith("cuda") == (device != "cpu") for row in observed)
        records.append(
            dict(
                name=name,
                requested_device=device,
                requested_half=half,
                backend_fp16=bool(backend.fp16),
                parameter_dtype_counts=dtypes,
                loaded_unfused_parameters=loaded_parameters,
                runtime_fused_parameters=sum(p.numel() for p in model.parameters()),
                model_inputs=observed,
            )
        )
    Path("results/phase2/benchmarks/runtime_precision.json").write_text(
        json.dumps(dict(status="PASS", records=records), indent=2)
    )


if __name__ == "__main__":
    main()
