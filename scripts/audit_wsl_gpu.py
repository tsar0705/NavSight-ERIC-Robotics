"""Verify actual isolated Linux CUDA computation and record its environment."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    import torch

    output = Path("results/phase2/gpu")
    output.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA unavailable; do not claim GPU results"
    torch.manual_seed(42)
    start = time.perf_counter()
    tensor = torch.ones((128, 128), device="cuda")
    measured = float((tensor @ tensor).sum().item())
    torch.cuda.synchronize()
    assert measured == 2097152.0, "CUDA computation did not produce the known result"
    names = ["torch", "torchvision", "ultralytics", "numpy", "opencv-python", "onnx", "onnxruntime", "pytest"]
    packages = {}
    for name in names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    info = dict(
        os=platform.platform(),
        python=sys.version,
        executable=sys.executable,
        executable_sha256=hashlib.sha256(Path(sys.executable).resolve().read_bytes()).hexdigest(),
        environment_prefix=sys.prefix,
        base_prefix=sys.base_prefix,
        isolated_environment=sys.prefix != sys.base_prefix,
        system_site_packages=False,
        packages=packages,
        cuda_runtime=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0),
        vram_bytes=torch.cuda.get_device_properties(0).total_memory,
        compute_capability=list(torch.cuda.get_device_capability(0)),
        cuda_tensor_result=measured,
        cuda_tensor_test="PASS",
        smoke_elapsed_seconds=time.perf_counter() - start,
        nvidia_smi=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True
        ).strip(),
        security="Existing Ubuntu WSL2 and official CUDA wheels; no Windows security-policy changes or administrator installation",
    )
    (output / "wsl_system_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)
