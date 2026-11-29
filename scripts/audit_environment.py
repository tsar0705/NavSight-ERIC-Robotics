"""Record measured hardware/software; do not infer CUDA from the driver."""

import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=20, check=False)
        return {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": str(e)}


def main():
    import psutil

    info = dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        os=platform.platform(),
        python=sys.version,
        cpu=platform.processor(),
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(),
        ram_total_bytes=psutil.virtual_memory().total,
        ram_available_bytes=psutil.virtual_memory().available,
        disk_free_bytes=shutil.disk_usage(".").free,
        packages={},
    )
    for name in ("torch", "torchvision", "ultralytics", "opencv-python", "numpy", "onnx", "onnxruntime"):
        try:
            info["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            info["packages"][name] = None
    if platform.system() == "Windows":
        info["cpu_inventory"] = command(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress",
            ]
        )
    try:
        import requests

        response = requests.head("https://huggingface.co/api/datasets/anuragxel/roadwork-dataset", timeout=15)
        info["internet_probe"] = {"url": response.url, "http_status": response.status_code}
    except Exception as e:
        info["internet_probe"] = {"error": str(e)}
    blocker = Path("results/gpu_blocker.txt")
    if blocker.exists():
        info["cuda_build_attempt"] = blocker.read_text()
    for name, args in {
        "git": ["git", "--version"],
        "github_cli": ["gh", "--version"],
        "nvidia": ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    }.items():
        info[name] = command(args)
    try:
        import torch

        info["torch_cuda_available"] = torch.cuda.is_available()
        info["torch_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            x = torch.ones(16, device="cuda")
            info["cuda_tensor_test"] = float((x * x).sum().item()) == 16
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception as e:
        info["torch_error"] = str(e)
    Path("results").mkdir(exist_ok=True)
    Path("results/system_info.json").write_text(json.dumps(info, indent=2))
    Path("docs").mkdir(exist_ok=True)
    Path("docs/environment_report.md").write_text(
        "# Environment audit\n\nMeasured output:\n\n```json\n" + json.dumps(info, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
