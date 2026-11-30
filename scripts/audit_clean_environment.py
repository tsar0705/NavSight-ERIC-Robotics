"""Record independently installed CPU reproduction environment and imported checkout."""

import argparse
import importlib.metadata
import json
import platform
import site
import sys
from pathlib import Path

import torch

import navsight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    assert sys.prefix != sys.base_prefix
    config = (Path(sys.prefix) / "pyvenv.cfg").read_text().lower()
    assert "include-system-site-packages = false" in config
    assert not site.ENABLE_USER_SITE
    assert Path(navsight.__file__).resolve().is_relative_to(checkout)
    assert "+cpu" in torch.__version__ and torch.version.cuda is None
    known = float((torch.ones((128, 128)) @ torch.ones((128, 128))).sum())
    assert known == 2097152
    packages = {
        name: importlib.metadata.version(name)
        for name in (
            "torch",
            "torchvision",
            "ultralytics",
            "numpy",
            "opencv-python",
            "onnx",
            "onnxruntime",
            "pytest",
        )
    }
    report = dict(
        status="PASS",
        os=platform.platform(),
        python=sys.version,
        executable=sys.executable,
        prefix=sys.prefix,
        base_prefix=sys.base_prefix,
        system_site_packages=False,
        user_site_packages=site.ENABLE_USER_SITE,
        imported_source=str(navsight.__file__),
        checkout=str(checkout),
        packages=packages,
        cpu_tensor_result=known,
        note="Second independent CPU-only environment, installed from extracted bundle's pinned requirements; GPU evidence belongs to separate training environment",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
