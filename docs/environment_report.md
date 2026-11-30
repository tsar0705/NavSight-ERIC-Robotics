# Verified Phase 2 environment

Existing Ubuntu24.04 WSL2, Python3.12.3, isolated virtualenv `/home/dell/.venvs/navsight-phase2-gpu`, include-system-site-packages=false. Official PyPA virtualenv zipapp avoided an administrator/apt installation. Official Torch2.10.0+cu128 and torchvision0.25.0+cu128, pinned project requirements and dev tools were installed independently. CUDA12.8, RTX3050 6GB LaptopGPU. A known CUDA matrix calculation returned2097152 exactly, followed by actual smoke training and B/C/D training/inference. No Windows security policy changes.

Native Windows application-control events3077 blocked unsigned Torch DLLs. That limitation remains; WSL provides the verified alternative. Windows `.venv-cpu` inherits trusted CPU Torch and is not presented as the independent environment. Independent verification uses the newly created isolated WSL environment and extracted source import checks.

Machine-readable evidence: `results/phase2/gpu/wsl_system_info.json`, exact `requirements-wsl-lock.txt`, package/install/run logs and Windows CodeIntegrity records. Fresh source/ZIP smoke executes pip check, original+new tests, selected PT/ONNX/INT8 CPU inference and short video I/O. See [completion](phase2_completion_report.md).

## Second clean CPU environment

A separate WSL virtualenv was installed from the extracted bundle's requirements with official Torch2.10.0+cpu/torchvision0.25.0+cpu, then all pinned project/dev dependencies. No system or user packages were inherited. Actual source imports resolved inside the extraction. Pip check, all automated tests, PT/ONNX/INT8 inference and three-frame video I/O passed. Actual versions and source path are in results/phase2/clean_environment/system_info.json; an exact CPU-profile package lock and full install transcript are retained. This is separate from the CUDA training/benchmark environment; no CPU-profile timing is mixed into the matched GPU suite.
