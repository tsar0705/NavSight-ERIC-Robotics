# Environment audit

Measured output:

```json
{
  "timestamp_utc": "2026-11-29T19:00:25.657566+00:00",
  "os": "Windows-11-10.0.26300-SP0",
  "python": "3.14.0 (tags/v3.14.0:ebf955d, Oct  7 2025, 10:15:03) [MSC v.1944 64 bit (AMD64)]",
  "cpu": "Intel64 Family 6 Model 183 Stepping 1, GenuineIntel",
  "physical_cores": 10,
  "logical_cores": 16,
  "ram_total_bytes": 16849256448,
  "ram_available_bytes": 2204082176,
  "disk_free_bytes": 23598280704,
  "packages": {
    "torch": "2.10.0+cpu",
    "torchvision": "0.25.0+cpu",
    "ultralytics": "8.4.220",
    "opencv-python": "4.13.0.92",
    "numpy": "2.4.1",
    "onnx": "1.23.2",
    "onnxruntime": "1.32.0"
  },
  "cpu_inventory": {
    "returncode": 0,
    "stdout": "{\"Name\":\"13th Gen Intel(R) Core(TM) i5-13450HX\",\"Manufacturer\":\"GenuineIntel\",\"NumberOfCores\":10,\"NumberOfLogicalProcessors\":16}",
    "stderr": ""
  },
  "internet_probe": {
    "url": "https://huggingface.co/api/datasets/anuragxel/roadwork-dataset",
    "http_status": 200
  },
  "cuda_build_attempt": "Executed CUDA-enabled PyTorch 2.10.0+cu128 import in .venv314 on the NVIDIA RTX 3050 6GB laptop.\nImport failed before CUDA tensor execution:\nOSError: [WinError 4551] An Application Control policy has blocked this file.\nError loading torch/lib/shm.dll or one of its dependencies.\n\nWindows protections were not disabled or bypassed. NVIDIA driver visibility does not establish a usable\nPyTorch CUDA runtime. CPU PyTorch 2.10.0+cpu imports successfully in .venv-cpu; continue locally on CPU.\nGPU training, FP16 GPU comparisons and GPU FPS are BLOCKED / UNMEASURED. Colab notebook is prepared,\nnot executed. Initial Python 3.11 download was also blocked by application control (os error 4551).\n",
  "git": {
    "returncode": 0,
    "stdout": "git version 2.55.0.windows.3",
    "stderr": ""
  },
  "github_cli": {
    "error": "[WinError 2] The system cannot find the file specified"
  },
  "nvidia": {
    "returncode": 0,
    "stdout": "NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6144 MiB, 610.60",
    "stderr": ""
  },
  "torch_cuda_available": false,
  "torch_cuda_version": null
}
```
