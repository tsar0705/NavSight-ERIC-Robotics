# Reproducing the experiment

Run from the repository root. Python 3.14 is the working local interpreter; Python 3.11+ is supported
by project syntax, but other OS/interpreter combinations are unverified until tested.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install -e . --no-deps
python scripts/download_datasets.py
python scripts/prepare_dataset.py
python scripts/validate_dataset.py
python scripts/train.py --epochs 1 --imgsz 320 --batch 4 --name smoke --device cpu
python scripts/train.py --epochs 20 --imgsz 320 --batch 8 --name finetune --device cpu
python scripts/evaluate.py
python scripts/export_model.py
python scripts/evaluate.py --model models/best.onnx --device cpu --name onnx_test
python scripts/evaluate_distance.py
python -m pytest -v
python scripts/verify_submission.py
```

For a permitted CUDA environment, replace the PyTorch index with `https://download.pytorch.org/whl/cu128`, and pass
`--device 0` to training/evaluation. Start with the smoke configuration; meaningful CPU training is
slower. On Linux use `source .venv/bin/activate`; Linux execution is not claimed from Windows results.

The tested local environment names differ (`.venv-cpu` and `.venv314`), avoiding changes to the user's
global CPU PyTorch. A downloaded Python 3.11 was blocked by Windows application control and not used;
no protection was bypassed. Package versions and actual CUDA tensor test are in results/system_info.json.

The downloader fetches only relevant ZIP members via validated byte ranges, then verifies CRC.
COCO annotation SHA256 is checked. It records original image URLs and licenses. Preparation rejects
nonempty output directories to prevent accidental stale split mixing. The manifest preserves source,
group, split, normalized boxes, image dimensions and SHA256. Config root paths are resolved at runtime;
no committed machine-specific data root is needed.

Seed is 42. Model selection is best validation fitness. Test images are not used for training or INT8
calibration. CUDA deterministic behavior can still depend on device, driver, and library versions.
Small-source splits and label-scope differences limit statistical conclusions. Store all training logs
and the model manifest with any reproduced experiment, rather than replacing the original evidence.

## Inference

```bash
python main.py infer --source path/to/image.jpg --model models/best.pt --device cpu --output results/my_image
python main.py infer --source path/to/video.mp4 --model models/best.onnx --device cpu --output results/my_video
python main.py infer --source 0 --model models/best.pt --device 0 --show --output results/webcam
```

Image output is prediction.jpg plus detections.json. Video/webcam output is prediction.mp4 and
per-frame detections.jsonl. Use a calibrated camera YAML and measured object-size YAML for meaningful
distance estimates; otherwise depths remain explicitly approximate. Headless saving is the default.

## Benchmarks

The canonical final comparison is `python scripts/benchmark_suite.py`. It preloads all three backends, rotates their order across trials, uses passive OpenMP waits and disables inactive ORT thread spinning. Earlier standalone passes showed timing drift and are preserved in results/benchmarks/standalone_previous; individual commands below support diagnosis, but do not reproduce the exact final suite scheduling.

```bash
python scripts/benchmark.py --device cpu --name pytorch_cpu
python scripts/benchmark.py --device 0 --name pytorch_gpu
python scripts/benchmark.py --device 0 --half --name pytorch_gpu_fp16
python scripts/benchmark.py --model models/best.onnx --device cpu --name onnx_cpu
```

Decoded images are loaded before timing; startup and disk are excluded. GPU synchronization brackets
each sample. All conditions use batch one, 320-pixel input, confidence .25 and IoU .7. Raw per-sample
latencies and repeated trials are saved. Predict includes preprocess, NMS, and device transfer; E2E adds
geometry/annotation. ONNX Runtime and PyTorch both use four intra-op CPU threads; ORT inter-op threads are set to one. The pinned Ultralytics ONNX backend session is replaced before warm-up to make this explicit.

## GitHub publication (candidate action)

Verify candidate contact and dataset/model distribution terms before making a public repository.
No remote URL is invented. Once authenticated, the candidate can run:

```bash
gh auth login
gh repo create tsar0705/NavSight-ERIC-Robotics --private --source . --remote origin --push
```

Review the private repository, attach approved model artifacts to a release (or provide the local
submission ZIP), then explicitly authorize public visibility. GitHub CLI was not initially installed.
The local Git history uses actual commits, without backdating. Do not email the recruiter automatically.

Local CPU training used --system-site-packages to reuse the preinstalled working CPU PyTorch. CUDA wheel installation succeeded but import was blocked by Windows application control; see results/gpu_blocker.txt. New isolated CPU wheel installation is not assumed to bypass that policy. The environment audit describes the actually usable CPU environment.

## Executed clean local checkout result

`python scripts/fresh_checkout_check.py` cloned committed source locally, created a new CPU environment,
installed the locked dependency closure and package, passed pip check, executed PyTorch and ONNX sample
inference with output verification, and ran all 29 tests successfully. Evidence is in
results/fresh_checkout_verification.json and fresh_checkout_log.txt. The environment reused trusted
preinstalled CPU PyTorch via system-site-packages, so full fresh-machine isolation and remote GitHub
cloning remain unverified. The tested source commit is recorded; later report/plot/verifier changes do
not change the tested inference/geometry pipeline.

If GitHub CLI is unavailable, create a repository named NavSight-ERIC-Robotics under tsar0705 at
https://github.com/new (initially private), then run these ordinary Git commands from the project root:

```bash
git remote add origin https://github.com/tsar0705/NavSight-ERIC-Robotics.git
git push -u origin main
```

If an origin already exists, inspect it before changing it. Attach the supplied model/source ZIP to a
release so reviewers can actually obtain the weights, verify those download links, and obtain the
requested final confirmation before making repository visibility public. No remote URL or release is
claimed as created by this local workflow.
