"""Build reporting artifacts only from completed, measured experiments."""

import csv
import json
from pathlib import Path

import numpy as np


def read(path, default=None):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def main():
    configs = []
    for name, evaluation in [
        ("pytorch_cpu", "pytorch_test"),
        ("onnx_cpu", "onnx_test"),
        ("int8_cpu", "int8_test"),
    ]:
        result = read(f"results/benchmarks/{name}.json")
        if result is None:
            continue
        metrics = read(f"results/evaluation/{evaluation}/metrics.json", {})
        samples = [x for trial in result["predict"] for x in trial["samples_ms"]]
        e2e = [x for trial in result["end_to_end"] for x in trial["samples_ms"]]
        forward = [x for trial in result["backend_forward"] for x in trial["samples_ms"]]
        configs.append(
            dict(
                name=name,
                precision="mixed INT8 QDQ" if name == "int8_cpu" else "FP32",
                size_mb=result["model_bytes"] / 1e6,
                predict_fps=1000 / np.mean(samples),
                mean_ms=float(np.mean(samples)),
                median_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples, 95)),
                end_to_end_fps=1000 / np.mean(e2e),
                backend_forward_fps=1000 / np.mean(forward),
                map50_95=metrics.get("map50_95"),
                map50=metrics.get("map50"),
                measured_samples=len(samples),
                threads=result["cpu_threads"],
                input_size=result["options"]["imgsz"],
            )
        )
    comparisons = []
    if configs:
        base = configs[0]
        for row in configs[1:]:
            comparisons.append(
                dict(
                    name=row["name"],
                    predict_speedup=row["predict_fps"] / base["predict_fps"],
                    latency_reduction_percent=(1 - row["mean_ms"] / base["mean_ms"]) * 100,
                    size_reduction_percent=(1 - row["size_mb"] / base["size_mb"]) * 100,
                    map50_95_change_percentage_points=(row["map50_95"] - base["map50_95"]) * 100
                    if row["map50_95"] is not None and base["map50_95"] is not None
                    else None,
                )
            )
    report = dict(
        configurations=configs,
        comparisons_to_pytorch_cpu=comparisons,
        gpu="UNMEASURED: Windows application control blocked CUDA PyTorch import",
        methodology="Matched 320 square input, batch=1, confidence .25, IoU .7, four CPU intra-op threads; decoded inputs loaded before timing; 20 warmup per trial, 100 samples x3 rotating-order trials per scope",
        limitations="Desktop under variable OS/background load; final model order rotates across trials in a common process, with passive thread waits. PT checkpoint stored half-precision weights but runtime FP32; compare file sizes as artifacts, not runtime RAM.",
    )
    earlier = []
    for path in sorted(Path("results/benchmarks/standalone_previous").glob("*cpu.json")):
        previous = read(path)
        samples = [x for trial in previous["predict"] for x in trial["samples_ms"]]
        earlier.append(
            dict(
                name=path.stem,
                predict_fps=1000 / float(np.mean(samples)),
                trial_fps=[t["fps"] for t in previous["predict"]],
                evidence=path.as_posix(),
            )
        )
    report["earlier_standalone_runs"] = earlier
    report["primary_method"] = (
        "Common process; rotating model order per trial; passive OpenMP wait; ORT thread spinning disabled; 20 warmup per trial/scope; 3x100 measured calls"
    )
    report["recommended_cpu_backend"] = (
        max(configs, key=lambda r: r["end_to_end_fps"])["name"] if configs else None
    )
    fp32 = next((r for r in configs if r["name"] == "onnx_cpu"), None)
    int8 = next((r for r in configs if r["name"] == "int8_cpu"), None)
    quantization_text = ""
    if fp32 and int8:
        q = dict(
            predict_speedup=int8["predict_fps"] / fp32["predict_fps"],
            artifact_size_reduction_percent=(1 - int8["size_mb"] / fp32["size_mb"]) * 100,
            map50_95_change_percentage_points=(int8["map50_95"] - fp32["map50_95"]) * 100,
        )
        report["quantization_vs_onnx_fp32"] = q
        quantization_text = (
            f"INT8 versus ONNX FP32: {q['predict_speedup']:.3f}x predict throughput, "
            f"{q['artifact_size_reduction_percent']:.2f}% smaller artifact, "
            f"{q['map50_95_change_percentage_points']:+.3f} mAP50â€“95 percentage points. "
            "ONNX FP32 is the measured CPU recommendation; INT8 is a storage option and was slower in the final suite."
        )
    out = Path("results/benchmarks")
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    if configs:
        with (out / "benchmark_results.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(configs[0]))
            w.writeheader()
            w.writerows(configs)
    (out / "benchmark_results.json").write_text(json.dumps(report, indent=2))
    table = "| Configuration | Precision | MB | Test mAP50â€“95 | Predict FPS | E2E FPS | P95 ms |\n|---|---|---:|---:|---:|---:|---:|\n"
    for r in configs:
        ap = f"{r['map50_95']:.4f}" if r["map50_95"] is not None else "unmeasured"
        table += f"| {r['name']} | {r['precision']} | {r['size_mb']:.2f} | {ap} | {r['predict_fps']:.2f} | {r['end_to_end_fps']:.2f} | {r['p95_ms']:.2f} |\n"
    comparison_text = "\n".join(
        f"- {r['name']}: {r['predict_speedup']:.3f}x predict speedup; {r['latency_reduction_percent']:.2f}% latency reduction; {r['size_reduction_percent']:.2f}% artifact-size reduction; {r['map50_95_change_percentage_points']:+.2f} mAP percentage points."
        for r in comparisons
    )
    comparison_text += "\n\n" + quantization_text
    benchmark_md = (
        "# Measured CPU deployment comparison\n\n"
        + table
        + "\n"
        + comparison_text
        + "\n\n"
        + report["methodology"]
        + ".\n\n"
        + report["limitations"]
        + "\n\nGPU FPS is unmeasured. See ../gpu_blocker.txt. Backend-forward tensor timings are in the individual JSON files. No speedup is inferred for untested edge hardware.\n"
    )
    benchmark_md += "\n## Earlier executed passes and variability\n\n"
    for row in earlier:
        benchmark_md += (
            f"- {row['name']} standalone: {row['predict_fps']:.2f} aggregate predict FPS; "
            f"trial range {min(row['trial_fps']):.2f}â€“{max(row['trial_fps']):.2f} FPS. Raw evidence: {row['evidence']}.\n"
        )
    benchmark_md += (
        "\nThe earlier passes used separate processes/default wait behavior and showed large timing drift. "
        "The final comparison uses rotating order, a common process and passive wait settings. Both are retained; "
        "do not extrapolate a single peak to an edge device. A preliminary deprecated-precision API pass is retained "
        "under initial_precision_api and excluded from the primary comparison.\n"
    )
    (out / "benchmark_report.md").write_text(benchmark_md, encoding="utf-8")
    Path("docs/optimization.md").write_text(
        benchmark_md
        + "\n\nONNX exports the actual trained model at opset 17 with fixed input shape, batch one and no embedded NMS. The same Ultralytics preprocess/postprocess is used. scripts/compare_backends.py checks raw FP32 tensors on a held-out image. Static ORT QDQ calibration uses 96 seeded training images; test data are excluded. Graph nodes and signed INT8 initializers are counted. Runtime profiling observed CPU QLinearConv, QLinearMatMul, QLinearSoftmax and QLinearAdd events (results/benchmarks/int8_profile_summary.json); an INT8 filename alone is not evidence. The graph can contain floating-point operations. OpenVINO, pruning and GPU FP16 were not executed.\n",
        encoding="utf-8",
    )
    dataset = read("results/dataset/manifest.json", {})
    metrics = read("results/evaluation/pytorch_test/metrics.json", {})
    experiment = read("results/training/finetune/experiment.json", {})
    training = (
        list(csv.DictReader(Path("results/training/finetune/results.csv").open()))
        if Path("results/training/finetune/results.csv").exists()
        else []
    )
    epochs = len(training)
    metric_text = (
        "; ".join(
            f"{k}={metrics[k]:.4f}"
            for k in ("precision", "recall", "f1", "map50", "map50_95")
            if k in metrics
        )
        or "Not yet measured"
    )
    counts = "\n".join(
        f"- {s}: {v['images']} images; cone {v['annotations'].get('0', 0)}, barrier {v['annotations'].get('1', 0)}, stop sign {v['annotations'].get('2', 0)} boxes."
        for s, v in dataset.get("counts", {}).items()
    )
    per_class = Path("results/evaluation/pytorch_test/per_class_metrics.csv")
    classes = ""
    if per_class.exists():
        for r in csv.DictReader(per_class.open()):
            classes += f"- {r['class_name']}: precision {float(r['precision']):.4f}, recall {float(r['recall']):.4f}, AP50 {float(r['map50']):.4f}, AP50â€“95 {float(r['map50_95']):.4f}.\n"
    readiness = "NOT READY â€” MANDATORY REQUIREMENTS REMAIN INCOMPLETE"
    body = f"""# NavSight technical report

Candidate: **Anantharaman T S**. This is an AI-assisted engineering prototype; candidate review and understanding are required.

## Scope and actual execution

NavSight detects cones, temporary physical roadwork barriers/barricades and stop-sign faces, then
estimates optical-axis depth from source-coordinate boxes. It saves readable annotations and structured
JSON/JSONL for images, video and webcam inputs. This report is generated from local experiment artifacts.
It does not imply safety certification, deployment on a robot or measured physical distance accuracy.

## Dataset research and preparation

BDD100K standard detection categories include generic traffic signs, not the three requested labels.
ROADWork's author-hosted annotated discovered subset provides genuine BDD100K road scenes with additional
Cone, Barrier and Barricade annotations. Of 411 acquired images, 368 annotated positives are used. COCO
2017 validation supplies 69 explicit stop-sign images. The overall local dataset has 437 images and
1,212 target boxes. Mapping and licensing are in data/class_mapping.yaml and data/sources.yaml.

{counts}

Splitting is source-stratified by independent video/image groups, seeded 42, approximately 75/15/10.
SHA256 deduplication precedes splitting. Source images and normalized labels are validated for corruption,
missing files, class IDs and bounds. A difference-hash scan found no near-duplicate candidates at <=5 bits.
The BDD bounded downloader was independently re-executed; all 411 image hashes and annotation content matched.
No unreviewed source image was introduced as a verified negative-only sample.

Source vocabulary differs: stop signs may be unlabeled in BDD/ROADWork and cones/barriers in COCO. The
candidate must review completeness. Class/source confounding, few stop signs and possible geographical
overlap limit conclusions. COCO's pretrained distribution is not a novel external benchmark. We do not
report the results as official COCO or full BDD100K scores.

## Model selection and transfer learning

Official Ultralytics YOLO11n weights (COCO) were used, downloaded from the v8.4.0 assets release.
The loaded unfused three-class checkpoint has 2,605,369 parameters (model manifest); 493/499 tensors transfer.
The construction log reports 2,590,425 before transfer. This pinned Ultralytics loader retains the source
classification-branch hidden width to transfer its features, which explains the changed loaded count.
The nano architecture was selected to reduce compute/storage and support ONNX export. No accuracy
superiority over larger models is claimed. The untouched COCO model lacks cone/barrier classes, so a direct three-class pretrained accuracy baseline is unavailable; no unsupported metrics are fabricated. The deployment baseline is the actual fine-tuned checkpoint. Upstream Ultralytics/derived-weight licensing is AGPL-3.0;
dataset rights are separate, including BDD research/not-for-profit restrictions.

After a one-epoch CPU smoke run, the substantive run completed **{epochs} epochs**, with 320-pixel input,
batch 8, first ten layers frozen, AdamW lr0=.001, seed 42, workers 0, patience 8, mosaic .5 (disabled
for the last five epochs), mild rotation/translation and horizontal flipping. Physical aspect ratios
are restored before geometry. Training duration: **{experiment.get("duration_seconds", "unavailable")} seconds**.
The best validation-fitness checkpoint is copied to models/best.pt. The test split does not select the model.
Actual arguments, CSV, checkpoint checksum and dataset-manifest hash are preserved with the experiment.

The machine has an Intel i5-13450HX, 16 GB RAM and visible RTX 3050 Laptop 6 GB. CUDA PyTorch import
failed under Windows application control (4551, shm.dll or dependency). Protections remained enabled.
Actual training is CPU; GPU results are unmeasured. A Colab notebook is prepared, not executed.

## Held-out detection evaluation

{metric_text}

{classes}

Ultralytics P/R use the evaluated split's smoothed mean-F1 operating point; the displayed F1 is the harmonic mean of
macro precision and recall, not a separately maximized global F1. AP is evaluated on 45 held-out images.
Only eight stop-sign test instances limit that estimate's reliability. Curves/confusion matrices are
real evaluation outputs. scripts/analyze_errors.py separately counts TP/FP/FN at confidence .25, IoU .5,
with descending-confidence greedy same-class matching; it preserves deterministic BDD failure examples.
Small-object counts use original box height <32 px and are not called COCO AP-small.

## Geometry and calibration

Similar triangles yield Z=fy*H/h for height and Z=fx*W/w for width. Intrinsics are pixels, object
dimensions metres, and output Z metres. Ultralytics restores boxes to original image coordinates;
NavSight scales fx/fy/cx/cy to the original source dimensions. Explicit unit tests verify resize invariance.
Camera-frame centre-point coordinates X=(u-cx)Z/fx and Y=(v-cy)Z/fy give range sqrt(XÂ²+YÂ²+ZÂ²).
Depth and range are distinct. Optional combined estimates flag inconsistent dimensions/pose.

Default intrinsics and class sizes are assumed demonstration values, not measurements for the many
public-data cameras. Outputs carry approximate/unreliable/unavailable status and assumption warnings.
Tiny, invalid, out-of-bounds and implausible boxes are rejected; border truncation and known occlusion
are flagged. Occlusion/pose are not automatically inferred from detector confidence. Size/focal
sensitivity intervals are assumption envelopes, not statistical confidence intervals.

OpenCV chessboard calibration detects/subpixel-refines corners, estimates intrinsics and distortion,
and saves reprojection error. A synthetic multi-view checkerboard test executed this workflow and
recovered the supplied intrinsics within its test tolerance. Physical camera calibration was not run.
The 32 deterministic synthetic projection cases have only floating-point arithmetic residuals; their
MAE/RMSE are not physical distance errors. Candidate capture instructions and CSV evaluation are provided.
No real-world distance MAE/RMSE is reported without measured ground truth.

## Optimization and fair timing

{table}

{comparison_text}

The final CPU suite rotates model order across trials in a common process and disables inactive thread spinning. It uses matched in-memory inputs, batch one, 320 square resolution,
confidence .25, IoU .7, four intra-op CPU threads, 20 warm-up calls and three trials of 100 samples.
Earlier standalone runs are preserved under results/benchmarks/standalone_previous and showed timing drift; they are excluded from the primary comparison but are not hidden. The deprecated-precision preliminary pass is also retained. Predict latency includes preprocessing, model forward, NMS and output transfer; full E2E adds geometry
and annotation. Backend-forward timing uses preprocessed real tensors, with disk/model initialization
excluded. GPU code synchronizes timing when used, but no GPU timing was executed locally.
Raw samples permit independent recomputation of throughput, mean, median and P95. Artifact sizes are
not runtime RAM, especially because the PyTorch checkpoint stores half-precision weights while inference
is FP32. Desktop/background scheduling introduces variability; no target-edge FPS is extrapolated.

FP32 ONNX uses opset 17 and matching preprocessing/postprocessing. Tensor parity is checked on a real
held-out input. INT8, if executed, uses ORT static QDQ with training-only calibration, verifies graph
operators and INT8 initializers, and is evaluated on the same held-out split. Runtime profiling observed integer CPU operator execution. Regressions are retained.
See docs/optimization.md and raw results for successful/failed configurations. OpenVINO and pruning
are unexecuted optional routes, not claimed achievements.

## Software, tests and reproducibility

The package separates detection, geometry, calibration, visualization, input/output, data conversion
and experiment scripts. The CLI rejects missing models and wrong class mappings, releases video/camera
resources in finally blocks, and supports headless operation. JSON uses finite values and null for
unavailable distances; video timestamps use media time and webcam timestamps use elapsed capture time.
An actual roadwork clip is inferred; source attribution is in data/samples/README.md. No fake screenshots
or detector outputs are generated. Only individually checked CC BY stop photos are bundled as examples;
ND-licensed raw/mosaic imagery is excluded from distribution.

Tests cover arithmetic, invalid inputs, camera scaling, width/combined estimation, reference calibration,
ground-ray intersection, synthetic chessboard calibration, conversion, leakage, structured output and
real backend inference when models are available. Final counts are in results/test_report.txt and JUnit XML.
Ruff formatting/lint and dependency checks are recorded. See docs/reproducibility.md for commands and the
clean-checkout outcome. Model SHA256 and provenance are in models/model_manifest.json. No remote hosted
checkpoint is invented; weights accompany the local submission archive.

## Extra credit, limits and remaining actions

Stereo disparity-depth and epipolar constraints are derived in docs/geometry.md; no real stereo data
are claimed. Ground-plane ray intersection is unit tested but not CLI enabled or physically validated.
Homography demonstrations, optical flow, tracking and temporal smoothing are deferred. No optional
feature is claimed merely because a possible interface was discussed.

Main limits: small/source-confounded data, missing cross-vocabulary labels, sparse stop signs, no
negative-only scenes, assumed geometry, no physical distance experiment, blocked CUDA and untested
actual edge hardware. See docs/limitations.md. Improve annotations/data before enlarging the model;
then physically calibrate, collect measured-distance scenes and benchmark on the intended device.

Contact details were confirmed in chat: Anantharaman T S; tsar0705; anantharaaman.ts@gmail.com;
8778921236. Public contact inclusion was approved. GitHub publication still needs the requested final
confirmation, remote upload and release-artifact verification; no recruiter email was sent.

Final submission verdict: **{readiness}**, because the required GitHub upload is not yet completed
and the candidate annotation/assessment review remains outstanding. Local technical results above are
independent of that publication status. See docs/requirements_traceability.md.

## References

- BDD100K: https://bdd-data.berkeley.edu/ and https://github.com/bdd100k/bdd100k
- ROADWork, Ghosh et al., ICCV 2025: https://www.cs.cmu.edu/~roadwork/ and https://github.com/anuragxel/roadwork-dataset
- COCO, Lin et al., ECCV 2014: https://cocodataset.org/
- YOLO train/export: https://docs.ultralytics.com/modes/train/ and https://docs.ultralytics.com/modes/export/
- PyTorch install: https://pytorch.org/get-started/locally/
- OpenCV calibration: https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html
- ORT quantization: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
"""
    Path("docs/technical_report.md").write_text(body, encoding="utf-8")
    readme = f"""# NavSight

**Edge-Optimized Object Detection and Geometric Distance Estimation for Robotic Navigation**

ERIC Robotics technical assignment by **Anantharaman T S**. A modular YOLO11n pipeline for cones,
temporary barriers and stop signs, with pinhole depth, image/video/webcam inference, structured output,
camera calibration, real transfer-learning/evaluation evidence and CPU deployment comparisons.

**Status:** local prototype with documented limitations. GitHub publication is pending; this is not a
safety-certified navigation/control system. Public-image metre estimates use assumed intrinsics/sizes.

![Actual BDD prediction](results/predictions/bdd_cone/prediction.jpg)

Actual fine-tuned inference; approximate depth, not measured physical distance. BDD100K/ROADWork
attribution and restrictions: [notices](THIRD_PARTY_NOTICES.md). [Video output](results/demo/boston/prediction.mp4).

## Measured results

Held-out detection: {metric_text}. {epochs} completed fine-tuning epochs on CPU.

{classes}

{table}

{comparison_text}

GPU FPS: **unmeasured** â€” Windows application control blocked the CUDA PyTorch build. The driver alone
does not establish CUDA availability. [Raw evidence](results/gpu_blocker.txt). Physical distance accuracy
is unvalidated. [Full report](docs/technical_report.md), [benchmark method/results](results/benchmarks/benchmark_report.md).

## Quick start

Python 3.14 was tested on Windows. Use a virtual environment; install CPU PyTorch first, then pinned
dependencies and the package. Other Python 3.11+ systems are not claimed as locally tested.

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip install -e . --no-deps
python main.py infer --source data/samples/bdd_cone.jpg --model models/best.pt --output results/example
```

Weights are supplied in the local submission ZIP under models/best.pt and best.onnx, with
[SHA256/provenance](models/model_manifest.json). They are excluded from ordinary Git. If reviewing a
source-only checkout, obtain the supplied archive or reproduce training; no external download URL is
claimed. The local CPU environment reused preinstalled CPU PyTorch; application-control restrictions
can affect a fresh wheel installation. See the [reproduction and clean-checkout notes](docs/reproducibility.md).

```bash
python main.py infer --source input.mp4 --model models/best.onnx --device cpu --output results/video
python main.py infer --source 0 --model models/best.pt --device cpu --show --output results/webcam
```

Image output: prediction.jpg + detections.json. Video/webcam: prediction.mp4 + timestamped JSONL.
Use --camera and --dimensions to supply measured camera/object profiles. --imgsz, --conf and --iou
control inference. Model format selects PyTorch/ONNX automatically. Headless saving is default.

## Dataset and transfer learning

Standard BDD100K labels cannot be relabeled wholesale as the requested classes. This project genuinely
uses 368 BDD100K images with ROADWork's extra cone/barrier/barricade annotations, plus 69 COCO explicit
stop-sign images. [Provenance](data/sources.yaml), [mapping](data/class_mapping.yaml), [strategy](docs/dataset_strategy.md).

{counts}

The 75/15/10 grouped, source-stratified split uses seed 42 and SHA256 deduplication. No near-duplicate
candidates were found by the configured dHash scan. Label completeness, source/class confounding and
only eight stop-sign test boxes limit generalization. COCO's original validation subset is resplit for
this local experiment; these are not official COCO benchmark scores.

```bash
python scripts/download_datasets.py
python scripts/prepare_dataset.py
python scripts/validate_dataset.py
python scripts/check_near_duplicates.py
python scripts/train.py --epochs 1 --imgsz 320 --batch 4 --name smoke --device cpu
python scripts/train.py --epochs 20 --imgsz 320 --batch 8 --freeze 10 --name finetune --device cpu
python scripts/evaluate.py --device cpu
python scripts/export_model.py
python scripts/compare_backends.py
python scripts/quantize_model.py
python scripts/evaluate.py --model models/navsight_int8.onnx --device cpu --name int8_test
```

YOLO11n initializes official COCO weights; a smoke run precedes substantive adaptation. The first ten
layers are frozen to fit CPU constraints. AdamW, mild geometric/HSV augmentation and validation-based
checkpoint selection are used. [Training curves](results/figures/training_curves.png),
[confusion matrix](results/evaluation/pytorch_test/confusion_matrix.png), [failure analysis](results/evaluation/error_analysis.md).
Raw datasets and unneeded checkpoints are not redistributed. [Colab workflow](notebooks/training_colab.ipynb) is prepared, not executed.

## Geometry and calibration

Optical-axis depth **Z = fy H / h** (or fx W / w). Focal length is pixels, physical dimensions metres,
and box dimensions source pixels. Intrinsics scale with full-frame resizing; detector letterbox padding
is restored before geometry. Camera-frame range is separately computed from the selected box centre.
Unknown size, occlusion, truncation and pose can bias estimates. Detector confidence is not distance confidence.

```bash
python scripts/calibrate_camera.py calibration_images --columns 9 --rows 6 --square-m 0.025
python scripts/evaluate_distance.py
python scripts/evaluate_distance.py --csv measured_distances.csv
```

The first distance command validates synthetic arithmetic only. Use independently measured ground truth
for the CSV command. Default intrinsics/dimensions are examples, not physical calibration. [Derivation,
capture procedure, uncertainty and stereo theory](docs/geometry.md).

## Architecture and layout

```mermaid
flowchart LR
 A[Image / video / webcam] --> B[Undistort / letterbox]
 B --> C[Fine-tuned YOLO11n: PyTorch or ONNX]
 C --> D[NMS / original-coordinate boxes]
 D --> E[Geometric depth / range / status]
 E --> F[Overlay and JSON / JSONL]
```

src/navsight contains detection, geometry, calibration, rendering and pipeline modules. scripts contains
repeatable data/training/evaluation/export/quantization/benchmark/audit tools. configs holds documented
camera, object and experiment settings. tests, results, docs and notebooks contain verification/evidence.
The stack is Python, PyTorch, Ultralytics, OpenCV, NumPy, ONNX Runtime, PyYAML, Matplotlib, pytest and Ruff.
Pinned tested dependencies and a measured Windows dependency closure are included. [Detailed architecture](docs/architecture.md).

## Optimization and verification

```bash
python scripts/benchmark_suite.py
python scripts/benchmark.py --device cpu --name pytorch_cpu
python scripts/benchmark.py --model models/best.onnx --device cpu --name onnx_cpu
python scripts/benchmark.py --model models/navsight_int8.onnx --device cpu --name int8_cpu
python scripts/analyze_errors.py
python -m pytest -v
python -m ruff check src scripts tests main.py
python scripts/verify_submission.py
```

Benchmarks separate backend-forward, predict and full geometry/annotation timings, with matched four-thread
CPU settings, warmed execution and recorded latency distributions. Accuracy is re-evaluated after export
and quantization. INT8 calibration uses training data only. [Optimization report](docs/optimization.md),
[test log](results/test_report.txt), [submission verifier](results/submission_verification.json).

Optional extras: stereo/epipolar theory documented; ground-plane ray intersection unit tested. Homography
demo, optical flow, temporal smoothing/tracking, ROS 2, Docker and actual edge-device deployment are deferred.
CI is provided for lightweight tests; remote GitHub Actions execution is not claimed.

## Review before submission

{readiness}: GitHub upload/release verification and candidate annotation/assessment review remain.
Physical calibration and GPU/target-device measurements are documented limitations. Do not use this pipeline
to control a robot without independent validation. [Limitations](docs/limitations.md), [requirements traceability](docs/requirements_traceability.md),
[reproduction/publishing commands](docs/reproducibility.md), [interview guide](docs/interview_preparation.md), [email draft](docs/submission_email.txt).

## License, references and contact

Source and derived YOLO model obligations: [AGPL-3.0](LICENSE), subject to separate [third-party/data notices](THIRD_PARTY_NOTICES.md).
BDD100K data are restricted to the stated research/not-for-profit terms unless separately licensed;
COCO photographs retain individual licenses. Selected example credits: [data/samples](data/samples/README.md).
References: [BDD100K](https://github.com/bdd100k/bdd100k), [ROADWork](https://github.com/anuragxel/roadwork-dataset),
[COCO](https://cocodataset.org/), [Ultralytics](https://docs.ultralytics.com/), [OpenCV calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html),
[ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).

Name: **Anantharaman T S**  
GitHub: [tsar0705](https://github.com/tsar0705)  
Email: anantharaaman.ts@gmail.com  
Phone: 8778921236

The candidate confirmed these contact details and approved their public inclusion. The work used AI
assistance; the candidate must verify assessment rules, understand the implementation and defend the results.
"""
    Path("README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
