"""Build submission documentation from completed evidence; missing inputs fail loudly."""

import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(Path(path).read_text())


def metrics(name):
    return read(f"results/phase2/evaluation/{name}/metrics.json")


def metric_row(name, record):
    return f"| {name} | {record['precision']:.4f} | {record['recall']:.4f} | {record['map50']:.4f} | {record['map50_95']:.4f} |"


def main():
    out = Path("results/phase2/figures")
    out.mkdir(parents=True, exist_ok=True)
    selection = read("results/phase2/selection.json")
    dataset = read("results/phase2/dataset/manifest_v2.json")
    audit = read("results/phase2/dataset/integrity_audit.json")
    bench = read("results/phase2/benchmarks/matched_wsl.json")
    quant = read("results/phase2/export/quantization.json")
    training_hashes = {
        row["filename"]: row["image_sha256"] for row in dataset["records"] if row["split"] == "train"
    }
    assert quant["calibration_split"] == "train" and quant["samples"] == 128
    assert all(training_hashes.get(name) == digest for name, digest in quant["calibration_sha256"].items())
    parity = read("results/phase2/export/parity.json")
    profile = read("results/phase2/export/int8_profile_summary.json")
    assert read("results/phase2/benchmarks/runtime_precision.json")["status"] == "PASS"
    demo = read("results/phase2/demo/boston_extras/execution_summary.json")
    operating = read("results/phase2/operating_points/selected_val/metrics.json")
    shutil.copy2(
        "results/phase2/operating_points/selected_val/thresholds.yaml", "configs/phase2/class_thresholds.yaml"
    )
    selected = metrics("selected_strict102")
    baseline = metrics("baseline320_strict102")
    historical = metrics("selected_historical")
    baseline_historical = metrics("baseline_320_historical")
    names = {"0": "cone", "1": "barrier", "2": "stop_sign"}
    header = "| Configuration | Precision | Recall | AP50 | AP50–95 |\n|---|---:|---:|---:|---:|\n"
    validation = header + "\n".join(
        metric_row(name, info["metrics"]) for name, info in selection["candidates"].items()
    )
    test = header + "\n".join(
        [
            metric_row("Baseline 320, strict102", baseline),
            metric_row("Baseline 640, strict102", metrics("baseline640_strict102")),
            metric_row("Selected 640, strict102", selected),
            metric_row("Baseline 320, full image180", metrics("baseline_320_newtest")),
            metric_row("Selected 640, full image180", metrics("selected_newtest")),
            metric_row("Baseline 320, historical", baseline_historical),
            metric_row("Selected 640, historical", historical),
        ]
    )
    per_class = (
        "| Class | Baseline new-test AP50–95 | Selected AP50–95 | Selected recall |\n|---|---:|---:|---:|\n"
    )
    for cls, name in names.items():
        old, new = baseline["per_class"][cls], selected["per_class"][cls]
        per_class += f"| {name} | {old['map50_95']:.4f} | {new['map50_95']:.4f} | {new['recall']:.4f} |\n"
    bench_table = "| Backend / resolution | Predict FPS | E2E FPS | Predict mean / p95 ms | Model MB |\n|---|---:|---:|---:|---:|\n"
    bench_summary = {}
    latency_table = "| Backend | Scope | Mean ms | Median ms | P95 ms |\n|---|---|---:|---:|---:|\n"
    for name, record in bench["results"].items():
        samples = np.concatenate([t["samples_ms"] for t in record["predict"]])
        end = np.concatenate([t["samples_ms"] for t in record["end_to_end"]])
        values = dict(
            predict_fps=1000 / float(samples.mean()),
            e2e_fps=1000 / float(end.mean()),
            predict_mean_ms=float(samples.mean()),
            predict_p95_ms=float(np.percentile(samples, 95)),
            model_mb=record["model_bytes"] / 1e6,
        )
        bench_summary[name] = values
        for scope in ("backend_forward", "predict", "end_to_end"):
            timings = np.concatenate([trial["samples_ms"] for trial in record[scope]])
            latency_table += f"| {name} | {scope} | {timings.mean():.2f} | {np.median(timings):.2f} | {np.percentile(timings, 95):.2f} |\n"
        bench_table += f"| {name} / {record['options']['imgsz']} | {values['predict_fps']:.2f} | {values['e2e_fps']:.2f} | {values['predict_mean_ms']:.2f} / {values['predict_p95_ms']:.2f} | {values['model_mb']:.2f} |\n"
    Path("results/phase2/benchmarks/summary.json").write_text(json.dumps(bench_summary, indent=2))
    cpu, onnx, int8 = (bench_summary[k] for k in ("pt_cpu_fp32", "onnx_cpu_fp32", "onnx_cpu_int8"))
    gpu32, gpu16 = (bench_summary[k] for k in ("pt_gpu_fp32", "pt_gpu_fp16"))
    tradeoffs = (
        f"ONNX FP32 / PT CPU predict throughput: {onnx['predict_fps'] / cpu['predict_fps']:.3f}×. "
        f"INT8 / ONNX FP32 throughput: {int8['predict_fps'] / onnx['predict_fps']:.3f}×; "
        f"INT8 serialized-size reduction vs ONNX FP32: {100 * (1 - int8['model_mb'] / onnx['model_mb']):.2f}%. "
        f"GPU FP16 / GPU FP32 predict throughput: {gpu16['predict_fps'] / gpu32['predict_fps']:.3f}×. "
        "These are measured ratios for this suite, not hardware-independent expectations."
    )
    fastest_cpu = max(
        ("pt_cpu_fp32", "onnx_cpu_fp32", "onnx_cpu_int8"), key=lambda name: bench_summary[name]["predict_fps"]
    )
    recommendation = (
        f"Measured CPU throughput choice: **{fastest_cpu}** on this hardware at640. "
        "Use the table's accuracy/size trade-offs for deployment constraints; INT8's smaller file is not evidence of a speedup. "
        "GPU FP16 trades a measured validation accuracy difference for its measured latency; no power/energy benefit is claimed without a power measurement."
    )
    accuracies = {
        "pt_cpu_fp32": metrics("selected_pt_cpu_val")["map50_95"],
        "onnx_cpu_fp32": metrics("best_onnx_val")["map50_95"],
        "onnx_cpu_int8": metrics("navsight_int8_onnx_val")["map50_95"],
        "pt_gpu_fp32": selection["candidates"][selection["selected"]]["metrics"]["map50_95"],
        "pt_gpu_fp16": metrics("selected_fp16_val")["map50_95"],
    }
    figure, ax = plt.subplots(figsize=(10, 5))
    for index, (name, accuracy) in enumerate(accuracies.items()):
        value = bench_summary[name]
        ax.scatter(
            value["predict_fps"],
            accuracy,
            s=value["model_mb"] * 45,
            color="#268f81" if "gpu" in name else "#486eab",
            alpha=0.65,
        )
        ax.annotate(
            f"{name}\nAP {accuracy:.4f}, {value['model_mb']:.2f} MB",
            (value["predict_fps"], accuracy),
            xytext=((-145 if "gpu" in name else 5), [42, 15, -35, 42, -35][index]),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set(
        xscale="log",
        xlabel="Matched predict FPS (log scale)",
        ylabel="Common validation AP50–95",
        title="Selected model at 640 pixels; bubble area tracks serialized MB",
        ylim=(0, 0.55),
    )
    ax.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(out / "accuracy_speed_size.png", dpi=160)
    plt.close(figure)
    sizes = "| Space / height | Baseline320 matches / targets | Recall | Selected640 matches / targets | Recall |\n|---|---:|---:|---:|---:|\n"
    old_size = read("results/phase2/operating_points/baseline_newtest_320_strict102/metrics.json")[
        "fixed_025"
    ]["size_recall"]
    new_size = read("results/phase2/operating_points/selected_newtest_strict102/metrics.json")["fixed_025"][
        "size_recall"
    ]
    old_h = read("results/phase2/operating_points/baseline_historical_320/metrics.json")["fixed_025"][
        "size_recall"
    ]["source"]
    new_h = read("results/phase2/operating_points/selected_historical/metrics.json")["fixed_025"][
        "size_recall"
    ]["source"]
    historical_small = (
        f"On the unchanged historical45, source-height <32px matches at confidence0.25 changed from "
        f"{old_h['<16']['matched'] + old_h['16-31']['matched']} to {new_h['<16']['matched'] + new_h['16-31']['matched']} "
        f"of {new_h['<16']['targets'] + new_h['16-31']['targets']} targets. "
        "This remains weak distant-object performance; the improvement does not solve small-object misses."
    )
    fixed_result = read("results/phase2/operating_points/selected_newtest_strict102/metrics.json")
    deployed_table = "| Class | Validation threshold | TP | FP | FN | Precision | Recall | F1 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    for cls, name in names.items():
        counts = fixed_result["selected"]["per_class"][cls]
        deployed_table += f"| {name} | {operating['thresholds'][cls]:.2f} | {counts['tp']} | {counts['fp']} | {counts['fn']} | {counts['precision']:.3f} | {counts['recall']:.3f} | {counts['f1']:.3f} |\n"
    for space in ("source", "model"):
        for bucket in ("<16", "16-31", "32-63", "64+"):
            a, b = old_size[space][bucket], new_size[space][bucket]
            sizes += f"| {space} / {bucket} px | {a['matched']} / {a['targets']} | {a['recall']:.3f} | {b['matched']} / {b['targets']} | {b['recall']:.3f} |\n"
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for cls, name in names.items():
        thresholds = [float(t) for t in operating["sweep"]]
        axes[0].plot(
            thresholds, [operating["sweep"][str(t)][cls]["precision"] for t in thresholds], label=name
        )
        axes[1].plot(thresholds, [operating["sweep"][str(t)][cls]["recall"] for t in thresholds], label=name)
    for ax, label in zip(axes, ("Precision", "Recall")):
        ax.set(xlabel="Confidence threshold (validation only)", ylabel=label, ylim=(0, 1.03))
        ax.legend()
        ax.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(out / "validation_threshold_sweep.png", dpi=160)
    plt.close(figure)
    figure, ax = plt.subplots(figsize=(8, 4))
    values = [baseline["map50_95"], metrics("baseline640_strict102")["map50_95"], selected["map50_95"]]
    ax.bar(
        ["Baseline 320", "Baseline 640 inference", "Selected 640"],
        values,
        color=["#78879b", "#a5b8cf", "#258c80"],
    )
    ax.set(
        ylabel="New-test AP50–95",
        ylim=(0, 1),
        title="Protected 102-image subset; ROADWork source videos excluded from train/val",
    )
    for index, value in enumerate(values):
        ax.text(index, value + 0.02, f"{value:.3f}", ha="center")
    figure.tight_layout()
    figure.savefig(out / "new_test_comparison.png", dpi=160)
    plt.close(figure)
    runs = {
        name: read(f"results/phase2/training/{name}/experiment.json")
        for name in ("b_highres_frozen", "c_highres_unfrozen", "d_expanded")
    }
    train_text = "\n".join(
        f"- {name}: {r['completed_epochs']} epochs, {r['training_duration_seconds']:.2f} s, freeze {r['arguments']['freeze']}, LR {r['arguments']['lr0']}, data `{r['arguments']['data']}`."
        for name, r in runs.items()
    )
    report = f"""# NavSight Phase 2 model improvement report

Selected candidate: **{selection["selected"]}**, sealed on common validation AP50–95 + 0.15 × macro recall. No test metric selected the checkpoint or confidence thresholds. On the protected **102-image subset**, AP50–95 changed from **{baseline["map50_95"]:.4f}** (baseline 320) to **{selected["map50_95"]:.4f}** (selected 640), a change of **{100 * (selected["map50_95"] - baseline["map50_95"]):+.2f} percentage points**. Resolution and data/training changes both contribute; the inference-only 640 ablation is reported separately.

## Preserved baseline and protocol

Tag `baseline-v1-verified` preserves commit `34bcafc`. Original models, reports, predictions, metrics and hashes remain under `models/baseline_v1/` and `results/baseline_v1/`. The original submission ZIP is unchanged. Original matched-square historical AP50–95 was 0.2986792. Earlier rectangular-preprocessing numbers must not be mixed with it.

All current AP evaluations use square letterboxing, batch one and the same pinned Ultralytics 8.4.220. P/R in the table use the evaluated split's smoothed mean-F1 point; they are descriptive, not the deployed thresholds. AP sweeps confidence. Fixed-threshold IoU-0.5 matching is reported independently. Candidate checkpoints within training runs use Ultralytics validation fitness; cross-run selection uses the explicitly recorded common-validation score.

## Data

V1 had 437 images (327 train, 65 validation, 45 test). V2 has {sum(c["images"] for c in dataset["counts"].values())} images: {dataset["counts"]["train"]["images"]} train, 245 validation, 180 new test and 45 historical test. Training boxes: cone 2422, barrier 1928, stop sign 615. Thirty training images are reviewed derived negatives, not new independent scenes. Five missing stop-sign faces were added only to original train/validation images after visual review; eight model-proposed faces were rejected. Review is explicitly Codex visual inspection, with candidate review recommended, not a claimed human annotation audit.

Added sources are the author's main ROADWork release (cone, barricade/barrier) and COCO train2017 stop signs. Composite ROADWork category 50 is excluded. Original class/source confounding is reduced, not eliminated: cones/barriers and most stop signs still originate from different source distributions. Selected annotation completeness is not established for all new photos; small occluded objects can remain unlabeled.

The original 45-image test is byte-identical, but historical failures influenced development, so it is not called a fresh holdout. New test selection preceded candidate inspection. Expanded ROADWork splits use distinct recording/30-second groups and GPS buffers; measured minimum cross-split distances are {audit["roadwork_minimum_cross_split_gps_metres"]}. COCO lacks verified scene/geography metadata. Exact hashes and cross-split dHash exclusions provide heuristic leakage protection, not proof of independence. Two dHash candidates were conservatively excluded, not asserted to be confirmed duplicates. Manifest images/labels, dimensions, bounds, groups and protected test hashes passed audit; 2125 pairs were independently restored byte-exactly.

## Training and GPU

All candidates retain the same YOLO11n architecture: 2,605,369 loaded parameters and 2,597,537 after runtime convolution/BatchNorm fusion, verified in CPUFP32, GPUFP32 and GPUFP16. Fusion is not pruning. Actual forward input shapes are batch1×3×640×640. Runtime parameter/input dtype observations are recorded independently of filename/configuration labels.

Raw source-label records contain identical duplicate boxes. Ultralytics' loader removed92 train,3 validation and24 full-test duplicates. Effective unique training boxes are cone2406, barrier1852, stop615; validation388/194/99; full-test359/179/91. Raw manifest counts above preserve source provenance rather than claiming all records are independent objects. Fixed-threshold scoring applies the same float32 normalized-row deduplication before matching, so duplicates do not inflate false negatives. Labels and protected historical hashes are not rewritten. The audit is `duplicate_annotation_audit.json`; historical labels contain no duplicate rows.

Existing Ubuntu 24.04 WSL2 resolved CUDA safely. An isolated Python 3.12 environment, Torch 2.10.0+cu128 and RTX 3050 6 GB passed a known CUDA matrix calculation and actual training/inference. No Windows security controls were changed. Native Windows DLL loading remains blocked. GPU evidence is in `results/phase2/gpu/wsl_system_info.json`; dependency lock and install/run logs are retained.

{train_text}

Runs use 640 pixels, batch 8, AdamW, seed 42, deterministic mode, mosaic 0.5, 2-epoch low-bias warmup and training-only augmentation. B freezes ten layers; C and D unfreeze all trainable layers at lower LR. D starts from the better B/C original-validation score. This is a controlled progression, not an exhaustive hyperparameter search; expanded data and further optimization are not causally isolated.

## Common validation selection

{validation}

## Sealed test results

The full 180-image holdout is image-disjoint, GPS-buffered and uses different 30-second groups, but some longer ROADWork source videos overlap training/validation. Before any test evaluation, `strict_recording_holdout.json` was committed to exclude every ROADWork test video ID present in either training or validation, across all sequences/time bins. The resulting strict102 contains22 ROADWork images and80 COCO images. It is a subset, not102 additional images. No model or test metrics defined it. COCO scene/geography remains unknown; only the ROADWork portion has verified full-video exclusion. The small22-image ROADWork portion limits statistical confidence. Common validation still shares longer recordings with training, a limitation of selection. Full180 results are secondary and clearly labeled, not presented as recording-independent.

{test}

{per_class}

![New test comparison](../results/phase2/figures/new_test_comparison.png)

## Operating point and small objects

Deployed-threshold results on strict102 (IoU0.5), distinct from the AP tables:

{deployed_table}

Class thresholds were selected by per-class validation F1 on a predeclared grid (ties choose higher confidence): `{operating["thresholds"]}`. Test thresholds are fixed. The raw per-image predictions, full sweep, TP/FP/FN and source/model-height strata are saved under `results/phase2/operating_points/`. Lowering confidence can increase recall and false positives; it does not change standard AP into a fixed-point metric.

The following compares fixed confidence 0.25, IoU ≥0.5 on strict102. Source-height groups compare the same targets. Effective model-height groups change membership when resolution changes, so their denominators differ; model heights exclude letterbox padding. Full180 size scores are also retained as secondary evidence.

{sizes}

{historical_small}

![Validation confidence sweep](../results/phase2/figures/validation_threshold_sweep.png)

## Export and quantization

Selected artifacts are `models/phase2/best.pt`, `best.onnx`, and `navsight_int8.onnx`. Eight real validation images passed raw pre-NMS FP32 tensor parity (`{parity["passed"]}`; rtol/atol 1e-3). ONNX and FP16 validation AP are recorded independently. Static ORT QDQ calibration uses {quant["samples"]} training-only images with exact deployment letterboxing. Graph checks verify QuantizeLinear/DequantizeLinear and signed INT8 weights. Actual integer-kernel execution observed: **{profile["integer_kernel_execution_observed"]}**, ops `{profile["integer_kernel_events"]}`. The graph is mixed precision, not all-INT8; this is runtime operator evidence, not assembly-level ISA inspection. Quantization accuracy/speed tradeoffs must be assessed from measured values rather than the filename.

Backend validation AP50–95: PT {selection["candidates"][selection["selected"]]["metrics"]["map50_95"]:.5f}; ONNX FP32 {metrics("best_onnx_val")["map50_95"]:.5f}; ONNX INT8 {metrics("navsight_int8_onnx_val")["map50_95"]:.5f}; GPU FP16 {metrics("selected_fp16_val")["map50_95"]:.5f}.

## Matched CPU/GPU deployment benchmark

Matched strict102 export accuracy: ONNX FP32 AP50–95 {metrics("best_onnx_strict102")["map50_95"]:.5f}, INT8 {metrics("navsight_int8_onnx_strict102")["map50_95"]:.5f}; change {100 * (metrics("navsight_int8_onnx_strict102")["map50_95"] - metrics("best_onnx_strict102")["map50_95"]):+.3f} percentage points. This accuracy check does not change the sealed checkpoint or calibration data.

`runtime_precision.json` records forward pre-hook observations of actual640 input tensor dtype/device and model parameter dtypes for CPUFP32, GPUFP32 and GPUFP16, independently of configuration labels.

{bench_table}

{tradeoffs}

{recommendation}

![Measured accuracy, speed and size](../results/phase2/figures/accuracy_speed_size.png)

{latency_table}

Same WSL OS, hardware, decoded validation inputs and four CPU threads; 15 warmups, {bench["iterations"]} timed calls × 3 trials per scope, rotated model order, GPU synchronization, passive pools and ORT spinning disabled. Predict includes preprocessing, model, NMS and CPU result transfer. E2E adds geometry and annotation, excludes video I/O and optional extras. Backend-forward timings use actual preprocessed tensors and are separately recorded. FPS here is 1000 / pooled mean latency; p95 uses pooled samples. Model MB is serialized bytes/1e6; PT checkpoints store half weights but CPU runtime is FP32. Baseline 320 and 640 timings isolate resolution cost. Original Windows baseline throughput is historical and is not used for same-OS speedup claims. Laptop clocks, thermal state and background load limit repeatability; do not extrapolate to other edge hardware.

## Perception extensions and physical distance

Concrete retained failure: the uniform-time frame at about6 seconds (frame180) has zero reported detections despite visible cones around the truck. This is a qualitative visual observation, not exhaustively annotated video recall. Better later frames and higher aggregate AP do not remove this failure. Dense frames can also crowd annotation labels; the separate feature preview uses at most six detections for readability, while the full prediction sequence and uniform timestamps remain available.

Actual Boston execution decoded {demo["decoded_video_frames"]} frames and produced {demo["jsonl_frames"]} JSONL records. Homography frames: {demo["frames_with_homography"]}; flow frames: {demo["frames_with_flow"]}; accepted LK vectors: {demo["total_valid_lk_vectors"]}; tracking IDs: {demo["tracked_ids"]}. `results/phase2/demo/boston_extras/` contains video, uniform-time failure-preserving frames, JSON and raw/EMA trace. Source-scene overlap with main ROADWork training is unverified; the video is qualitative, never held-out accuracy evidence.

Homography validates quadrilaterals and renders an illustrative BEV with cone/barrier ground contacts. It is not metric ground calibration; raised stop-sign faces are excluded. Sparse cone flow uses tracked ROIs, Shi–Tomasi features, pyramidal LK and forward/backward rejection/reinitialization. Vectors are apparent pixels/frame including ego-motion, not obstacle velocity. Class-gated IoU tracking avoids ambiguous association and expires tracks; IDs can fragment/switch. Per-track EMA resets on invalid depths and missed frames; jitter reduction adds lag and does not establish physical accuracy. Smoothing trace statistics: `{demo["smoothing_trace"]}`.

The stereo demo is explicitly synthetic rectified known-geometry projection, with actual disparity/depth CSV, plot, stereo image and numeric validation under `results/phase2/demo/stereo/`. No BDD image pair is claimed to be calibrated stereo. Tests cover known depth and nonphysical disparities.

Physical calibration and distance ground-truth validation remain **PENDING by candidate request** because equipment is unavailable. No measured MAE/MAPE is claimed. Assumed-intrinsics/object-height estimates, uncertainty sensitivity intervals and reliability flags remain visible. A printable 20-mm-square board, empty measurement CSV and capture procedure are supplied. Homography, synthetic stereo and smoother traces do not substitute for real distance validation.

## Verification, reproduction and remaining limits

A second CPU-only environment was installed independently from the extracted bundle's pinned requirements, without inherited system/user packages. Its actual imported source is inside the extraction; pip check, all automated tests, selected PT/ONNX/INT8 CPU inference and short video I/O passed. `results/phase2/clean_environment/` contains the environment audit and exact CPU-profile lock; full install and extracted smoke transcripts are retained. This is independent of the CUDA training/benchmark environment. To reproduce from an extracted root, use `bash scripts/verify_clean_environment.sh "$HOME/.venvs/navsight-reproduction" "$PWD"` with a previously nonexistent environment path.

Original 29 tests are retained; new tests cover geometry validation, LK translation/loss, class-gated tracking/EMA, ambiguity, video dimensions, stereo, threshold matching and nested config paths. Exact final test and extracted-ZIP verification records are in the completion report. The WSL environment was created without inherited packages and installed official pinned dependencies. `scripts/phase2_smoke.py` checks source import location, pip consistency, tests, all three inference backends and three-frame video I/O. The portable Colab notebook is supplied and statically validated, but not claimed as Colab-executed.

This remains an educational perception prototype: finite source coverage, incomplete label audit, unknown COCO geographic independence, small-object misses, sign false positives, uncalibrated real distance, illustrative BEV, fragile IoU identities and no safety certification. No autonomous control deployment is claimed. GitHub publication and recruiter email sending remain candidate actions; the repository stays local.
"""
    Path("docs/model_improvement_report.md").write_text(report, encoding="utf-8")
    Path("models/phase2/model_card.md").write_text(
        f"""# NavSight selected model

Selected candidate: {selection["selected"]}. Three classes:0 cone,1 barrier/barricade,2 stop_sign. YOLO11n transfer learning from official COCO weights; source/code obligations AGPL-3.0-or-later and upstream Ultralytics terms apply. Dataset/media rights remain separate.

Input: batch-one RGB square640 letterboxing, pixel normalization0–1. Use shared Ultralytics preprocessing/NMS; output boxes restore source coordinates. Checkpoint stores half weights; CPU PT runtime is FP32. FP32ONNX fixed640 opset17 and mixed-INT8QDQ exports are supplied. Quantization calibration uses128 training-only images, not validation/test.

Training/validation/historical/newimage splits and source licenses are in results/phase2/dataset/manifest_v2.json. Model selection used common validation AP50–95+0.15×macro recall; thresholds use per-class validation F1. Strict102 primary comparison excludes full ROADWork source videos from train/validation, with only22 ROADWork images and80 COCO image holdouts whose scene independence is unknown. Full180 shares some longer recordings and is secondary. Historical45 informed development. Selected strict102 AP50–95:{selected["map50_95"]:.5f}; descriptive evaluated-split P:{selected["precision"]:.5f},R:{selected["recall"]:.5f}.

Intended use: educational offline perception and deployment experiments. No safety-certified autonomous navigation/control use. Remaining errors include small/occluded misses, sign false positives, source/domain limitations and incomplete annotation audit. Distance is a separate assumed-geometry estimate, not a learned/calibrated depth model. Physical validation remains pending. BEV is qualitative, LK includes ego-motion, IoU IDs can switch and EMA adds lag.

See docs/model_improvement_report.md for actual training durations, full metrics, size groups, backend accuracy and matched performance measurements. Model hashes/bytes are in model_manifest.json. The final ZIP supplies weights; Git intentionally excludes binary checkpoints. Publication and release-asset hosting require separate candidate authorization.
""",
        encoding="utf-8",
    )
    Path("docs/technical_report.md").write_text(
        "# NavSight technical report — Phase 2\n\nThe current measured report is [Model improvement report](model_improvement_report.md).\n\nThe complete Phase 1 report is preserved at [baseline report](../results/baseline_v1/docs/technical_report.md).\n",
        encoding="utf-8",
    )
    Path("results/phase2/report_summary.json").write_text(
        json.dumps(
            dict(
                selection=selection["selected"],
                baseline_new_test=baseline,
                selected_new_test=selected,
                baseline_historical=baseline_historical,
                selected_historical=historical,
                benchmark_summary=bench_summary,
                physical_validation="PENDING",
            ),
            indent=2,
        )
    )
    print("Generated measured Phase 2 model report and figures")


if __name__ == "__main__":
    main()
