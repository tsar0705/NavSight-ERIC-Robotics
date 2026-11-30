"""Reconcile supporting repository docs with the completed Phase 2 evidence."""

import json
from pathlib import Path


def main():
    summary = json.loads(Path("results/phase2/report_summary.json").read_text())
    documents = {
        "architecture.md": """# Architecture

```mermaid
flowchart LR
    Input[Image / video / webcam] --> Camera[Scale camera model / optional undistortion]
    Camera --> Detector[Shared square letterbox + PT / ONNX / mixed INT8 + NMS]
    Detector --> Threshold[Validation-selected class thresholds]
    Threshold --> Geometry[Pinhole depth + range + reliability flags]
    Geometry --> Track[Optional class-gated IoU IDs + per-track EMA]
    Track --> Flow[Optional sparse cone LK vectors]
    Flow --> View[Annotation + optional illustrative BEV]
    View --> Output[Media + JSON / JSONL]
```

`detector.py` shares preprocessing/NMS across backends and rejects an unexpected class mapping. `distance_estimator.py` keeps optical depth distinct from slant range and signals small/truncated/assumed-geometry cases. `tracking.py` conservatively associates same-class boxes; `temporal_filter.py` resets invalid or interrupted estimates. `optical_flow.py` checks forward/backward feature consistency in tracked cone ROIs. `homography.py` validates source/destination quads and maps only cone/barrier ground contacts.

Optional features default off. Video output uses the actual visualization dimensions, including the side-by-side BEV. Processing FPS includes enabled processing/drawing before caption rendering; benchmark E2E excludes media I/O and optional extras. Stream state resets for each input. No module converts apparent pixel flow into physical velocity, and illustrative BEV coordinates are not metres.

Experiment scripts write versioned artifacts under results/phase2 and models/phase2. Dataset paths are resolved from project roots; WSL native caches verify manifest image/annotation hashes before use. See the [model report](model_improvement_report.md) for actual metrics and limits.
""",
        "dataset_strategy.md": """# Dataset strategy

V1 (437 images) remains preserved. V2 has 2125 records: train1655, validation245, newtest180, historical45. The original test images and labels are byte-identical. Historical test observations informed development, so the new 180-image test was selected before candidate inspection and evaluated only after validation sealed model and thresholds.

The expansion selects author ROADWork cones, barricades and barriers and COCO train2017 stop signs. ROADWork category50 is a composite warning graphic, not accepted as a stop face. New ROADWork recording/30-second groups are split-disjoint and use a 150m GPS exclusion buffer. COCO image IDs and exact/dHash checks provide limited duplicate protection; scene/geographic independence is unverified.

Five missing stop faces were visually reviewed in original train/validation only. Of13 pretrained proposals,8 were rejected; none became ground truth automatically. Thirty train-only non-STOP sign crops were reviewed, linked to source groups and bundled under BDD research restrictions. Review is Codex visual inspection, with candidate review recommended. Full new-image label completeness is not established.

`results/phase2/dataset/manifest_v2.json` stores image/label hashes, exact annotation text, boxes, sources, GPS/groups, licenses and corrections. `selection_v2.json` preserves preselected downloads. Integrity audit checks all2125 image/annotation pairs, bounds, groups and protected45. Two cross-split dHash candidates were conservatively excluded; these are heuristic candidates, not confirmed duplicates. The exact restore was executed successfully.

Run `python scripts/restore_phase2_dataset.py --download` for the bounded public-source restore. Full data and source mosaics are excluded from Git/ZIP. Per-image COCO rights and BDD restrictions remain separate from code licensing. See [notices](../THIRD_PARTY_NOTICES.md) and [measured report](model_improvement_report.md).
""",
        "evaluation.md": """# Evaluation protocol

Candidate selection uses common v2 validation AP50–95 +0.15×macro recall; the selection record is sealed before test. Confidence thresholds use per-class validation F1 only. Test is never used for checkpoint/threshold decisions. Historical45 and new180 results are clearly separated. AP evaluations use pinned Ultralytics, square letterboxing and batch one; standard AP sweeps confidence.

Ultralytics P/R use each evaluated split's smoothed mean-F1 point. They are descriptive metrics and do not specify deployed thresholds. Fixed-threshold scoring separately greedily matches class-aware predictions in confidence order at IoU≥0.5, one match per target; duplicate detections count as false positives. Raw predictions and the complete validation grid are retained. Tests cover duplicate matching and class separation.

Small-object recall at confidence0.25 is stratified by source and effective-model height: <16,16–31,32–63,64+ px. Effective height equals source height×input-size/max(source-width,source-height), excluding padding. Source bins compare the same targets; model bins change membership across resolutions. Count denominators accompany recall. Source annotations can be incomplete, especially for small/occluded objects.

ONNX raw tensor parity and FP16/INT8 validation AP are checked independently. Runtime graph/kernel evidence is separate from filename/model-size claims. Matched deployment timings rotate backend order, synchronize CUDA, fix CPU threads and save repeated latency samples. See [measured results](model_improvement_report.md); original Phase1 protocol corrections are in [initial audit](phase2_initial_audit.md).
""",
        "optimization.md": """# Deployment optimization

The measured suite compares baseline320/640 PT CPU with selected640 PT CPU, FP32ONNX CPU, mixed-INT8ONNX CPU and GPU PT FP32/FP16. Raw repeated timings, backend-forward samples and options are under `results/phase2/benchmarks/`. All run in the same WSL environment on the same laptop and decoded validation inputs. Original Windows timings remain historical; do not combine them into same-OS speedup ratios.

ONNX is fixed-shape batch-one640, opset17. Eight real validation inputs check decoded pre-NMS tensor parity. Static ORT QDQ uses128 training-only images and exact deployment letterboxing; file hashes are recorded. Signed per-channel INT8 weights, QDQ nodes and actual integer runtime kernels are verified. The graph retains floating-point operations, and integer execution does not establish all-INT8 or a particular assembly ISA. INT8 may save storage without improving latency.

GPU FP16 validation AP is measured before interpreting its throughput. PT stored checkpoint dtype is distinct from runtime dtype. Predict includes preprocessing/NMS/CPU output, backend-forward excludes preprocessing/NMS, and E2E adds geometry/drawing but excludes optional extras and video I/O. Warmups, samples, p95, repetitions, model bytes and thread policies are recorded. Laptop power/thermal/background variation limits generalization. [Actual measured table](model_improvement_report.md).
""",
        "limitations.md": """# Remaining limitations

- Physical camera/depth validation remains pending by candidate request: no equipment or real measurements. Intrinsics and public-image class dimensions are assumed; no measured MAE/MAPE is claimed.
- New labels are source annotations with a bounded visual audit, not exhaustive verified ground truth. Small/occluded objects may be missing. Thirty negative crops are derived training examples, not independent scenes.
- Source/class confounding is reduced, not eliminated. COCO scene/geographic independence is unknown; dHash is heuristic. GPS/scene buffering applies to the new main ROADWork splits, not an invented geographic guarantee for old BDD/COCO.
- Historical test observations influenced development. New test selection precedes model inspection and is kept separate. Boston demonstration scene overlap is unverified; video is qualitative only.
- Small-object misses, occlusions, sign false positives and domain shift remain. Uniform timestamp examples preserve mistakes; AP/P/R do not imply safe autonomous operation.
- Homography is illustrative and nonmetric; raised sign faces are excluded from ground contacts. LK vectors are apparent pixels/frame including ego-motion. Stereo exercise is synthetic, not calibrated real stereo.
- IoU tracking can fragment/switch IDs. Conservative ambiguity handling sacrifices continuity. EMA adds lag, resets on invalid/gap cases, and cannot improve physical calibration.
- Native Windows CUDA DLL loading remains blocked; safe isolated WSL training/inference works. Colab notebook is supplied but not hosted-Colab-executed. Laptop benchmarks do not predict Jetson/RaspberryPi performance.
- This is an educational perception prototype, without safety certification, planning/control integration or production reliability validation. GitHub publication and recruiter email sending remain candidate-controlled.
""",
        "environment_report.md": """# Verified Phase 2 environment

Existing Ubuntu24.04 WSL2, Python3.12.3, isolated virtualenv `/home/dell/.venvs/navsight-phase2-gpu`, include-system-site-packages=false. Official PyPA virtualenv zipapp avoided an administrator/apt installation. Official Torch2.10.0+cu128 and torchvision0.25.0+cu128, pinned project requirements and dev tools were installed independently. CUDA12.8, RTX3050 6GB LaptopGPU. A known CUDA matrix calculation returned2097152 exactly, followed by actual smoke training and B/C/D training/inference. No Windows security policy changes.

Native Windows application-control events3077 blocked unsigned Torch DLLs. That limitation remains; WSL provides the verified alternative. Windows `.venv-cpu` inherits trusted CPU Torch and is not presented as the independent environment. Independent verification uses the newly created isolated WSL environment and extracted source import checks.

Machine-readable evidence: `results/phase2/gpu/wsl_system_info.json`, exact `requirements-wsl-lock.txt`, package/install/run logs and Windows CodeIntegrity records. Fresh source/ZIP smoke executes pip check, original+new tests, selected PT/ONNX/INT8 CPU inference and short video I/O. See [completion](phase2_completion_report.md).
""",
        "reproducibility.md": """# Reproduction

Use the README installation commands in a new Python3.12 Linux/WSL environment. Install official CPU or CUDA Torch first, pinned requirements/dev dependencies and editable source; run pip check and pytest. The local WSL environment was created without inherited system packages; exact installed versions are locked under results/phase2/gpu.

The final ZIP contains selected/candidate/baseline weights, source, evidence, versioned annotation metadata, samples and30 reviewed BDD negative crops. Full datasets and source mosaics are excluded. Accept source terms and run `python scripts/restore_phase2_dataset.py --download` to restore v2 with exact image/label hashes. Exact annotation text preserves Windows/Linux newline bytes. Conflicting files or changed source hashes are refused. `python scripts/audit_phase2_data.py` checks the restored manifest dataset.

The complete original-to-improved sequence is in run_phase2_stage1.sh and run_phase2_stage2.sh; run_phase2_final_measurements.sh performs extra baseline320 comparisons and exports/benchmarks/demo. Named run files refuse overwrite; preserve reference evidence and reproduce in a separate output checkout. Stage1 requires the original data/processed prepared by Phase1 acquisition/preparation. The Colab notebook restores v2 directly and retrains an independent expanded candidate from packaged C weights, without overwriting sealed local selection.

Native caches verify manifests before use and are regenerated per environment. Numeric training results can vary by hardware/library kernels despite fixed seed/deterministic settings. No hosted-Colab execution is claimed. For a bundle smoke: `PYTHONPATH=src PYTHONNOUSERSITE=1 python scripts/phase2_smoke.py`; it asserts the imported source is inside that bundle, runs pip check/tests/three backends and a three-frame repeated-sample video I/O exercise. This smoke is not a motion-accuracy measurement.

Review final artifact hashes, archive CRC and extracted smoke in results/phase2/archive_verification.json adjacent to the delivered ZIP. The original ZIP and tag remain unchanged. See [model report](model_improvement_report.md) for exact protocols, training durations and limitations.
""",
        "interview_preparation.md": """# Interview preparation

Explain the pipeline from shared square letterboxing/NMS to depth/reliability, optional class-gated IoU/EMA, cone LK and illustrative BEV. Distinguish optical depth from slant range; z=fH/h depends on calibrated intrinsics, measured object size, pose and box accuracy. No physical accuracy was measured here.

Use the actual [model report](model_improvement_report.md) for metrics, not remembered Phase1 numbers. Explain why inference-only upscaling is an ablation rather than guaranteed improvement; why validation seals model/threshold selection; why historical45 is separate from the new180; and why fixed-point recall differs from AP or evaluated-split mean-F1 P/R.

Describe bounded annotation review:13 pretrained stop proposals,5 accepted train/val faces,8 rejected;30 reviewed negative crops. No automatic pseudo-label ground truth. Explain source/class confounding, GPS groups/buffers and unknown COCO geographic independence.

For deployment, discuss raw ONNX parity, train-only QDQ calibration, mixed precision graph and actual integer-kernel evidence. Compare measured predict/backend/E2E scopes, CPU threads, GPU synchronization, FP16 accuracy and model storage/runtime dtypes. Avoid claiming INT8 is always faster.

Demonstrate actual video overlays and JSON. Explain LK ego-motion, homography nonmetric geometry, IoU ID switches, EMA lag/reset policy and synthetic stereo versus physical validation. State remaining misses/false positives and why this prototype is not production-safe autonomous control.
""",
    }
    for name, text in documents.items():
        if name in {"environment_report.md", "reproducibility.md"}:
            text += "\n## Second clean CPU environment\n\nA separate WSL virtualenv was installed from the extracted bundle's requirements with official Torch2.10.0+cpu/torchvision0.25.0+cpu, then all pinned project/dev dependencies. No system or user packages were inherited. Actual source imports resolved inside the extraction. Pip check, all automated tests, PT/ONNX/INT8 inference and three-frame video I/O passed. Actual versions and source path are in results/phase2/clean_environment/system_info.json; an exact CPU-profile package lock and full install transcript are retained. This is separate from the CUDA training/benchmark environment; no CPU-profile timing is mixed into the matched GPU suite.\n"
        if name in {"dataset_strategy.md", "evaluation.md", "reproducibility.md"}:
            text += "\nRaw source labels preserve duplicate annotation records for exact provenance. Ultralytics canonicalizes identical float32 rows at load (92 train,3 validation,24 full-test duplicates removed); fixed-threshold scoring uses the same rule. Effective unique boxes are recorded in results/phase2/dataset/duplicate_annotation_audit.json. Historical45 labels have no duplicates and remain byte-identical.\n"
        if name in {
            "dataset_strategy.md",
            "evaluation.md",
            "limitations.md",
            "reproducibility.md",
            "interview_preparation.md",
        }:
            text += "\n## Recording-overlap correction\n\nDistinct30-second groups and150m GPS buffers do not establish full-video independence. Some longer ROADWork videos overlap the original v2 training/validation/test image splits. Before any test evaluation, a strict102 subset was frozen and committed, excluding every ROADWork test source-video ID appearing in training or validation across all sequences/time bins. It contains22 ROADWork images plus80 COCO images; COCO scene independence remains unknown. This is a subset of180, not additional data. Strict102 is the primary protected comparison; full180 results are secondary with recording overlap disclosed. Common validation retains longer-video overlap with training. The small22-image ROADWork portion limits statistical confidence.\n"
        Path("docs", name).write_text(text, encoding="utf-8")
    new = summary["selected_new_test"]
    Path("docs/submission_email.txt").write_text(
        f"""DRAFT — candidate review and manual sending required
Subject: ERIC Robotics Assignment Submission — NavSight — Anantharaman T S

Dear ERIC Robotics Team,

Please find attached NavSight_ERIC_Robotics_Final_Submission.zip, containing the source, trained/exported models, actual experiments, demonstrations and technical report for my object detection and distance-estimation assignment.

The selected model achieved AP50–95 {new["map50_95"]:.4f} on a protected102-image subset, including22 ROADWork images with full source-video exclusion and80 COCO image holdouts with unknown scene independence. The report also shows the full180-image benchmark with its recording-overlap limitation, validation selection, historical tests and fixed-threshold recall. It includes matched CPU/GPU benchmarks, homography, optical flow, tracking and a synthetic stereo exercise. CUDA was verified safely in WSL. Physical distance validation remains pending; public-image distance estimates use assumed geometry.

Please start with README.md and docs/phase2_completion_report.md. GitHub publication has not yet been authorized, so no public repository link is claimed.

Regards,
Anantharaman T S
anantharaaman.ts@gmail.com
8778921236
GitHub profile: https://github.com/tsar0705
""",
        encoding="utf-8",
    )
    Path("docs/submission_checklist.md").write_text(
        "# Submission checklist\n\nSee [current completion and traceability](phase2_completion_report.md). Review the exact final archive verification adjacent to the ZIP. Physical validation remains pending. Candidate must separately authorize publication and manually review/send the draft email; no email was sent.\n"
    )


if __name__ == "__main__":
    main()
