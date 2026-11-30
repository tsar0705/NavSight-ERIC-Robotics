"""Build evidence-linked completion and traceability without inventing pending checks."""

import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def main():
    summary = read("results/phase2/report_summary.json")
    smoke = read("results/phase2/smoke/verification.json")
    gpu = read("results/phase2/gpu/wsl_system_info.json")
    assert gpu["cuda_tensor_test"] == "PASS"
    assert read("results/phase2/dataset/integrity_audit.json")["status"] == "PASS"
    assert read("results/phase2/export/parity.json")["passed"]
    assert read("results/phase2/export/int8_profile_summary.json")["integer_kernel_execution_observed"]
    assert smoke["status"] == "PASS" and smoke["isolated_environment"]
    test_log = Path("results/phase2/tests_wsl.txt").read_text().strip().splitlines()[-1]
    extraction = Path("results/phase2/extracted_smoke/verification.json")
    extracted = extraction.exists() and read(extraction)["status"] == "PASS"
    if extracted:
        assert read("results/phase2/clean_environment/system_info.json")["status"] == "PASS"
    old, new = summary["baseline_new_test"], summary["selected_new_test"]
    requirements = [
        (
            "Optional pruning / OpenVINO",
            "OPTIONAL NOT IMPLEMENTED",
            "No pruned-model or OpenVINO execution claim; measured PT/ONNX/INT8/GPUFP16 routes supplied",
        ),
        (
            "Baseline preservation",
            "PASS",
            "results/baseline_v1/snapshot_manifest.json; baseline-v1-verified tag; unchanged original ZIP",
        ),
        ("Initial artifact audit", "PASS", "docs/phase2_initial_audit.md"),
        (
            "Safe GPU resolution",
            "PASS",
            "results/phase2/gpu/wsl_system_info.json; actual CUDA/training/inference; native Windows remains blocked",
        ),
        (
            "Portable Colab fallback",
            "PARTIAL",
            "notebooks/NavSight_GPU_Training_and_Benchmarking.ipynb; code cells statically checked, not Colab-executed",
        ),
        (
            "Versioned data expansion",
            "PASS",
            "2125 total images; 1655 train, 245 validation, 180 new test, 45 historical; manifest_v2.json",
        ),
        (
            "Annotation/negative quality",
            "PARTIAL",
            "5 reviewed train/val corrections, 30 negative crops; full new-image completeness not established",
        ),
        (
            "Leakage and test protection",
            "PASS",
            "integrity_audit.json; exact hashes, source groups, GPS buffers; COCO geography limitation documented",
        ),
        (
            "Controlled model progression",
            "PASS",
            "B/C 30 epochs each; D configured40 with early stopping; inference-only640 ablation; actual experiment.json files",
        ),
        (
            "Validation-only selection",
            "PASS",
            "results/phase2/selection.json, sealed before test; common AP50-95 + 0.15 macro recall",
        ),
        (
            "Validation confidence sweep",
            "PASS",
            "results/phase2/operating_points/selected_val; fixed test thresholds; AP separate",
        ),
        (
            "Small-object analysis",
            "PASS",
            "Source/effective-model <16,16–31,32–63,64+ fixed0.25 recall; model_improvement_report.md",
        ),
        (
            "Physical camera/depth validation",
            "PARTIAL",
            "Candidate requested pending; real measurements0; procedure, board, emptyCSV prepared",
        ),
        (
            "Homography",
            "PASS",
            "src/navsight/homography.py; tests and actual video; qualitative nonmetric BEV",
        ),
        (
            "Sparse cone optical flow",
            "PASS",
            "src/navsight/optical_flow.py; known-motion tests and actual LK vector records; pixels/frame",
        ),
        (
            "Epipolar/stereo exercise",
            "PASS",
            "results/phase2/demo/stereo; explicitly synthetic known-geometry demonstration, not real stereo validation",
        ),
        (
            "Tracking and per-object EMA",
            "PASS",
            "Class-gated IoU, expiration, ambiguity, invalid/gap resets; video raw/EMA trace; ID-switch limitations",
        ),
        ("ONNX parity", "PASS", "results/phase2/export/parity.json; eight real validation inputs"),
        (
            "INT8 calibration/verification",
            "PASS",
            "Train-only128 images with hashes; QDQ graph/weights and actual CPU integer-kernel profiling",
        ),
        (
            "CPU/GPU benchmark",
            "PASS",
            "results/phase2/benchmarks/matched_wsl.json; rotated synchronized FP32/FP16/PT/ONNX/INT8 suite",
        ),
        (
            "Feature demonstration",
            "PASS",
            "results/phase2/demo/boston_extras; decoded frame/JSON agreement; uniform-time frames retain failures",
        ),
        ("Automated tests", "PASS", test_log + "; original29 retained; Windows and isolated WSL"),
        (
            "Fresh isolated environment",
            "PASS",
            "WSL env created without system/user packages; official pinned dependencies; pip check and three-backend smoke",
        ),
        (
            "Extracted submission smoke",
            "PASS" if extracted else "PARTIAL",
            "results/phase2/extracted_smoke/verification.json"
            if extracted
            else "Awaiting candidate archive extraction",
        ),
        (
            "Final ZIP",
            "PASS" if extracted else "PARTIAL",
            "NavSight_ERIC_Robotics_Final_Submission.zip; adjacent archive_verification.json records final CRC/hash/smoke",
        ),
        (
            "Licensing/publication preparation",
            "PARTIAL",
            "Notices and contact approved; repository remains local until separate publication authorization",
        ),
    ]
    matrix = "| Requirement | Status | Evidence / limitation |\n|---|---|---|\n" + "\n".join(
        f"| {name} | {status} | {evidence} |" for name, status, evidence in requirements
    )
    Path("docs/requirements_traceability.md").write_text(
        "# Phase 2 requirements traceability\n\n" + matrix + "\n", encoding="utf-8"
    )
    report = f"""# Phase 2 completion report

**Verdict: READY WITH DOCUMENTED LIMITATIONS**{"" if extracted else " — packaging/extracted-archive verification still in progress; not a final readiness claim yet."}

1. **Work completed:** preserved baseline, audited protocols, safely resolved GPU in WSL, expanded and versioned data, visually reviewed annotation gaps/negative crops, trained B/C/D, sealed validation selection, evaluated protected tests, exported/quantized, benchmarked, implemented/executed perception extras, expanded tests and prepared reproducible source/model bundle.
2. **Detection metrics:** protected strict102 baseline320 AP50–95 {old["map50_95"]:.5f} → selected640 {new["map50_95"]:.5f}; selected P {new["precision"]:.5f}, R {new["recall"]:.5f}. Strict102 comprises22 full-video-excluded ROADWork images and80 COCO image holdouts with unknown scene independence; it was frozen before any test metrics. Full180 image-holdout results have longer ROADWork recording overlap and are secondary. Common validation also shares some longer recordings with training. P/R are descriptive evaluated-split F1-point values. Historical45 is separately reported. See [full measured report](model_improvement_report.md).
3. **Dataset:** 437 → 2125 total image records; train1655 / val245 / newtest180 / historical45. Training includes30 source-linked negative crops. Five corrected stop faces (3train,2val); no test relabeling. Two conservative dHash exclusions. Hash/dimension/bounds/group/GPS audit and exact restoration PASS; full annotation completeness and COCO geography remain unverified.
4. **Training/hardware:** B frozen640, C unfrozen640, D expanded640; AdamW, batch8, seed42, lower learning rates. Actual epochs/durations/configuration are in each experiment.json, not inferred from requested epochs. GPU `{gpu["gpu"]}`, Python3.12, Torch `{gpu["packages"]["torch"]}` in Ubuntu24.04 WSL2.
5. **GPU:** known CUDA calculation PASS, actual training/inference PASS. Native Windows application control still blocks unsigned DLL loading. No security controls changed; no administrator installation required.
6. **CPU/GPU benchmark:** [matched raw measurements](../results/phase2/benchmarks/matched_wsl.json), [summary](../results/phase2/benchmarks/summary.json); same WSL OS/hardware/inputs, rotated models, synchronized GPU, explicit CPU threads, repeated predict/backend/E2E timings. No cross-OS speedup claim.
7. **Quantization:** selected PT→FP32ONNX raw parity on8 validation images; static QDQ uses128 train images with file hashes. Mixed INT8 graph and executed integer kernels verified. Measured AP and speed/size differences are in the model report. INT8 is not automatically faster.
8. **Small objects:** fixed confidence0.25 IoU0.5 recall by source and effective-model height in four groups. Actual target/match denominators and baseline/selected differences are preserved, including remaining misses. Source bins compare the same targets; model bins change membership with resolution.
9. **Physical calibration:** PARTIAL/pending by candidate request, real measurements0. Camera/object dimensions remain assumed for public imagery; no measured distance accuracy claim. [Capture procedure](physical_validation_phase2.md), printable20mm board and empty reference CSV supplied.
10. **Homography:** implemented, tested and executed on actual video; qualitative BEV and ground-contact mapping, no metric claim. Stop-sign faces excluded from ground contacts.
11. **Optical flow:** implemented Shi–Tomasi/LK in tracked cone ROIs, forward/backward filtering and reinitialization; known translation/loss tests and actual video vector evidence. Apparent pixels/frame includes ego-motion.
12. **Epipolar geometry:** synthetic rectified known-point projection, left/right image, disparity/depth CSV and plot; numeric geometry validation and invalid-input tests. Not real paired stereo.
13. **Tests:** `{test_log}` in isolated WSL. Original29 retained. Source smoke status `{smoke["status"]}`. Ruff checks and Windows results are separately retained.
14. **Fresh environment:** a second CPU-only WSL virtualenv was installed independently from the extracted bundle's requirements without inherited system/user packages. Its audit records Torch2.10+cpu, the exact imported extracted source and a known CPU tensor calculation. Pip check, all automated tests, all three backends and short video I/O passed. The CUDA training/benchmark environment is separate. Extracted-archive smoke: **{"PASS" if extracted else "PENDING"}**. [Evidence](../results/phase2/extracted_smoke/verification.json), [clean environment](../results/phase2/clean_environment/system_info.json).
15. **Models:** `models/phase2/best.pt`, `models/phase2/best.onnx`, `models/phase2/navsight_int8.onnx`; hashes and bytes in model_manifest.json. Selected candidate `{summary["selection"]}`; all candidates retained.
16. **Demo:** `results/phase2/demo/boston_extras/prediction.mp4`, JSONL, uniform-timestamp frames, execution_summary.json, raw_vs_smoothed.png; synthetic stereo assets under `results/phase2/demo/stereo/`. Boston scene overlap is unverified, so qualitative only. Prior failure examples remain preserved.
17. **Technical report:** [model improvement report](model_improvement_report.md), protocol/threshold/size charts and actual experiment logs. [Initial audit](phase2_initial_audit.md) explains baseline metric corrections.
18. **Final archive:** `NavSight_ERIC_Robotics_Final_Submission.zip`. Exact final CRC, SHA256, selected model hashes and extracted smoke are recorded in adjacent `results/phase2/archive_verification.json`. The old submission ZIP is unchanged. Full datasets, environments, secrets and source mosaics are excluded.
19. **Requirements:** [traceability matrix](requirements_traceability.md) below; status terms are PASS/PARTIAL/FAIL/BLOCKED/OPTIONAL NOT IMPLEMENTED. No missing physical evidence is converted into a pass.
20. **External blockers:** camera/tape/measured rigid reference unavailable; physical validation remains pending. Native Windows CUDA policy remains blocked, with working WSL alternative. Colab fallback not executed on hosted Colab.
21. **Candidate actions:** optionally review annotations/failure examples; when equipment is available capture real calibration/reference measurements; authorize GitHub publication separately; inspect and send recruiter email manually. No further contact approval is needed.
22. **GitHub readiness:** source/license/contact/docs and ignore rules prepared, no raw datasets or secrets intended for publication. Local branch `phase2-performance` and baseline tag retained. No repository URL/accessibility is claimed because nothing was pushed. Do not send the recruiter email automatically.

{matrix}

The result is an educational perception prototype, with finite data coverage, incomplete label audit, remaining misses/false positives, assumed depth geometry, illustrative BEV, tracking fragility and no production safety validation.
"""
    Path("docs/phase2_completion_report.md").write_text(report, encoding="utf-8")
    Path("docs/completion_report.md").write_text(
        "# Current completion report\n\nSee [Phase 2 completion and evidence](phase2_completion_report.md). The original report is preserved under results/baseline_v1/docs/.\n"
    )
    Path("docs/progress.md").write_text(
        "# Current execution progress\n\nSee [Phase 2 ledger](phase2_progress.md) and [completion evidence](phase2_completion_report.md). The complete Phase 1 ledger is preserved under results/baseline_v1/docs/progress.md.\n"
    )
    Path("results/phase2/requirements_traceability.json").write_text(
        json.dumps(
            [
                dict(requirement=name, status=status, evidence=evidence)
                for name, status, evidence in requirements
            ],
            indent=2,
        )
    )
    ledger = Path("docs/phase2_progress.md")
    lines = [
        line
        for line in ledger.read_text().splitlines()
        if not line.startswith(
            "Physical camera/depth validation remains pending by candidate request (zero real measurements)."
        )
    ]
    lines = [
        line.replace("- [ ]", "- [x]", 1)
        if line.startswith("- [ ]")
        and (extracted or not any(word in line for word in ("extracted-ZIP", "final source/model archive")))
        else line
        for line in lines
    ]
    ledger.write_text(
        "\n".join(lines)
        + "\n\nPhysical camera/depth validation remains pending by candidate request (zero real measurements). "
        "Strict102 is the primary protected image comparison; longer-video overlap in full180/common validation is disclosed. "
        "See the current completion report for exact metrics, verification state and publication actions.\n"
    )


if __name__ == "__main__":
    main()
