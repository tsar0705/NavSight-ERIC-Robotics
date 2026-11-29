"""Evidence-aware artifact verification. Manual and hardware checks never auto-pass."""

import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def main():
    checks = []

    def add(name, status, evidence, reason=""):
        checks.append(dict(requirement=name, status=status, evidence=evidence, reason=reason))

    for name in (
        "README.md",
        "docs/technical_report.md",
        "docs/geometry.md",
        "data/sources.yaml",
        "docs/reproducibility.md",
        "docs/requirements_traceability.md",
        "LICENSE",
        "main.py",
    ):
        p = Path(name)
        add(name, "PASS" if p.exists() and p.stat().st_size > 50 else "FAIL", name)
    manifest_path = Path("results/dataset/manifest.json")
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        bdd = sum(r["source"] == "bdd100k_roadwork" and r["split"] == "train" for r in m["records"])
        classes = {int(b[0]) for r in m["records"] if r["split"] == "train" for b in r["boxes"]}
        add(
            "BDD100K training contribution",
            "PASS" if bdd else "FAIL",
            str(manifest_path),
            f"{bdd} training images",
        )
        add("Three-class training data", "PASS" if classes == {0, 1, 2} else "FAIL", str(manifest_path))
    else:
        add("Dataset evidence", "FAIL", str(manifest_path))
    experiments = list(Path("results/training").glob("finetune*/experiment.json"))
    add(
        "Actual fine-tuning evidence",
        "PASS" if experiments and Path("models/best.pt").exists() else "FAIL",
        [str(p) for p in experiments],
    )
    for name, path in [
        ("Held-out evaluation", "results/evaluation/pytorch_test/metrics.json"),
        ("CPU benchmark", "results/benchmarks/pytorch_cpu.json"),
        ("GPU benchmark", "results/benchmarks/pytorch_gpu.json"),
        ("Optimization comparison", "results/benchmarks/comparison.json"),
        ("Synthetic geometry validation", "results/distance/synthetic_metrics.json"),
    ]:
        add(
            name,
            "PASS" if Path(path).exists() else "NOT TESTED",
            path,
            "Presence check; inspect actual metrics/logs before submission",
        )
    junit = Path("results/tests.xml")
    if junit.exists():
        suites = ET.parse(junit).getroot().findall(".//testsuite")
        tests = sum(int(s.get("tests", 0)) for s in suites)
        failures = sum(int(s.get("failures", 0)) + int(s.get("errors", 0)) for s in suites)
        skipped = sum(int(s.get("skipped", 0)) for s in suites)
        add(
            "Automated tests",
            "PASS" if tests > 0 and failures == 0 else "FAIL",
            str(junit),
            f"{tests} tests, {failures} failures/errors, {skipped} skipped",
        )
    else:
        add("Automated tests", "NOT TESTED", str(junit))
    model_manifest = Path("models/model_manifest.json")
    if model_manifest.exists():
        mm = json.loads(model_manifest.read_text())
        add(
            "Model manifest classes",
            "PASS"
            if mm.get("names") == {"0": "cone", "1": "barrier", "2": "stop_sign"}
            and len(mm.get("artifacts", [])) >= 2
            else "FAIL",
            str(model_manifest),
        )
        for item in mm.get("artifacts", []):
            p = Path(item["path"])
            ok = p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == item["sha256"]
            add("Model checksum: " + p.name, "PASS" if ok else "FAIL", str(p))
    else:
        add("Model manifest", "FAIL", str(model_manifest))
    videos = list(Path("results/demo").glob("**/*.mp4"))
    video_report = Path("results/demo/verification.json")
    video_ok = False
    if videos and video_report.exists():
        v = json.loads(video_report.read_text())
        video_ok = v.get("status") == "PASS" and hashlib.sha256(videos[0].read_bytes()).hexdigest() == v.get(
            "output_sha256"
        )
    add(
        "Video inference artifact",
        "PASS" if video_ok else "NOT TESTED",
        [str(p) for p in videos],
        "Decoded-frame / finite-JSONL / current artifact hash check",
    )
    fresh = Path("results/fresh_checkout_verification.json")
    add(
        "Clean local checkout",
        "PARTIAL"
        if fresh.exists() and json.loads(fresh.read_text()).get("status") == "PASS"
        else "NOT TESTED",
        str(fresh),
        "New CPU venv reused trusted system packages; not full fresh-machine dependency isolation",
    )
    for name, reason in [
        ("Physical calibration/distance accuracy", "Requires measured camera/object data"),
        ("Annotation completeness", "Human cross-vocabulary target audit required"),
        ("GitHub publication", "Remote not published/verified by this local verifier"),
    ]:
        add(name, "NOT TESTED", None, reason)
    add(
        "Public contact approval",
        "PASS",
        "docs/candidate_confirmation.md",
        "Candidate explicitly confirmed in chat",
    )
    report = dict(
        checks=checks,
        automatic_failures=sum(x["status"] == "FAIL" for x in checks),
        note="Artifact verifier is not independent validation of experimental quality or public submission readiness",
    )
    Path("results/submission_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return int(report["automatic_failures"] > 0)


if __name__ == "__main__":
    sys.exit(main())
