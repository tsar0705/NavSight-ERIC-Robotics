"""Package reviewed source and evidence, excluding datasets/caches and source mosaics."""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path.cwd().resolve()
    phase = Path("results/phase2")
    models = sorted(Path("models/phase2").glob("*.pt")) + sorted(Path("models/phase2").glob("*.onnx"))
    assert len(models) == 3, "Selected PT, FP32 ONNX and mixed INT8 ONNX required"
    manifest = dict(
        artifacts=[dict(path=p.as_posix(), sha256=digest(p), bytes=p.stat().st_size) for p in models],
        selection="results/phase2/selection.json",
        license="AGPL-3.0-or-later; upstream obligations apply",
    )
    Path("models/phase2/model_manifest.json").write_text(json.dumps(manifest, indent=2))
    files = {Path(p) for p in subprocess.check_output(["git", "ls-files"], text=True).splitlines()}
    for folder in (Path("models"), phase):
        files.update(p for p in folder.rglob("*") if p.is_file())
    files = {
        p
        for p in files
        if p.exists()
        and p.is_file()
        and p.suffix != ".zip"
        and not any(
            part in {"raw", "processed", "v2", "weights", "__pycache__", "runtime", "smoke"}
            or part.startswith(".venv")
            for part in p.parts
        )
        and not p.name.startswith(("train_batch", "val_batch"))
        and p.name != "gpu_smoke_best.pt"
        and p.name not in {"package_final.log", "package_candidate.log", "git_stage.log"}
        and p.as_posix()
        not in {"results/phase2/archive_verification.json", "results/phase2/dataset/new_training_contact.jpg"}
    }
    assert all(p.resolve().is_relative_to(root) for p in files)
    archive = Path("NavSight_ERIC_Robotics_Final_Submission.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(files):
            z.write(p, p.as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        baseline = json.loads(z.read("results/baseline_v1/snapshot_manifest.json"))
        for item in baseline["models"]:
            assert hashlib.sha256(z.read(item["path"])).hexdigest() == item["sha256"]
        selection = json.loads(z.read("results/phase2/selection.json"))
        for item in selection["candidates"].values():
            assert hashlib.sha256(z.read(item["path"])).hexdigest() == item["sha256"]
        for item in manifest["artifacts"]:
            assert hashlib.sha256(z.read(item["path"])).hexdigest() == item["sha256"]
        for required in (
            "README.md",
            "docs/model_improvement_report.md",
            "docs/phase2_completion_report.md",
            "notebooks/NavSight_GPU_Training_and_Benchmarking.ipynb",
            "results/phase2/dataset/manifest_v2.json",
        ):
            assert required in z.namelist(), required
    report = dict(
        status="PASS",
        archive=archive.name,
        bytes=archive.stat().st_size,
        sha256=digest(archive),
        files=len(files),
        crc_check="PASS",
        selected_model_hashes="PASS",
        original_zip_unchanged=digest(Path("NavSight_ERIC_Robotics_Submission.zip"))
        == "44e372feef125234f3650dfff766150287adb3a82a2ba20cc15d22013d0c8818",
        exclusions=[
            "Full datasets",
            "virtual environments",
            "training/validation source mosaics",
            "unneeded training weights",
            "machine runtime YAMLs",
            "secrets",
            "smoke temporary outputs",
        ],
    )
    assert report["original_zip_unchanged"]
    (phase / "archive_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
