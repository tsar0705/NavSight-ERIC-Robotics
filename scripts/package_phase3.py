"""Build corrected delivery without mutating Phase 1/2 evidence or archiving ZIPs."""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    phase = Path("results/phase3")
    old = Path("NavSight_ERIC_Robotics_Phase2_Verified_Submission.zip")
    assert sha(old) == "95d21fa371b04d71cbddce37ce33252b7e99b31f39f64817424a580e33b671a0"
    assert (
        sha("NavSight_ERIC_Robotics_Submission.zip")
        == "44e372feef125234f3650dfff766150287adb3a82a2ba20cc15d22013d0c8818"
    )
    files = {Path(name) for name in subprocess.check_output(["git", "ls-files"], text=True).splitlines()}
    for folder in (phase, Path("docs/assets")):
        files.update(p for p in folder.rglob("*") if p.is_file())
    for folder in (Path("models"), Path("models/baseline_v1"), Path("models/phase2")):
        files.update(folder.glob("*.pt"))
        files.update(folder.glob("*.onnx"))
    for name in ("b_highres_frozen", "c_highres_unfrozen", "d_expanded"):
        files.add(Path(f"models/phase2/candidates/{name}_best.pt"))
    files = {
        p
        for p in files
        if p.is_file()
        and p.suffix != ".zip"
        and not any(
            part.startswith(".venv")
            or part in {"raw", "processed", "v2", "weights", "__pycache__", "runtime", "smoke", "release"}
            for part in p.parts
        )
        and not p.name.startswith(("train_batch", "val_batch"))
        and p.name
        not in {"package_final.log", "package_candidate.log", "git_stage.log", "package_phase3.log"}
        and p.as_posix()
        not in {
            "results/phase2/archive_verification.json",
            "results/phase2/dataset/new_training_contact.jpg",
            "results/phase3/archive_verification.json",
        }
    }
    required = (
        "README.md",
        "docs/final_submission_audit.md",
        "docs/submission_email_final.txt",
        "docs/release_plan.md",
        ".github/workflows/ci.yml",
        "scripts/download_release_models.py",
        "THIRD_PARTY_NOTICES.md",
        "results/phase3/independent_evidence_audit.json",
        "models/phase2/model_manifest.json",
    )
    assert all(Path(name) in files for name in required)
    archive = Path("NavSight_ERIC_Robotics_Final_Submission.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(files):
            z.write(path, path.as_posix())
    models = json.loads(Path("models/phase2/model_manifest.json").read_text())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for item in models["artifacts"]:
            assert hashlib.sha256(z.read(item["path"])).hexdigest() == item["sha256"]
        baseline = json.loads(z.read("results/baseline_v1/snapshot_manifest.json"))
        for item in baseline["models"]:
            assert hashlib.sha256(z.read(item["path"])).hexdigest() == item["sha256"]
    release = Path("release")
    release.mkdir(exist_ok=True)
    checksums = [f"{sha(archive)}  {archive.name}"]
    checksums.extend(f"{item['sha256']}  {Path(item['path']).name}" for item in models["artifacts"])
    (release / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n")
    report = dict(
        status="PASS",
        archive=archive.name,
        bytes=archive.stat().st_size,
        sha256=sha(archive),
        files=len(files),
        crc_check="PASS",
        selected_model_hashes="PASS",
        baseline_hashes="PASS",
        previous_archives_preserved=True,
        exact_extracted_smoke="PENDING",
        detached_checksums="release/SHA256SUMS.txt",
        exclusions="ZIPs, environments, full raw datasets/caches, training mosaics, unused weights, machine runtime files, recursive archive-verification/checksum files",
    )
    (phase / "archive_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
