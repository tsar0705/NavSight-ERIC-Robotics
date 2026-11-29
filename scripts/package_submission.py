"""Package tracked source plus explicitly selected experiment/model artifacts."""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


def main():
    root = Path.cwd().resolve()
    files = {Path(p) for p in subprocess.check_output(["git", "ls-files"], text=True).splitlines()}
    files.update(Path("models").glob("*.pt"))
    files.update(Path("models").glob("*.onnx"))
    for run in (Path("results/training/finetune"), Path("runs/detect/results/training/smoke")):
        if run.exists():
            for p in run.iterdir():
                if p.is_file() and p.suffix in (".json", ".csv", ".yaml", ".png"):
                    files.add(p)
    archive = root / "NavSight_ERIC_Robotics_Submission.zip"
    files = {
        p
        for p in files
        if p.exists()
        and p.is_file()
        and p.suffix != ".zip"
        and p.as_posix() != "results/archive_verification.json"
        and not p.name.startswith(("train_batch", "val_batch"))
    }
    for p in files:
        if not p.resolve().is_relative_to(root):
            raise ValueError(f"Artifact outside project root: {p}")
        if any(
            part.startswith(".venv") or part in ("raw", "processed", ".git", "__pycache__")
            for part in p.parts
        ):
            raise ValueError(f"Excluded directory unexpectedly tracked: {p}")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(files):
            z.write(p, p.as_posix())
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"Archive CRC failure: {bad}")
        manifest = json.loads(z.read("models/model_manifest.json"))
        for item in manifest["artifacts"]:
            if hashlib.sha256(z.read(item["path"])).hexdigest() != item["sha256"]:
                raise ValueError(f"Packaged model hash mismatch: {item['path']}")
    report = dict(
        path=archive.name,
        bytes=archive.stat().st_size,
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        files=len(files),
        crc_check="PASS",
        model_hashes="PASS",
        exclusions=[
            "raw/processed datasets",
            "virtual environments",
            "secrets",
            "unneeded checkpoints",
            "ND-source training/validation mosaics",
        ],
    )
    Path("results/archive_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
