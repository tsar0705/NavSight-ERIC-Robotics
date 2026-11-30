"""Verify and extract a fresh final-bundle smoke checkout within ignored workspace data."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("NavSight_ERIC_Robotics_Final_Submission.zip"))
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    destination = args.destination.resolve()
    assert destination.is_relative_to((Path.cwd() / "data/raw").resolve())
    if destination.exists():
        raise ValueError("Use a new extraction directory; preserve prior smoke evidence")
    with zipfile.ZipFile(args.archive) as z:
        assert z.testzip() is None
        for name in z.namelist():
            assert (destination / name).resolve().is_relative_to(destination)
            assert not Path(name).is_absolute() and ".." not in Path(name).parts
        manifest = json.loads(z.read("models/phase2/model_manifest.json"))
        for item in manifest["artifacts"]:
            assert hashlib.sha256(z.read(item["path"])).hexdigest() == item["sha256"]
        z.extractall(destination)
    report = dict(
        status="PASS",
        archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        extracted_to=str(destination),
        selected_model_hashes="PASS",
        crc_check="PASS",
    )
    (destination / "extraction_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
