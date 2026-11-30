"""Fetch published model assets and verify against the tracked model manifest."""

import argparse
import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", default="tsar0705/NavSight-ERIC-Robotics")
    parser.add_argument("--tag", default="v1.0.0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "models/phase2/model_manifest.json").read_text())
    try:
        for item in manifest["artifacts"]:
            target = root / item["path"]
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError(f"Refuse to overwrite conflicting model: {target}")
                print(f"Already verified: {target.name}")
                continue
            url = f"https://github.com/{args.repository}/releases/download/{urllib.parse.quote(args.tag, safe='')}/{target.name}"
            request = urllib.request.Request(url, headers={"User-Agent": "NavSight-model-download"})
            with urllib.request.urlopen(request, timeout=120) as response:
                content = response.read(item["bytes"] + 1)
            if len(content) != item["bytes"] or hashlib.sha256(content).hexdigest() != item["sha256"]:
                raise ValueError(f"Release asset size/hash mismatch: {target.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            print(f"Downloaded and verified: {target.name}")
    except (urllib.error.URLError, ValueError) as error:
        parser.exit(2, f"Model retrieval failed: {error}. A verified published release is required.\n")


if __name__ == "__main__":
    main()
