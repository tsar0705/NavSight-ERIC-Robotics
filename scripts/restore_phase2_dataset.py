"""Restore exact versioned files, refusing source or annotation checksum drift."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from download_datasets import acquire_bdd, acquire_coco
from phase2_acquire import download_selected


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("data/v2"))
    args = parser.parse_args()
    manifest = json.loads(Path("results/phase2/dataset/manifest_v2.json").read_text())
    if args.download:
        raw = Path("data/raw")
        raw.mkdir(parents=True, exist_ok=True)
        acquire_bdd(raw)
        acquire_coco(raw)
        download_selected(
            json.loads(Path("results/phase2/dataset/selection_v2.json").read_text())["download_selection"]
        )
    for row in manifest["records"]:
        source = row["source"]
        if source == "bdd_reviewed_negative_crop":
            original = Path(row["review"]["bundled_image"])
        else:
            folder = {
                "bdd100k_roadwork": "bdd_images",
                "bdd100k": "bdd_images",
                "coco": "coco_images",
                "coco2017": "coco_images",
                "coco2017_val": "coco_images",
                "roadwork_main": "roadwork_main_images",
                "coco_train": "coco_train_images",
                "coco2017_train": "coco_train_images",
            }.get(source)
            if folder is None:
                raise ValueError(f"Unrecognized manifest source: {source}")
            name = row.get("original_filename", row["filename"].removeprefix(source + "_"))
            original = Path("data/raw") / folder / name
        expected = row.get("image_sha256", row.get("sha256"))
        if digest(original) != expected:
            raise ValueError(f"Image hash drift: {original}")
        image = args.root / "images" / row["split"] / row["filename"]
        label = args.root / "labels" / row["split"] / (Path(row["filename"]).stem + ".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        if image.exists() and digest(image) != expected:
            raise ValueError(f"Refuse to replace conflicting image: {image}")
        if not image.exists():
            shutil.copy2(original, image)
        content = row["annotation_text"].encode("utf-8")
        if hashlib.sha256(content).hexdigest() != row["annotation_sha256"]:
            raise ValueError("Manifest annotation text/hash disagree")
        if label.exists() and label.read_bytes() != content:
            raise ValueError(f"Refuse to replace conflicting annotation: {label}")
        label.write_bytes(content)
    print(f"Verified/restored {len(manifest['records'])} image and annotation pairs")


if __name__ == "__main__":
    main()
