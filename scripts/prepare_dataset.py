"""Deterministic source-stratified, video-grouped split with exact-hash deduplication."""

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from navsight.dataset import coco_to_yolo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("data/processed"))
    a = p.parse_args()
    raw = Path("data/raw")
    records = []
    rejected = []
    sources = [
        ("bdd100k_roadwork", raw / "bdd_roadwork_annotations.json", raw / "bdd_images", {3: 0, 6: 1, 7: 1}),
        ("coco2017_val", raw / "coco_val.json", raw / "coco_images", {13: 2}),
    ]
    seen = set()
    for source, annotations, images, mapping in sources:
        data = json.loads(annotations.read_text())
        by_image = defaultdict(list)
        for ann in data["annotations"]:
            if ann["category_id"] in mapping:
                by_image[ann["image_id"]].append(ann)
        groups = defaultdict(list)
        for image in data["images"]:
            if image["id"] not in by_image:
                continue  # Never assert an unreviewed target-free image is a negative.
            path = images / image["file_name"]
            if not path.exists():
                raise FileNotFoundError(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                rejected.append(dict(image=path.name, reason="exact_duplicate"))
                continue
            seen.add(digest)
            boxes = []
            for ann in by_image[image["id"]]:
                if ann.get("iscrowd", 0):
                    rejected.append(dict(image=path.name, annotation=ann["id"], reason="crowd"))
                    continue
                try:
                    coords = coco_to_yolo(ann["bbox"], image["width"], image["height"])
                except ValueError as e:
                    rejected.append(dict(image=path.name, annotation=ann["id"], reason=str(e)))
                    continue
                boxes.append((mapping[ann["category_id"]], *coords))
            if not boxes:
                continue
            # BDD 100k images are one frame per video, ID is filename stem; COCO uses independent image IDs.
            group = path.stem
            groups[group].append(
                dict(
                    source=source,
                    original_filename=path.name,
                    group=group,
                    source_path=path.as_posix(),
                    sha256=digest,
                    boxes=boxes,
                    width=image["width"],
                    height=image["height"],
                )
            )
        keys = sorted(groups)
        random.Random(42).shuffle(keys)
        ntrain, nval = int(len(keys) * 0.75), int(len(keys) * 0.15)
        for index, key in enumerate(keys):
            split = "train" if index < ntrain else "val" if index < ntrain + nval else "test"
            for record in groups[key]:
                record["split"] = split
                records.append(record)
    for split in ("train", "val", "test"):
        for folder in ("images", "labels"):
            target = a.output / folder / split
            target.mkdir(parents=True, exist_ok=True)
            if list(target.iterdir()):
                raise ValueError(f"Output not empty: {target}; choose a fresh output directory")
    counts = defaultdict(lambda: dict(images=0, annotations=Counter(), sources=Counter()))
    for record in records:
        split = record["split"]
        filename = record["source"] + "_" + record["original_filename"]
        record["filename"] = filename
        shutil.copy2(record["source_path"], a.output / "images" / split / filename)
        label = a.output / "labels" / split / (Path(filename).stem + ".txt")
        label.write_text(
            "\n".join(
                " ".join(str(x) if i == 0 else f"{x:.8f}" for i, x in enumerate(b)) for b in record["boxes"]
            )
            + "\n"
        )
        counts[split]["images"] += 1
        counts[split]["annotations"].update(b[0] for b in record["boxes"])
        counts[split]["sources"].update([record["source"]])
    out = Path("results/dataset")
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        seed=42,
        split_method="source-stratified shuffled video/image groups; exact SHA256 dedup",
        counts=counts,
        records=records,
        rejected=rejected,
        annotation_limitations="Source-specific annotations may omit other target classes. Human completeness audit required.",
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    config = dict(
        path=a.output.as_posix(),
        train="images/train",
        val="images/val",
        test="images/test",
        names={0: "cone", 1: "barrier", 2: "stop_sign"},
    )
    # Portable relative root is resolved by Ultralytics relative to its datasets_dir; scripts resolve explicitly.
    Path("configs/dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
