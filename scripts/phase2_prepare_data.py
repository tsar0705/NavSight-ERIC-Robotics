"""Versioned expansion with frozen historical test, GPS/scene grouping and audited crops."""

import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from phase2_acquire import coco_metadata, roadwork_metadata
from PIL import Image

from navsight.dataset import coco_to_yolo

OUT = Path("results/phase2/dataset")
ROOT = Path("data/v2")
NAMES = {0: "cone", 1: "barrier", 2: "stop_sign"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scene(image):
    info = image.get("video_info", {})
    if info:
        frame = int(str(info["frame_id"]).split(".")[0])
        return f"{image['city_name']}:{info['vid_id']}:{info['seq_id']}:{frame // 900}"
    return "image:" + image["file_name"]


def nearby(image, others, distance=150):
    if not others:
        return False
    lat, lon = image["gps"]
    gps = np.array([i["gps"] for i in others])
    dx = (gps[:, 1] - lon) * 111320 * math.cos(math.radians(lat))
    dy = (gps[:, 0] - lat) * 111320
    return bool(np.any(dx * dx + dy * dy < distance * distance))


def select():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)
    road = roadwork_metadata()
    coco = coco_metadata()
    download = []
    for split in ("train", "val"):
        by = defaultdict(list)
        for a in road[split]["annotations"]:
            if a["category_id"] in (3, 6, 7):
                by[a["image_id"]].append(a)
        road[split]["positive"] = [i for i in road[split]["images"] if i["id"] in by and "gps" in i]
        road[split]["target_annotations"] = by
    pool = sorted(road["val"]["positive"], key=lambda i: i["file_name"])
    rng.shuffle(pool)
    newtest = []
    heldscenes = set()
    for image in pool:
        if scene(image) in heldscenes or nearby(image, newtest):
            continue
        newtest.append(image)
        heldscenes.add(scene(image))
        if len(newtest) == 100:
            break
    newval = []
    for image in pool:
        if scene(image) in heldscenes or nearby(image, newtest) or nearby(image, newval):
            continue
        newval.append(image)
        heldscenes.add(scene(image))
        if len(newval) == 100:
            break
    candidates = sorted(road["train"]["positive"], key=lambda i: i["file_name"])
    rng.shuffle(candidates)
    # Prioritize cone-containing images, then fill with barrier/barricade scenes.
    cone = [
        i
        for i in candidates
        if any(a["category_id"] == 3 for a in road["train"]["target_annotations"][i["id"]])
    ]
    other = [i for i in candidates if i not in cone]
    ordered = cone[:500] + other + cone[500:]
    train = []
    usedscenes = set()
    for image in ordered:
        if scene(image) in heldscenes or scene(image) in usedscenes or nearby(image, newtest + newval):
            continue
        train.append(image)
        usedscenes.add(scene(image))
        if len(train) == 800:
            break
    for split, images, source_split in [
        ("train", train, "train"),
        ("val", newval, "val"),
        ("test", newtest, "val"),
    ]:
        for i in images:
            annotations = road[source_split]["target_annotations"][i["id"]]
            download.append(
                dict(
                    source="roadwork_main",
                    split=split,
                    file_name=i["file_name"],
                    image=i,
                    annotations=[
                        {
                            k: a[k]
                            for k in ("id", "image_id", "category_id", "bbox", "iscrowd", "attributes")
                            if k in a
                        }
                        for a in annotations
                    ],
                    scene_group=scene(i),
                    license="ROADWork publisher ODC Attribution 1.0; raw images not redistributed",
                )
            )
    images = sorted(coco["images"], key=lambda i: i["file_name"])
    rng.shuffle(images)
    by = defaultdict(list)
    for a in coco["annotations"]:
        by[a["image_id"]].append(a)
    for n, image in enumerate(images[:660]):
        split = "train" if n < 500 else "val" if n < 580 else "test"
        license = next(item for item in coco["licenses"] if item["id"] == image["license"])
        download.append(
            dict(
                source="coco2017_train",
                split=split,
                file_name=image["file_name"],
                image=image,
                annotations=by[image["id"]],
                scene_group="coco_image:" + str(image["id"]),
                license=license,
            )
        )
    result = dict(
        seed=2026,
        download_selection=download,
        policies=dict(
            historical_test="Unchanged v1 45-image benchmark; known failure cases influenced development, so not a fresh final holdout",
            new_test="New ROADWork GPS-val scenes + COCO train IDs, selected before model inspection",
            roadwork_groups="source recording/30-second frame bins; distinct groups; 150m GPS buffer between expanded splits",
            coco_groups="Image IDs; no verified scene metadata. Exact/dHash cross-split exclusion; geography unverified",
            excluded_sign_category_50="up arrow. stop sign is a composite warning graphic, not verified regulatory stop face",
        ),
    )
    (OUT / "selection_v2.json").write_text(json.dumps(result, indent=2))
    frozen = []
    for r in json.loads(Path("results/baseline_v1/dataset/manifest.json").read_text())["records"]:
        if r["split"] == "test":
            frozen.append(
                dict(
                    filename=r["filename"],
                    image_sha256=digest(Path("data/processed/images/test") / r["filename"]),
                    annotation_sha256=digest(
                        Path("data/processed/labels/test") / (Path(r["filename"]).stem + ".txt")
                    ),
                )
            )
    (OUT / "protected_test_v1.json").write_text(json.dumps(frozen, indent=2))
    print("Selected downloads", Counter((x["source"], x["split"]) for x in download))


def dhash(path):
    with Image.open(path) as image:
        a = np.asarray(image.convert("L").resize((9, 8)))
    bits = (a[:, :-1] > a[:, 1:]).ravel()
    return sum(int(v) << i for i, v in enumerate(bits))


def build():
    if ROOT.exists():
        raise ValueError("Refuse to overwrite a versioned dataset; choose another version")
    selection = json.loads((OUT / "selection_v2.json").read_text())
    baseline = json.loads(Path("results/baseline_v1/dataset/manifest.json").read_text())
    records = []
    rejected = []
    seen = {}
    perceptual = []
    corrections = (
        json.loads(Path("data/annotation_reviews.json").read_text())
        if Path("data/annotation_reviews.json").exists()
        else dict(corrections=[], negative_crops=[])
    )

    def write(record, path, boxes, original_label=None):
        sha = digest(path)
        split = record["split"]
        if sha in seen:
            rejected.append(dict(image=str(path), reason="exact_duplicate", with_image=seen[sha]))
            return
        ph = dhash(path)
        for h, s, n in perceptual:
            if s != split and (h ^ ph).bit_count() <= 5:
                if record.get("historical_v1"):
                    raise ValueError(f"Unexpected baseline cross-split near duplicate: {path}")
                rejected.append(dict(image=str(path), reason="cross_split_dhash_le5", with_image=n))
                return
        target = ROOT / "images" / split / record["filename"]
        label = ROOT / "labels" / split / (Path(record["filename"]).stem + ".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if original_label is not None:
            shutil.copy2(original_label, label)
        else:
            label.write_text(
                "\n".join(str(int(b[0])) + " " + " ".join(f"{v:.8f}" for v in b[1:]) for b in boxes)
                + ("\n" if boxes else "")
            )
        record.update(
            image_path=target.as_posix(),
            image_sha256=sha,
            annotation_sha256=digest(label),
            annotation_text=label.read_bytes().decode("utf-8"),
            annotation_path=label.as_posix(),
            boxes=boxes,
            dhash64=f"{ph:016x}",
        )
        records.append(record)
        seen[sha] = record["filename"]
        perceptual.append((ph, split, record["filename"]))

    for old in baseline["records"]:
        split = "historical_test" if old["split"] == "test" else old["split"]
        record = dict(
            source=old["source"],
            split=split,
            filename=old["filename"],
            group=old["group"],
            original_filename=old["original_filename"],
            width=old["width"],
            height=old["height"],
            historical_v1=True,
            license="BDD research license / ROADWork ODC"
            if old["source"].startswith("bdd")
            else "COCO per-image Flickr license; see v1 provenance",
            corrections=[],
        )
        boxes = old["boxes"][:]
        for correction in corrections["corrections"]:
            if correction["source_filename"] == old["original_filename"] and split != "historical_test":
                x1, y1, x2, y2 = correction["bbox_xyxy"]
                boxes.append(
                    (
                        correction["class_id"],
                        *coco_to_yolo([x1, y1, x2 - x1, y2 - y1], old["width"], old["height"]),
                    )
                )
                record["corrections"].append(correction)
        label = (
            None
            if record["corrections"]
            else Path("data/processed/labels") / old["split"] / (Path(old["filename"]).stem + ".txt")
        )
        write(record, Path("data/processed/images") / old["split"] / old["filename"], boxes, label)
    # Preserve preselected new test before validation/train candidates in leakage exclusion order.
    for item in sorted(
        selection["download_selection"], key=lambda x: {"test": 0, "val": 1, "train": 2}[x["split"]]
    ):
        image = item["image"]
        boxes = []
        accepted = []
        invalid_target = False
        mapping = {3: 0, 6: 1, 7: 1} if item["source"] == "roadwork_main" else {13: 2}
        for ann in item["annotations"]:
            if ann.get("iscrowd"):
                rejected.append(
                    dict(
                        image=item["file_name"],
                        reason="exclude image with unsupported target crowd annotation",
                    )
                )
                invalid_target = True
                continue
            try:
                coords = coco_to_yolo(ann["bbox"], image["width"], image["height"])
            except ValueError as e:
                rejected.append(dict(image=item["file_name"], annotation=ann["id"], reason=str(e)))
                invalid_target = True
                continue
            boxes.append((mapping[ann["category_id"]], *coords))
            accepted.append(ann)
        if invalid_target or not boxes:
            continue
        folder = "roadwork_main_images" if item["source"] == "roadwork_main" else "coco_train_images"
        record = dict(
            source=item["source"],
            split=item["split"],
            filename=item["source"] + "_" + item["file_name"],
            original_filename=item["file_name"],
            group=item["scene_group"],
            width=image["width"],
            height=image["height"],
            gps=image.get("gps"),
            license=item["license"],
            source_annotations=accepted,
            corrections=[],
            original_url=image.get("coco_url")
            or "https://huggingface.co/datasets/anuragxel/roadwork-dataset",
            flickr_url=image.get("flickr_url"),
        )
        write(record, Path("data/raw") / folder / item["file_name"], boxes)
    for review in corrections["negative_crops"]:
        path = Path(review["crop_path"])
        with Image.open(path) as image:
            width, height = image.size
        record = dict(
            source="bdd_reviewed_negative_crop",
            split="train",
            filename=f"negative_{review['proposal_id']:02d}.jpg",
            original_filename=Path(review["source_image"]).name,
            group=review["source_group"],
            width=width,
            height=height,
            license="BDD research/not-for-profit; derived crop, not independent scene",
            review=review,
            corrections=[],
        )
        write(record, path, [])
    counts = {}
    for split in ("train", "val", "test", "historical_test"):
        rs = [r for r in records if r["split"] == split]
        counts[split] = dict(
            images=len(rs),
            annotations=dict(Counter(str(int(b[0])) for r in rs for b in r["boxes"])),
            sources=dict(Counter(r["source"] for r in rs)),
            empty_verified_negative_crops=sum(not r["boxes"] for r in rs),
        )
    manifest = dict(
        version="v2",
        seed=2026,
        names=NAMES,
        counts=counts,
        records=records,
        rejected=rejected,
        selection_sha256=digest(OUT / "selection_v2.json"),
        baseline_manifest_sha256=digest("results/baseline_v1/dataset/manifest.json"),
        policies=selection["policies"],
        annotation_limitations="Selected source gaps/crops visually audited; full completeness across all new images is not established",
    )
    (OUT / "manifest_v2.json").write_text(json.dumps(manifest, indent=2))
    config = dict(path="data/v2", train="images/train", val="images/val", test="images/test", names=NAMES)
    Path("configs/phase2/dataset_v2.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    config["test"] = "images/historical_test"
    Path("configs/phase2/dataset_v2_historical.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    for expected in json.loads((OUT / "protected_test_v1.json").read_text()):
        if (
            digest(Path("data/processed/images/test") / expected["filename"]) != expected["image_sha256"]
            or digest(Path("data/processed/labels/test") / (Path(expected["filename"]).stem + ".txt"))
            != expected["annotation_sha256"]
        ):
            raise RuntimeError("Historical test changed")
    print(json.dumps(counts, indent=2))
    print("Rejected annotations/images:", len(rejected))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["select", "build"])
    a = p.parse_args()
    select() if a.stage == "select" else build()
