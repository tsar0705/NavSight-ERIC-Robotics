"""Dataset geometry, provenance and leakage checks."""

import hashlib
import math
from collections import Counter
from pathlib import Path

from PIL import Image


def coco_to_yolo(box, width, height):
    x, y, w, h = map(float, box)
    if not all(math.isfinite(v) for v in (x, y, w, h, width, height)):
        raise ValueError("Nonfinite coordinates")
    if min(w, h, width, height) <= 0 or min(x, y) < 0 or x + w > width + 1e-4 or y + h > height + 1e-4:
        raise ValueError("Invalid or out-of-bounds box")
    return ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)


def validate(root):
    root = Path(root)
    errors, duplicates, empty, records = [], [], [], []
    seen, counts = {}, {}
    for split in ("train", "val", "test"):
        counter = Counter()
        images = sorted((root / "images" / split).glob("*"))
        if not images:
            errors.append(f"Empty split: {split}")
        image_stems = {p.stem for p in images}
        for label in (root / "labels" / split).glob("*.txt"):
            if label.stem not in image_stems:
                errors.append(f"Missing image for label: {split}/{label.name}")
        for path in images:
            try:
                with Image.open(path) as im:
                    im.verify()
                with Image.open(path) as im:
                    width, height = im.size
            except Exception as e:
                errors.append(f"Corrupt image: {path.name}: {e}")
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                duplicates.append([seen[digest], f"{split}/{path.name}"])
                errors.append(f"Exact duplicate: {split}/{path.name}")
            seen[digest] = f"{split}/{path.name}"
            label = root / "labels" / split / (path.stem + ".txt")
            if not label.exists():
                errors.append(f"Missing label: {split}/{path.name}")
                continue
            lines = label.read_text().splitlines()
            if not lines:
                empty.append(f"{split}/{path.name}")
            for line in lines:
                try:
                    c, x, y, w, h = map(float, line.split())
                    if c not in (0, 1, 2) or not all(math.isfinite(v) for v in (x, y, w, h)):
                        raise ValueError("Invalid class/nonfinite coordinates")
                    if (
                        min(w, h) <= 0
                        or min(x - w / 2, y - h / 2) < -1e-6
                        or max(x + w / 2, y + h / 2) > 1 + 1e-6
                    ):
                        raise ValueError("Invalid box bounds")
                    counter[int(c)] += 1
                except ValueError as e:
                    errors.append(f"{split}/{label.name}: {e}")
            records.append(dict(split=split, image=path.name, width=width, height=height, sha256=digest))
        counts[split] = dict(images=len(images), annotations=dict(counter))
    return dict(
        errors=errors,
        exact_duplicates=duplicates,
        empty_labels=empty,
        counts=counts,
        images=records,
        unannotated_targets="Requires visual review; not inferable from label files",
        near_duplicates="Not checked by this exact-hash validator; group split is primary protection",
    )
