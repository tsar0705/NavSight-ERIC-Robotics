"""Acquire a pinned, bounded subset from author/public mirrors, with transport checks.

ROADWork's ZIP is range-readable: download only the BDD100K members (about 30 MB),
not the 1.78 GB archive. COCO is mirrored unchanged by merve; annotations carry original URLs/licenses.
"""

import argparse
import hashlib
import io
import json
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROADWORK = "https://huggingface.co/datasets/anuragxel/roadwork-dataset/resolve/main/discovered_subsets_with_annotations.zip"
TOTAL = 1780699276
TAIL_SHA256 = None
COCO = "https://huggingface.co/datasets/merve/coco/resolve/main/"
COCO_ANN_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def get(url, headers=None):
    for attempt in range(4):
        try:
            r = requests.get(url, headers=headers, timeout=90)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def range_get(start, end):
    r = get(ROADWORK, {"Range": f"bytes={start}-{end}"})
    if (
        r.status_code != 206
        or len(r.content) != end - start + 1
        or r.headers.get("Content-Range") != f"bytes {start}-{end}/{TOTAL}"
    ):
        raise ValueError("Server did not honor byte range; refusing unbounded download")
    return r.content


def acquire_bdd(raw):
    out = raw / "bdd_images"
    out.mkdir(exist_ok=True)
    ann = raw / "bdd_roadwork_annotations.json"
    if ann.exists() and len(list(out.glob("*.jpg"))) == 411:
        return
    tail = range_get(TOTAL - 1048576, TOTAL - 1)
    z = zipfile.ZipFile(io.BytesIO(tail))
    selected = [
        i
        for i in z.infolist()
        if "/bdd100k/" in i.filename
        and "__MACOSX" not in i.filename
        and i.filename.endswith((".jpg", ".json"))
    ]
    for i in selected:
        i.header_offset += TOTAL - len(tail)
    end = max(i.header_offset + 30 + len(i.filename.encode()) + 65536 + i.compress_size for i in selected)
    # The prefix includes only public BDD members and their annotation; validates every extracted CRC.
    prefix = range_get(0, end)
    for i in selected:
        pos = i.header_offset
        n, e = struct.unpack_from("<HH", prefix, pos + 26)
        data = prefix[pos + 30 + n + e : pos + 30 + n + e + i.compress_size]
        payload = zlib.decompress(data, -15) if i.compress_type == 8 else data
        if zlib.crc32(payload) != i.CRC:
            raise ValueError(f"CRC mismatch: {i.filename}")
        target = ann if i.filename.endswith(".json") else out / Path(i.filename).name
        target.write_bytes(payload)
    print("BDD100K images acquired:", len(list(out.glob("*.jpg"))), flush=True)


def acquire_coco(raw):
    ann = raw / "coco_val.json"
    if not ann.exists():
        ann.write_bytes(get(COCO + "annotations/instances_val2017.json").content)
    if hashlib.sha256(ann.read_bytes()).hexdigest() != COCO_ANN_SHA256:
        raise ValueError("COCO annotation checksum mismatch")
    d = json.loads(ann.read_text())
    ids = {a["image_id"] for a in d["annotations"] if a["category_id"] == 13 and not a.get("iscrowd")}
    images = [i for i in d["images"] if i["id"] in ids]
    out = raw / "coco_images"
    out.mkdir(exist_ok=True)

    def download(i):
        path = out / i["file_name"]
        if not path.exists():
            content = get(COCO + "val2017/" + i["file_name"]).content
            from PIL import Image

            with Image.open(io.BytesIO(content)) as image:
                image.verify()
            path.write_bytes(content)
        return dict(
            file=i["file_name"],
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            original_url=i["coco_url"],
            flickr_url=i["flickr_url"],
            license=next(x for x in d["licenses"] if x["id"] == i["license"]),
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        provenance = list(pool.map(download, images))
    (raw / "coco_provenance.json").write_text(json.dumps(provenance, indent=2))
    print("COCO stop-sign images acquired:", len(provenance), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["all", "bdd", "coco"], default="all")
    a = p.parse_args()
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    if a.source in ("all", "bdd"):
        acquire_bdd(raw)
    if a.source in ("all", "coco"):
        acquire_coco(raw)
