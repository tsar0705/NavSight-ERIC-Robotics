"""Bounded, checksum-verified selection from author ROADWork ZIP and COCO train2017.

No full ROADWork image archive download. HTTP byte ranges are public and server-validated.
"""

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

HF = "https://huggingface.co/datasets/anuragxel/roadwork-dataset/resolve/main/"
COCO = "https://huggingface.co/datasets/merve/coco/resolve/main/"
COCO_TRAIN_IMAGES = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"
RAW = Path("data/raw")


def get(url, headers=None):
    for attempt in range(4):
        try:
            response = requests.get(url, headers=headers, timeout=120)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


class RemoteZip(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (
            offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        )
        if self.position < 0:
            raise ValueError("Negative ZIP seek")
        return self.position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position + size)
        if end <= self.position:
            return b""
        content = self.range(self.position, end - 1)
        self.position = end
        return content

    def range(self, start, end):
        response = get(self.url, {"Range": f"bytes={start}-{end}"})
        if (
            response.status_code != 206
            or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}"
            or len(response.content) != end - start + 1
        ):
            raise ValueError("ZIP server did not honor requested bounded byte range")
        return response.content

    def member(self, info):
        end = min(
            self.size - 1, info.header_offset + 30 + len(info.filename.encode()) + 65536 + info.compress_size
        )
        payload = self.range(info.header_offset, end)
        if payload[:4] != b"PK\x03\x04":
            raise ValueError("Bad remote ZIP local header")
        n, e = struct.unpack_from("<HH", payload, 26)
        compressed = payload[30 + n + e : 30 + n + e + info.compress_size]
        data = zlib.decompress(compressed, -15) if info.compress_type == 8 else compressed
        if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
            raise ValueError("Remote ZIP member CRC/size mismatch")
        return data


def coco_metadata():
    output = RAW / "coco_stop_train2017.json"
    if output.exists():
        return json.loads(output.read_text())
    source = RAW / "coco_train.json"
    if not source.exists():
        source.write_bytes(get(COCO + "annotations/instances_train2017.json").content)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha != "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d":
        raise ValueError("COCO train annotation hash mismatch")
    data = json.loads(source.read_bytes())
    annotations = [
        {k: a[k] for k in ("id", "image_id", "category_id", "bbox", "iscrowd")}
        for a in data["annotations"]
        if a["category_id"] == 13
    ]
    ids = {a["image_id"] for a in annotations}
    selected = dict(
        images=[i for i in data["images"] if i["id"] in ids],
        annotations=annotations,
        licenses=data["licenses"],
        categories=data["categories"],
        original_annotation_sha256=sha,
    )
    output.write_text(json.dumps(selected, indent=2))
    return selected


def roadwork_metadata():
    archive = RAW / "roadwork_main_annotations.zip"
    if not archive.exists():
        archive.write_bytes(get(HF + "annotations.zip").content)
    with zipfile.ZipFile(archive) as z:
        for split in ("train", "val"):
            target = RAW / f"instances_{split}_gps_split_with_signs.json"
            if not target.exists():
                target.write_bytes(z.read("annotations/" + target.name))
    return {
        s: json.loads((RAW / f"instances_{s}_gps_split_with_signs.json").read_text())
        for s in ("train", "val")
    }


def download_selected(selection):
    listing = get("https://huggingface.co/api/datasets/anuragxel/roadwork-dataset/tree/main").json()
    meta = next(i for i in listing if i["path"] == "images.zip")
    remote = RemoteZip(HF + "images.zip", meta["size"])
    with zipfile.ZipFile(remote) as z:
        index = {
            Path(i.filename).name: i
            for i in z.infolist()
            if i.filename.endswith(".jpg") and not i.filename.startswith("__MACOSX")
        }
    road = RAW / "roadwork_main_images"
    coco = RAW / "coco_train_images"
    road.mkdir(exist_ok=True)
    coco.mkdir(exist_ok=True)
    records = []

    def download(item):
        path = (road if item["source"] == "roadwork_main" else coco) / item["file_name"]
        if not path.exists():
            content = (
                remote.member(index[item["file_name"]])
                if item["source"] == "roadwork_main"
                else get(COCO_TRAIN_IMAGES + item["file_name"]).content
            )
            from PIL import Image

            with Image.open(io.BytesIO(content)) as image:
                image.verify()
            path.write_bytes(content)
        from PIL import Image

        with Image.open(path) as image:
            expected = item["image"]
            if image.size != (expected["width"], expected["height"]):
                raise ValueError(f"Source dimensions disagree with annotation: {path}")
            image.verify()
        return dict(
            path=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), source=item["source"]
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        for n, record in enumerate(pool.map(download, selection), 1):
            records.append(record)
            if n % 100 == 0:
                print(f"Acquired {n}/{len(selection)} CRC/decodable images", flush=True)
    Path("results/phase2/dataset/acquisition.json").write_text(
        json.dumps(
            dict(
                records=records,
                roadwork_image_archive=meta,
                annotation_archive_sha256=hashlib.sha256(
                    (RAW / "roadwork_main_annotations.zip").read_bytes()
                ).hexdigest(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--selection", type=Path)
    a = p.parse_args()
    if a.selection:
        download_selected(json.loads(a.selection.read_text())["download_selection"])
    else:
        c = coco_metadata()
        r = roadwork_metadata()
        print("COCO stop images/boxes:", len(c["images"]), len(c["annotations"]))
        print("ROADWork images:", {k: len(v["images"]) for k, v in r.items()})
