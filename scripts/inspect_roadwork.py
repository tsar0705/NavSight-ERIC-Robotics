"""Inspect downloaded ZIP prefix with the independently fetched central directory.

This reads only complete local members; it never treats an incomplete download as a valid archive.
"""

import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

TOTAL = 1780699276


def members():
    tail = Path("data/raw/zip_tail_1m.bin").read_bytes()
    z = zipfile.ZipFile(io.BytesIO(tail))
    offset = TOTAL - len(tail)
    for info in z.infolist():
        info.header_offset += offset
    return z.infolist()


def read_member(info):
    with Path("data/raw/discovered_subsets_with_annotations.zip").open("rb") as f:
        f.seek(info.header_offset)
        header = f.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError("Bad local header")
        name_len, extra_len = struct.unpack_from("<HH", header, 26)
        f.seek(name_len + extra_len, 1)
        data = f.read(info.compress_size)
    if len(data) != info.compress_size:
        raise ValueError("Member not completely downloaded")
    result = zlib.decompress(data, -15) if info.compress_type == 8 else data
    if zlib.crc32(result) != info.CRC:
        raise ValueError("CRC mismatch")
    return result


if __name__ == "__main__":
    for i in members():
        if "/bdd100k/" in i.filename and i.filename.endswith(".json") and "__MACOSX" not in i.filename:
            data = json.loads(read_member(i))
            print(i.filename)
            print(data.keys())
            print(data["categories"])
            print("images", len(data["images"]), "annotations", len(data["annotations"]))
            print(data["images"][:2])
            print(data["annotations"][:2])
            Path("data/raw/bdd_roadwork_annotations.json").write_text(json.dumps(data))
    print([(i.filename, i.header_offset, i.file_size) for i in members() if "/bdd100k/" in i.filename][:15])
