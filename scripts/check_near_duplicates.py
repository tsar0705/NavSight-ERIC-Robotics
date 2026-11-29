"""Flag perceptual candidates, without claiming hash similarity proves duplication."""

import json
from pathlib import Path

from PIL import Image


def main():
    rows = json.loads(Path("results/dataset/manifest.json").read_text())["records"]
    hashes = []
    for row in rows:
        with Image.open(row["source_path"]) as image:
            pixels = list(image.convert("L").resize((9, 8)).getdata())
        digest = 0
        for y in range(8):
            for x in range(8):
                digest = (digest << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
        hashes.append(digest)
    pairs = []
    for i in range(len(rows)):
        for j in range(i):
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if distance <= 5:
                pairs.append(
                    dict(
                        left=rows[j]["filename"],
                        right=rows[i]["filename"],
                        left_split=rows[j]["split"],
                        right_split=rows[i]["split"],
                        hamming=distance,
                    )
                )
    report = dict(
        method="64-bit difference hash; Hamming <=5; candidate review, not automatic duplicate proof",
        pairs=pairs,
    )
    Path("results/dataset/near_duplicate_candidates.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
