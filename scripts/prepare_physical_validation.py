"""Prepare a dimensioned printable board and empty real-measurement template."""

import csv
import json
from pathlib import Path


def main():
    root = Path("results/phase2/physical_validation")
    root.mkdir(parents=True, exist_ok=True)
    cells = []
    for row in range(7):
        for col in range(10):
            if (row + col) % 2 == 0:
                cells.append(f'<rect x="{5 + col * 20}" y="{5 + row * 20}" width="20" height="20"/>')
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="160mm" '
        'viewBox="0 0 210 160"><rect width="210" height="160" fill="white"/>'
        + "".join(cells)
        + '<text x="5" y="153" font-size="3">20 mm squares; 9 x 6 inner corners. Print at 100%; measure before use.</text></svg>'
    )
    (root / "chessboard_20mm.svg").write_text(svg)
    with (root / "reference_measurements.csv").open("w", newline="") as stream:
        csv.writer(stream).writerow(
            [
                "image",
                "object_id",
                "true_height_m",
                "true_optical_depth_m",
                "bbox_height_px",
                "estimated_depth_m",
                "notes",
            ]
        )
    (root / "status.json").write_text(
        json.dumps(
            dict(
                status="PENDING",
                reason="Candidate has no camera/tape/reference object available",
                real_measurements=0,
                physical_accuracy_claim=False,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
