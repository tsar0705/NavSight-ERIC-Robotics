"""Produce review proposals only; never directly writes ground-truth labels."""

import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

if __name__ == "__main__":
    torch.set_num_threads(4)
    model = YOLO("yolo11n.pt")
    stop = next(i for i, n in model.names.items() if n == "stop sign")
    rows = json.loads(Path("results/baseline_v1/dataset/manifest.json").read_text())["records"]
    source = [r for r in rows if r["source"] == "bdd100k_roadwork" and r["split"] in ("train", "val")]
    folder = Path("data/raw/stop_review_proposals")
    folder.mkdir(parents=True, exist_ok=True)
    proposals = []
    for n, row in enumerate(source):
        image = cv2.imread(row["source_path"])
        result = model.predict(
            image, classes=[stop], conf=0.15, imgsz=640, device="cpu", verbose=False, rect=False
        )[0]
        for box in result.boxes:
            coords = box.xyxy[0].cpu().tolist()
            x1, y1, x2, y2 = map(int, coords)
            pad = 12
            h, w = image.shape[:2]
            crop = image[max(0, y1 - pad) : min(h, y2 + pad), max(0, x1 - pad) : min(w, x2 + pad)]
            if not crop.size:
                continue
            key = len(proposals)
            path = folder / f"proposal_{key:03d}.jpg"
            cv2.imwrite(str(path), crop)
            proposals.append(
                dict(
                    proposal_id=key,
                    source_filename=row["original_filename"],
                    source_path=row["source_path"],
                    source_split=row["split"],
                    proposed_class_id=2,
                    bbox_xyxy=coords,
                    confidence=float(box.conf.item()),
                    crop_path=path.as_posix(),
                    decision="UNREVIEWED_PROPOSAL_NOT_GROUND_TRUTH",
                )
            )
        if (n + 1) % 50 == 0:
            print("Reviewed inference proposals", n + 1, "of", len(source), flush=True)
    Path("results/phase2/dataset/stop_gap_proposals.json").write_text(json.dumps(proposals, indent=2))
    from PIL import Image, ImageDraw

    for page in range((len(proposals) + 35) // 36):
        sheet = Image.new("RGB", (1200, 1200), "#151b23")
        draw = ImageDraw.Draw(sheet)
        for k, p in enumerate(proposals[page * 36 : (page + 1) * 36]):
            crop = Image.open(p["crop_path"])
            crop.thumbnail((195, 165))
            x = (k % 6) * 200
            y = (k // 6) * 195
            sheet.paste(crop, (x, y))
            draw.text((x + 3, y + 169), f"ID {p['proposal_id']} {p['confidence']:.2f}", fill="white")
        sheet.save(folder / f"contact_{page}.jpg")
    print("Proposals awaiting visual verification:", len(proposals), flush=True)
