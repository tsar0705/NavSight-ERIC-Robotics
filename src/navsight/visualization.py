import cv2

COLORS = {0: (50, 170, 255), 1: (230, 160, 40), 2: (90, 80, 240)}


def annotate(image, detections):
    image = image.copy()
    for d in detections:
        x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
        color = COLORS[d["class_id"]]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        z = d["depth_m"]
        value = (
            "distance unavailable"
            if z is None
            else f"{'~' if d['distance_status'] != 'valid' else ''}{z:.1f}m depth"
        )
        label = f"{d['class_name'].replace('_', ' ')}, {value}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        x, y = max(0, min(x1, image.shape[1] - w - 6)), max(h + 6, y1)
        cv2.rectangle(image, (x, y - h - 6), (min(image.shape[1], x + w + 6), y + 3), (22, 25, 30), -1)
        cv2.putText(image, label, (x + 3, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    cv2.putText(
        image,
        "NavSight | assumed sizes/intrinsics: approximate depth",
        (12, image.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return image
