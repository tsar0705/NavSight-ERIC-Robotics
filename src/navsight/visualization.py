import cv2

COLORS = {0: (50, 170, 255), 1: (230, 160, 40), 2: (90, 80, 240)}


def annotate(image, detections):
    image = image.copy()
    occupied = []
    for d in detections:
        x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
        cv2.rectangle(image, (x1, y1), (x2, y2), COLORS[d["class_id"]], 2)
    for d in detections:
        x1, y1, x2, y2 = map(int, d["bbox_xyxy"])
        color = COLORS[d["class_id"]]
        z = d.get("smoothed_depth_m") if d.get("smoothed_depth_m") is not None else d["depth_m"]
        value = (
            "distance unavailable"
            if z is None
            else (
                "unreliable depth"
                if d["distance_status"] == "unreliable"
                else f"{'~' if d['distance_status'] != 'valid' else ''}{z:.1f}m depth"
            )
        )
        label = f"{d['class_name'].replace('_', ' ')}, {value}"
        label += f" {d['confidence']:.2f}"
        if d.get("track_id") is not None:
            label += f" #{d['track_id']}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        x = max(0, min(x1, image.shape[1] - w - 8))
        label_height = h + 10
        preferred = y1 - label_height - 3
        candidates = [preferred, y2 + 4] + [preferred - step * (label_height + 3) for step in range(1, 8)]
        candidates += [36 + step * (label_height + 3) for step in range(12)]
        for top in candidates:
            top = max(36, min(top, image.shape[0] - 28 - label_height))
            rectangle = (x, top, min(image.shape[1], x + w + 8), top + label_height)
            if not any(
                rectangle[0] < r[2] + 3
                and rectangle[2] + 3 > r[0]
                and rectangle[1] < r[3] + 3
                and rectangle[3] + 3 > r[1]
                for r in occupied
            ):
                break
        occupied.append(rectangle)
        cv2.rectangle(image, rectangle[:2], rectangle[2:], (22, 25, 30), -1)
        cv2.putText(image, label, (x + 4, top + h + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    cv2.rectangle(image, (0, image.shape[0] - 28), (image.shape[1], image.shape[0]), (22, 25, 30), -1)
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
