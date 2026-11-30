"""Summarize actual video feature execution and display raw/EMA traces honestly."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    folder = Path("results/phase2/demo/boston_extras")
    rows = [json.loads(line) for line in (folder / "detections.jsonl").read_text().splitlines()]
    tracks = defaultdict(list)
    vectors = []
    for row in rows:
        for d in row["detections"]:
            if d.get("smoothed_depth_m") is not None:
                tracks[d["track_id"]].append(
                    (
                        row["frame_id"],
                        row["timestamp_seconds"],
                        d["raw_depth_m"],
                        d["smoothed_depth_m"],
                        d["class_name"],
                    )
                )
        vectors.extend(row.get("optical_flow", {}).get("vectors", []))
    selected = max(tracks, key=lambda key: len(tracks[key])) if tracks else None
    trace = tracks.get(selected, [])
    jitter = {}
    if len(trace) >= 2:
        frame, time, raw, smooth = np.array([t[:4] for t in trace]).T
        contiguous = np.diff(frame) == 1
        jitter = dict(
            track_id=selected,
            class_name=trace[0][4],
            valid_frames=len(trace),
            contiguous_pairs=int(contiguous.sum()),
            median_abs_raw_change_m=float(np.median(np.abs(np.diff(raw)[contiguous])))
            if contiguous.any()
            else None,
            median_abs_ema_change_m=float(np.median(np.abs(np.diff(smooth)[contiguous])))
            if contiguous.any()
            else None,
        )
        figure, ax = plt.subplots(figsize=(10, 4))
        ax.plot(time, raw, label="Raw assumed-geometry depth", alpha=0.7)
        ax.plot(time, smooth, label="Per-track EMA, alpha 0.35")
        ax.set(
            xlabel="Video time (s)",
            ylabel="Approximate optical depth (m)",
            title=f"Actual video track {selected}: jitter and lag; no measured depth ground truth",
        )
        ax.legend()
        figure.tight_layout()
        figure.savefig(folder / "raw_vs_smoothed.png", dpi=160)
        plt.close(figure)
    cap = cv2.VideoCapture(str(folder / "prediction.mp4"))
    legible = [
        i
        for i, row in enumerate(rows)
        if len(row["detections"]) <= 6 and row.get("optical_flow", {}).get("vectors")
    ]
    best_flow_frame = max(
        legible or range(len(rows)), key=lambda i: len(rows[i].get("optical_flow", {}).get("vectors", []))
    )
    feature_image = None
    decoded = 0
    contacts = []
    targets = {30, 180, 300, 420}
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if decoded == best_flow_frame:
            feature_image = image.copy()
        if decoded in targets:
            resized = cv2.resize(image, (960, round(image.shape[0] * 960 / image.shape[1])))
            resized = cv2.copyMakeBorder(resized, 0, 28, 0, 0, cv2.BORDER_CONSTANT, value=(22, 25, 30))
            cv2.putText(
                resized,
                f"Actual frame {decoded}; retained regardless of detection quality",
                (10, resized.shape[0] - 10),
                0,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            contacts.append(resized)
        decoded += 1
    cap.release()
    assert decoded == len(rows) and decoded > 0
    assert feature_image is not None and vectors, "No real-video LK vectors demonstrated"
    for feature, filename in (
        ("homography", "qualitative_birdseye.jpg"),
        ("optical_flow", "apparent_motion.jpg"),
    ):
        destination = Path("results/demo") / feature
        destination.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(destination / filename), feature_image)
        (destination / "example_record.json").write_text(json.dumps(rows[best_flow_frame], indent=2))
        (destination / "README.md").write_text(
            f"# Actual {feature} demonstration\n\n"
            f"Real ROADWork Boston frame {best_flow_frame}, selected for visible accepted LK vectors with at most six labels for readability; not an accuracy sample. "
            "[Full executed video](../../phase2/demo/boston_extras/prediction.mp4) and uniform-time failure frames are preserved. "
            "Bird's-eye is qualitative/nonmetric; only cone/barrier contacts are mapped. LK is apparent pixels/frame including camera motion, "
            "not proof that a cone moved. Original object depths use assumed geometry. "
            "Possible source-scene overlap with training is unverified, so this is qualitative only. "
            "[Attribution/restrictions](../../../THIRD_PARTY_NOTICES.md) apply.\n"
        )
    if contacts:
        cv2.imwrite(str(folder / "uniform_timestamps.jpg"), np.vstack(contacts))
    report = dict(
        status="PASS",
        decoded_video_frames=decoded,
        jsonl_frames=len(rows),
        frames_with_homography=sum("homography" in r for r in rows),
        frames_with_flow=sum(bool(r.get("optical_flow", {}).get("vectors")) for r in rows),
        total_valid_lk_vectors=len(vectors),
        tracked_ids=len({d["track_id"] for r in rows for d in r["detections"]}),
        smoothing_trace=jitter,
        mean_processing_fps=len(rows) / sum(r["processing_seconds"] for r in rows),
        caveats=[
            "Illustrative homography is not metric",
            "LK includes camera motion; pixels/frame only",
            "IoU IDs can fragment or switch",
            "EMA reduces jitter but adds lag, not calibrated accuracy",
            "Boston scene overlap with expanded ROADWork training is unverified; qualitative only",
            "Uniform-time frames retain false positives and missed detections",
        ],
    )
    (folder / "execution_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
