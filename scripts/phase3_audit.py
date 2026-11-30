"""Read-only final evidence audit; never trains, selects weights or changes test membership."""

import hashlib
import json
import subprocess
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

OUT = Path("results/phase3")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = read("results/phase2/dataset/manifest_v2.json")
    counts = Counter(r["split"] for r in data["records"])
    assert dict(counts) == dict(train=1655, val=245, test=180, historical_test=45)
    assert len({r["image_sha256"] for r in data["records"]}) == 2125
    negatives = [r for r in data["records"] if r["source"] == "bdd_reviewed_negative_crop"]
    assert len(negatives) == 30 and all(r["split"] == "train" and not r["boxes"] for r in negatives)
    unique, duplicates = defaultdict(Counter), Counter()
    for row in data["records"]:
        labels = np.array(
            [line.split() for line in row["annotation_text"].splitlines()], dtype=np.float32
        ).reshape(-1, 5)
        canonical = np.unique(labels, axis=0)
        unique[row["split"]].update(str(int(b[0])) for b in canonical)
        duplicates[row["split"]] += len(labels) - len(canonical)
    declared = read("results/phase2/dataset/duplicate_annotation_audit.json")
    assert dict(duplicates) == declared["duplicate_rows"]
    assert {s: dict(v) for s, v in unique.items()} == declared["effective_unique_boxes"]
    protected = read("results/phase2/dataset/strict_recording_holdout.json")
    assert protected["manifest_sha256"] == digest("results/phase2/dataset/manifest_v2.json")
    selected_rows = [r for r in data["records"] if r["filename"] in set(protected["filenames"])]
    assert len(selected_rows) == 102 and all(r["split"] == "test" for r in selected_rows)
    assert Counter(r["source"] for r in selected_rows) == {"roadwork_main": 22, "coco2017_train": 80}
    videos = {
        tuple(r["group"].split(":")[:2])
        for r in data["records"]
        if r["source"] == "roadwork_main" and r["split"] in {"train", "val"}
    }
    assert all(
        tuple(r["group"].split(":")[:2]) not in videos
        for r in selected_rows
        if r["source"] == "roadwork_main"
    )
    hashes = [(int(row["dhash64"], 16), row["split"]) for row in data["records"]]
    near_pairs = sum(
        first_split != second_split and (first_hash ^ second_hash).bit_count() <= 5
        for index, (first_hash, first_split) in enumerate(hashes)
        for second_hash, second_split in hashes[index + 1 :]
    )
    assert near_pairs == 0
    gps = {
        split: np.radians(
            [
                row["gps"]
                for row in data["records"]
                if row["source"] == "roadwork_main" and row["split"] == split
            ]
        )
        for split in ("train", "val", "test")
    }
    gps_minimum = {}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        a, b = gps[first], gps[second]
        delta = a[:, None, :] - b[None, :, :]
        haversine = (
            np.sin(delta[:, :, 0] / 2) ** 2
            + np.cos(a[:, None, 0]) * np.cos(b[None, :, 0]) * np.sin(delta[:, :, 1] / 2) ** 2
        )
        metres = 6371000 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
        gps_minimum[first + "_" + second] = float(metres.min())
        assert metres.min() > 150
    selection = read("results/phase2/selection.json")
    assert not selection["test_used"]
    assert selection["selected"] == max(
        selection["candidates"], key=lambda n: selection["candidates"][n]["score"]
    )
    for candidate in selection["candidates"].values():
        assert digest(candidate["path"]) == candidate["sha256"]
        assert candidate["metrics"]["arguments"]["split"] == "val"
        assert np.isclose(
            candidate["score"], candidate["metrics"]["map50_95"] + 0.15 * candidate["metrics"]["recall"]
        )
    operating = read("results/phase2/operating_points/selected_val/metrics.json")
    assert operating["arguments"]["split"] == "val"
    for cls, value in operating["thresholds"].items():
        chosen = float(max(operating["sweep"], key=lambda t: (operating["sweep"][t][cls]["f1"], float(t))))
        assert chosen == value
    models = read("models/phase2/model_manifest.json")
    for item in models["artifacts"]:
        assert digest(item["path"]) == item["sha256"]
        assert Path(item["path"]).stat().st_size == item["bytes"]
    baseline = read("results/baseline_v1/snapshot_manifest.json")
    for item in baseline["models"]:
        assert digest(item["path"]) == item["sha256"]
    metrics = {
        name: read(f"results/phase2/evaluation/{name}/metrics.json")
        for name in (
            "baseline320_strict102",
            "baseline640_strict102",
            "selected_strict102",
            "baseline_320_historical",
            "selected_historical",
            "baseline_320_newtest",
            "selected_newtest",
            "best_onnx_strict102",
            "navsight_int8_onnx_strict102",
        )
    }
    benchmark = read("results/phase2/benchmarks/matched_wsl.json")
    timing = {}
    for name, record in benchmark["results"].items():
        scopes = {}
        for scope in ("predict", "backend_forward", "end_to_end"):
            assert len(record[scope]) == 3
            samples = np.concatenate([trial["samples_ms"] for trial in record[scope]])
            assert len(samples) == 180 and np.isfinite(samples).all() and (samples > 0).all()
            scopes[scope] = dict(
                fps=float(1000 / samples.mean()),
                mean_ms=float(samples.mean()),
                median_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples, 95)),
                trial_fps=[t["fps"] for t in record[scope]],
            )
        timing[name] = scopes
    quant = read("results/phase2/export/quantization.json")
    train = {r["filename"]: r["image_sha256"] for r in data["records"] if r["split"] == "train"}
    assert quant["samples"] == len(quant["calibration_sha256"]) == 128
    assert all(train.get(n) == sha for n, sha in quant["calibration_sha256"].items())
    assert read("results/phase2/export/parity.json")["passed"]
    assert read("results/phase2/export/int8_profile_summary.json")["integer_kernel_execution_observed"]
    rows = [
        json.loads(line)
        for line in Path("results/phase2/demo/boston_extras/detections.jsonl").read_text().splitlines()
    ]
    assert [r["frame_id"] for r in rows] == list(range(451))
    cap = cv2.VideoCapture("results/phase2/demo/boston_extras/prediction.mp4")
    assert cap.isOpened()
    decoded, sizes = 0, set()
    while True:
        ok, image = cap.read()
        if not ok:
            break
        sizes.add((image.shape[1], image.shape[0]))
        decoded += 1
    cap.release()
    assert decoded == len(rows) == 451 and sizes == {(1048, 406)}
    assert all(r["encoded_frame_size"] == [1048, 406] and r["homography"]["metric"] is False for r in rows)
    vectors = [v for r in rows for v in r["optical_flow"]["vectors"]]
    assert len(vectors) == 11262 and sum(bool(r["optical_flow"]["vectors"]) for r in rows) == 336
    assert all(
        np.allclose(np.array(v["to_xy"]) - v["from_xy"], v["displacement_px"], atol=1e-5) for v in vectors
    )
    assert all(v["forward_backward_error_px"] <= 1.5 for v in vectors)
    assert all(
        d.get("smoothed_depth_m") is None
        for r in rows
        for d in r["detections"]
        if d["distance_status"] not in {"valid", "approximate"}
    )
    stereo = read("results/phase2/demo/stereo/validation.json")
    intrinsic, essential = np.array(stereo["intrinsics_matrix"]), np.array(stereo["essential_matrix"])
    inv = np.linalg.inv(intrinsic)
    assert np.allclose(inv.T @ essential @ inv, stereo["fundamental_matrix"])
    assert stereo["max_absolute_epipolar_residual"] < 1e-10 and stereo["max_roundtrip_error_m"] < 1e-10
    archive = Path("NavSight_ERIC_Robotics_Phase2_Verified_Submission.zip")
    if not archive.exists():
        archive = Path("NavSight_ERIC_Robotics_Final_Submission.zip")
    previous = read("results/phase2/archive_verification.json")
    assert digest(archive) == previous["sha256"]
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for item in models["artifacts"]:
            assert hashlib.sha256(z.read(item["path"])).hexdigest() == item["sha256"]
    files = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    tracked = sorted(
        (dict(path=p, bytes=Path(p).stat().st_size) for p in files if Path(p).is_file()),
        key=lambda i: -i["bytes"],
    )
    objects = subprocess.check_output(["git", "rev-list", "--objects", "--all"], text=True)
    listing = subprocess.check_output(
        ["git", "cat-file", "--batch-check=%(objecttype) %(objectname) %(objectsize) %(rest)"],
        input=objects,
        text=True,
    )
    blobs = []
    for line in listing.splitlines():
        kind, oid, size, *path = line.split(" ", 3)
        if kind == "blob":
            blobs.append(dict(oid=oid, bytes=int(size), path=path[0] if path else ""))
    oversized = [b for b in blobs if b["bytes"] > 100 * 1024**2]
    assert not oversized and not any(p.endswith(".zip") for p in files)
    report = dict(
        status="PASS",
        dataset_counts=dict(counts),
        derived_crops=30,
        distinct_non_crop_images=2095,
        source_counts=dict(Counter(r["source"] for r in data["records"])),
        duplicate_rows=dict(duplicates),
        unique_boxes={s: dict(v) for s, v in unique.items()},
        protected_sources=protected["counts"],
        cross_split_dhash_le5=near_pairs,
        minimum_roadwork_cross_split_gps_metres=gps_minimum,
        selected_candidate=selection["selected"],
        metrics=metrics,
        benchmarks=timing,
        additional_epochs={
            n: read(f"results/phase2/training/{n}/experiment.json")["completed_epochs"]
            for n in ("b_highres_frozen", "c_highres_unfrozen", "d_expanded")
        },
        decoded_video_frames=decoded,
        canvas=[1048, 406],
        lk_vectors=len(vectors),
        original_archive_bytes=archive.stat().st_size,
        original_archive_sha256=digest(archive),
        model_hashes="PASS",
        baseline_hashes="PASS",
        tracked_largest=tracked[:15],
        history_largest=sorted(blobs, key=lambda i: -i["bytes"])[:15],
        oversized_history_blobs=oversized,
    )
    (OUT / "independent_evidence_audit.json").write_text(json.dumps(report, indent=2))
    print(
        "PASS: stored metrics, data definitions, protected membership, model hashes, video/LK, stereo and Git sizes"
    )


if __name__ == "__main__":
    main()
