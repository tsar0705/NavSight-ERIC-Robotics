"""Educational synthetic rectified stereo with known 3D points; no real stereo claim."""

import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from navsight.stereo import stereo_depth


def main():
    out = Path("results/phase2/demo/stereo")
    out.mkdir(parents=True, exist_ok=True)
    f, baseline, cx, cy = 400.0, 0.12, 320.0, 180.0
    points = np.array([[-0.4, 0.1, 2], [-0.1, -0.1, 4], [0.2, 0.1, 8], [0.4, 0.4, 12]])
    left = np.column_stack([f * points[:, 0] / points[:, 2] + cx, f * points[:, 1] / points[:, 2] + cy])
    right = np.column_stack([f * (points[:, 0] - baseline) / points[:, 2] + cx, left[:, 1]])
    disparity = left[:, 0] - right[:, 0]
    recovered = stereo_depth(f, baseline, disparity)
    intrinsics = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    essential = np.array([[0.0, 0, 0], [0, 0, baseline], [0, -baseline, 0]])
    inverse = np.linalg.inv(intrinsics)
    fundamental = inverse.T @ essential @ inverse
    left_h = np.column_stack([left, np.ones(len(left))])
    right_h = np.column_stack([right, np.ones(len(right))])
    residuals = np.einsum("ni,ij,nj->n", right_h, fundamental, left_h)
    rows = [
        dict(
            point=i,
            x_left_px=float(a[0]),
            x_right_px=float(b[0]),
            disparity_px=float(d),
            specified_depth_m=float(z),
            recovered_depth_m=float(r),
        )
        for i, (a, b, d, z, r) in enumerate(zip(left, right, disparity, points[:, 2], recovered))
    ]
    with (out / "known_geometry.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        experiment="SYNTHETIC known rectified projection only",
        focal_px=f,
        baseline_m=baseline,
        intrinsics_matrix=intrinsics.tolist(),
        specified_points_xyz_m=points.tolist(),
        camera_rotation=np.eye(3).tolist(),
        camera_translation_m=[-baseline, 0, 0],
        essential_matrix=essential.tolist(),
        fundamental_matrix=fundamental.tolist(),
        epipolar_constraint="x_right.T @ F @ x_left = 0; known synthetic correspondences",
        max_absolute_epipolar_residual=float(np.abs(residuals).max()),
        max_rectified_vertical_disparity_px=float(np.abs(left[:, 1] - right[:, 1]).max()),
        max_roundtrip_error_m=float(np.max(np.abs(recovered - points[:, 2]))),
        points=rows,
        real_stereo_data="not supplied",
        monocular_pipeline="separate; no BDD frame pairing used",
    )
    (out / "validation.json").write_text(json.dumps(report, indent=2))
    d = np.linspace(1, 100, 300)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(d, stereo_depth(f, baseline, d), label="Z = fB / d")
    ax.scatter(disparity, recovered, label="Known synthetic points")
    ax.set(
        xlabel="Rectified disparity (pixels)", ylabel="Depth (m)", title="Synthetic stereo: f=400px, B=0.12m"
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "disparity_depth.png", dpi=160)
    plt.close(fig)
    canvas = np.full((400, 1280, 3), 235, np.uint8)
    for panel, label in [(0, "Left camera"), (640, "Right camera")]:
        cv2.putText(canvas, label, (panel + 12, 28), 0, 0.7, (20, 20, 20), 2)
        for y in range(60, 340, 40):
            cv2.line(canvas, (panel, y), (panel + 639, y), (210, 210, 210), 1)
    colors = [(40, 70, 210), (40, 160, 40), (210, 100, 20), (160, 40, 160)]
    for i, (a, b, d) in enumerate(zip(left, right, disparity)):
        pa = tuple(np.rint(a).astype(int))
        pb = (round(b[0]) + 640, round(b[1]))
        cv2.line(canvas, pa, pb, colors[i], 1)
        for point in (pa, pb):
            cv2.circle(canvas, point, 6, colors[i], -1)
        cv2.putText(
            canvas, f"P{i}: d={d:.1f}px Z={recovered[i]:.1f}m", (15, 315 + i * 17), 0, 0.42, colors[i], 1
        )
    cv2.putText(
        canvas,
        "SYNTHETIC: known correspondences. Each panel has its own pixel x-origin.",
        (15, 390),
        0,
        0.55,
        (20, 20, 20),
        1,
    )
    cv2.imwrite(str(out / "synthetic_rectified_stereo.jpg"), canvas)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
