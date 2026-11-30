# Camera geometry and validation

For an upright object of measured physical height H metres, similar triangles give h/fy = H/Z,
so optical-axis depth Z = fy H / h. The bounding-box height h and vertical focal length fy must both
be in pixels in the same coordinate system. Width uses Z = fx W / w. The combined mode takes an
arithmetic mean only when both dimensions and object pose justify it; a discrepancy above 30% flags
unreliability. Height and width errors are correlated, not independent observations.

For the box centre (u,v), X = (u-cx)Z/fx and Y = (v-cy)Z/fy in a camera frame with x right, y down,
z forward. Range = sqrt(X²+Y²+Z²). This is the range to the selected reference point under the
assumed object geometry, not a reconstructed 3D object. The overlay displays **depth**, JSON also
contains approximate centre-point range.

Ultralytics returns boxes in original source-image coordinates after restoring its resize/letterbox.
NavSight scales fx,fy,cx,cy from the calibration resolution to that original source resolution.
It does not use model-input coordinates for depth. Unit tests explicitly compare depths before and
after resizing. This assumes a full-frame resize, not a crop or changed field of view. Cropped images
require adjusted principal points. Distorted source images are undistorted before detection when
calibration distortion coefficients are supplied, retaining the same intrinsic matrix.

## Calibration

Default 800-pixel focal lengths and physical class sizes are **demonstration assumptions**. They are
not camera calibration. Different COCO/BDD cameras do not share these intrinsics, so displayed metres
on those public images are illustrative approximate estimates, not measured physical distances.

Capture 15–25 sharp views of a flat 9x6 **inner-corner** chessboard, with varied tilt, distance and
position over the image. Measure square side in metres; keep focus/zoom/resolution fixed. Run:

```bash
python scripts/calibrate_camera.py calibration_images --columns 9 --rows 6 --square-m 0.025
```

The workflow uses findChessboardCorners, subpixel refinement and calibrateCamera. It rejects fewer
than eight usable views or mixed image sizes. RMS reprojection error and distortion are saved; low
reprojection error alone does not establish distance accuracy. Independently inspect corner detections
and repeat calibration if the scene coverage or fit is poor. Physical calibration was not executed here.

Alternative reference calibration: f = pixel_size * measured_depth / measured_size. Field-of-view
calibration: fx = width / (2 tan(horizontal_FOV/2)), similarly fy. FOV values must be in degrees at
the API boundary; the code converts to radians. Assumed FOV remains approximate.

## Failure handling and uncertainty

Nonfinite, out-of-bounds or zero-area boxes are rejected. Boxes smaller than four pixels along the
measurement axis are unavailable. Border-touching boxes are flagged as possibly truncated; known
occlusion can be passed to the estimator. A detector does not automatically know occlusion or tilt.
The source annotations' occlusion flag is not claimed as an inference-time capability.

Unknown size, tilted/foreshortened faces, occluded tops/bottoms, inaccurate boxes and focal error can
all bias depth. A 20% size error creates approximately a 20% depth error. The reported sensitivity
interval varies assumed size and focal length over configured fractional bounds; it is **not** a
calibrated probability/confidence interval. Detector confidence does not measure distance confidence.

The optional ground_depth function intersects a ray through a ground-contact point with a flat
ground plane using camera height and downward pitch. It rejects horizon/behind-camera intersections.
It is unit tested but not enabled in the CLI or physically validated. Do not use the elevated stop-sign
face as a ground-contact point.

## Physical validation procedure

Measure actual cone/barrier/sign-face dimensions and fixed optical-axis distances with a tape or
rangefinder. Capture multiple frames at 0.5, 1, 1.5, 2, 3 and 5 metres where safely practical. Include
off-axis/occluded cases separately. Fill `data/distance_measurements_template.csv`; `actual_m` must
represent the same quantity as the displayed depth, not an off-axis tape range. Record camera configuration,
resolution, object size and measurement method. Evaluate with `python scripts/evaluate_distance.py --csv ...`.
Never substitute public-image apparent geometry for measured ground truth.

`python scripts/evaluate_distance.py` generates deterministic synthetic forward-projection cases.
Their MAE/RMSE measure arithmetic correctness only. Physical accuracy remains unestablished.

## Stereo derivation and synthetic exercise

For rectified cameras with equal focal length f pixels and baseline B metres, xL = fX/Z,
xR = f(X-B)/Z; disparity d = xL-xR = fB/Z, hence Z = fB/d. Small disparity magnifies depth error:
|dZ/dd| = fB/d². Rectification makes corresponding epipolar lines horizontal. For calibrated cameras,
the essential matrix E = [t]x R relates normalized rays; F = K_R^-T E K_L^-1 relates pixel coordinates
through xR^T F xL = 0. This does not apply to unrelated monocular frames or establish stereo data in
BDD100K. `scripts/demo_stereo_geometry.py` executes synthetic rectified projection with known
focal length/baseline/depth, writes left/right images, disparity/depth CSV and plots, and checks
numeric depth recovery. Tests reject zero/nonfinite/nonphysical disparity. No real stereo experiment
was executed. Physical calibration remains pending by candidate request; the Phase 2 printable
board and capture procedure are in `docs/physical_validation_phase2.md`.

Reference: https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html
