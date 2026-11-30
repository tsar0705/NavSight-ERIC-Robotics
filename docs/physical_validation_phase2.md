# Physical validation — pending

The candidate confirmed that a camera, tape and measured rigid reference are unavailable. No physical capture, focal calibration or real distance error has been measured. Existing distances use assumed intrinsics and object heights; synthetic geometry checks do not validate physical accuracy.

Prepared assets are in `results/phase2/physical_validation/`. Print the SVG at 100% without fit-to-page. Check several squares with a ruler: each must be 20 mm. Affix it flat to a rigid backing. The board has 9 by 6 inner corners.

When equipment becomes available:

1. Fix the camera resolution and disable digital zoom. Capture at least 15 sharp chessboard images, covering the centre, edges, tilt and several distances. Keep the entire board visible. Do not change focus/zoom after calibration.
2. Run `python scripts/calibrate_camera.py --help`, then supply the captured image directory, 9 columns, 6 rows and square size 0.020 m. Inspect the saved RMS reprojection error and retained views. Reprojection error alone is not a real distance validation.
3. Measure a rigid object's vertical height. Place it upright, facing the camera, with its centre near the optical axis. Measure optical-axis depth from the camera centre rather than slant range. Use several depths spanning the intended operating range and repeat each measurement.
4. Record original images, measured height/depth, exact pixel box height and the pipeline estimate in the empty CSV. Keep partially occluded, tilted and truncated cases separate. Do not use nominal cone or sign dimensions as measured ground truth.
5. Report count, signed bias, MAE, median absolute error, relative error and errors by range. Preserve failures. Calibrating intrinsics does not remove bounding-box, object-height, tilt or occlusion uncertainty.

After filling real rows, run `python scripts/evaluate_physical_reference.py --csv results/phase2/physical_validation/reference_measurements.csv --camera configs/calibrated_camera.yaml --output results/phase2/physical_validation/measured_errors.json`. The evaluator refuses an empty template, nonfinite/nonpositive measurements and an uncalibrated camera. Its arithmetic unit fixtures are explicitly synthetic tests, not physical validation evidence.

The illustrative homography and synthetic stereo demonstration are separate exercises. Neither supplies measured monocular depth calibration.
