"""Pinhole depth and selected-point range, in original image coordinates."""

from dataclasses import dataclass, replace
from math import isfinite, radians, sqrt, tan


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    calibrated: bool = False
    distortion: tuple = ()

    def __post_init__(self):
        if not all(isfinite(v) for v in (self.fx, self.fy, self.cx, self.cy, self.width, self.height)):
            raise ValueError("Intrinsics must be finite")
        if min(self.fx, self.fy, self.width, self.height) <= 0:
            raise ValueError("Focal lengths and image dimensions must be positive")
        if self.distortion and (
            len(self.distortion) not in (4, 5, 8, 12, 14) or not all(isfinite(v) for v in self.distortion)
        ):
            raise ValueError("Invalid distortion coefficients")

    def scaled(self, width: int, height: int):
        sx, sy = width / self.width, height / self.height
        return replace(
            self,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            width=width,
            height=height,
        )

    @classmethod
    def from_fov(cls, width, height, horizontal_deg, vertical_deg):
        if not 0 < horizontal_deg < 180 or not 0 < vertical_deg < 180:
            raise ValueError("FOV must lie strictly between 0 and 180 degrees")
        return cls(
            width / (2 * tan(radians(horizontal_deg) / 2)),
            height / (2 * tan(radians(vertical_deg) / 2)),
            width / 2,
            height / 2,
            width,
            height,
        )


def reference_focal(pixel_size, distance_m, physical_size_m):
    if not all(isfinite(v) and v > 0 for v in (pixel_size, distance_m, physical_size_m)):
        raise ValueError("Reference measurements must be finite and positive")
    return pixel_size * distance_m / physical_size_m


def estimate(box, camera: Camera, profile: dict, *, occluded=False):
    """Sensitivity interval is an assumption envelope, not a confidence interval."""
    result = dict(
        depth_m=None,
        range_m=None,
        distance_status="unavailable",
        distance_method="pinhole_" + profile.get("method", "height"),
        sensitivity_interval_m=None,
        warnings=[],
    )
    if len(box) != 4 or not all(isfinite(float(v)) for v in box):
        result["warnings"].append("invalid_box")
        return result
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > camera.width or y2 > camera.height:
        result["warnings"].append("invalid_box")
        return result
    method = profile.get("method", "height")
    if method not in {"height", "width", "combined"}:
        raise ValueError("Unknown measurement method")
    values = []
    for axis, pixels, focal in (("height", y2 - y1, camera.fy), ("width", x2 - x1, camera.fx)):
        if method not in {axis, "combined"}:
            continue
        size = profile.get(axis + "_m")
        if size is None or not isfinite(size) or size <= 0:
            result["warnings"].append("unknown_physical_size")
            return result
        if pixels < 4:
            result["warnings"].append("too_small")
            return result
        values.append(focal * size / pixels)
    z = sum(values) / len(values)
    if not 0.05 <= z <= 200:
        result["warnings"].append("implausible_depth")
        return result
    if len(values) == 2 and max(values) / min(values) > 1.3:
        result["warnings"].append("inconsistent_dimensions_or_pose")
    if occluded:
        result["warnings"].append("occluded")
    if min(x1, y1) <= 1 or x2 >= camera.width - 1 or y2 >= camera.height - 1:
        result["warnings"].append("possibly_truncated")
    if not camera.calibrated:
        result["warnings"].append("assumed_intrinsics")
    if not profile.get("measured", False):
        result["warnings"].append("assumed_object_dimensions")
    u, v = (x1 + x2) / 2, (y1 + y2) / 2
    result.update(
        depth_m=z,
        range_m=z * sqrt(1 + ((u - camera.cx) / camera.fx) ** 2 + ((v - camera.cy) / camera.fy) ** 2),
    )
    result["distance_status"] = (
        "unreliable"
        if any(
            w in result["warnings"]
            for w in ("occluded", "possibly_truncated", "inconsistent_dimensions_or_pose")
        )
        else ("approximate" if result["warnings"] else "valid")
    )
    uncertainty = profile.get("relative_size_uncertainty", 0.2)
    focal_uncertainty = profile.get("relative_focal_uncertainty", 0.1)
    if not 0 <= uncertainty < 1 or not 0 <= focal_uncertainty < 1:
        raise ValueError("Relative uncertainties must be in [0, 1)")
    result["sensitivity_interval_m"] = [
        z * (1 - uncertainty) * (1 - focal_uncertainty),
        z * (1 + uncertainty) * (1 + focal_uncertainty),
    ]
    return result


def ground_depth(u, v, camera, camera_height_m, pitch_deg):
    """Ray/ground intersection; camera y points down, pitch is positive downward."""
    from math import cos, sin

    if camera_height_m <= 0 or not all(isfinite(x) for x in (u, v, camera_height_m, pitch_deg)):
        raise ValueError("Invalid ground geometry")
    p = radians(pitch_deg)
    y = (v - camera.cy) / camera.fy
    downward = sin(p) + y * cos(p)
    forward = cos(p) - y * sin(p)
    if downward <= 1e-6 or forward <= 0:
        return None
    return camera_height_m * forward / downward
