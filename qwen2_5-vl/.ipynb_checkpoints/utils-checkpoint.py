from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence


def ensure_dir(path: Path) -> None:
    """Create parent directory for *path* if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: Path, *, indent: int = 2) -> None:
    ensure_dir(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def quaternion_to_matrix(quat: Sequence[float]):
    """Convert [w, x, y, z] quaternion into a 3x3 rotation matrix."""
    if len(quat) != 4:
        raise ValueError(f"Quaternion must have 4 elements, got {len(quat)}")
    w, x, y, z = quat
    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z
    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z
    return (
        (ww + xx - yy - zz, 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), ww - xx + yy - zz, 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), ww - xx - yy + zz),
    )


def transform_global_to_ego(point: Sequence[float], translation: Sequence[float], rotation: Sequence[float]):
    """Transform a point expressed in the global/world frame into the ego-vehicle frame."""
    rot = quaternion_to_matrix(rotation)
    px = point[0] - translation[0]
    py = point[1] - translation[1]
    pz = point[2] - translation[2]
    # inverse rotation equals transpose for orthonormal matrices
    return (
        rot[0][0] * px + rot[1][0] * py + rot[2][0] * pz,
        rot[0][1] * px + rot[1][1] * py + rot[2][1] * pz,
        rot[0][2] * px + rot[1][2] * py + rot[2][2] * pz,
    )


def rotate_global_to_ego(vec: Sequence[float], rotation: Sequence[float]):
    """Rotate a vector from global frame to ego-vehicle frame."""
    rot = quaternion_to_matrix(rotation)
    vx, vy, vz = vec
    return (
        rot[0][0] * vx + rot[1][0] * vy + rot[2][0] * vz,
        rot[0][1] * vx + rot[1][1] * vy + rot[2][1] * vz,
        rot[0][2] * vx + rot[1][2] * vy + rot[2][2] * vz,
    )


def magnitude(vec: Sequence[float]) -> float:
    return float(math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]))


def angle_deg(x: float, y: float) -> float:
    """Return angle in [0, 360) degrees where +Y is forward (nuScenes convention)."""
    angle = math.degrees(math.atan2(x, -y))
    return angle if angle >= 0 else angle + 360.0


def rel_view_label(x: float, y: float) -> str:
    """
    Coarsely assign a (x, y) position to one of six surround views.
    Returns one of: 'front', 'front_left', 'front_right', 'back_left', 'back_right', 'back'.
    """
    a = angle_deg(x, y)
    if 60.0 <= a < 120.0:
        return "front"
    if 120.0 <= a < 180.0:
        return "front_left"
    if 0.0 <= a < 60.0:
        return "front_right"
    if 180.0 <= a < 240.0:
        return "back_left"
    if 300.0 <= a < 360.0:
        return "back_right"
    return "back"


def render_image_prompt(images: Mapping[str, str], view_order: Iterable[str]) -> str:
    """
    Render the textual header that enumerates the images in `images`.

    Args:
        images: mapping whose keys should include the view label with angle brackets,
                e.g. '<FRONT VIEW>'.
        view_order: iterable of view labels (without angle brackets) that defines order.
    """
    lines = []
    for view in view_order:
        key = f"<{view}>"
        if key in images:
            lines.append(f"{key}:\n<image>\n")
    return "".join(lines)
