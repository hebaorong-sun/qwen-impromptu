from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence


def ensure_dir(path: Path) -> None:
    """若目录不存在就递归创建，用来兜底保存文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: Path, *, indent: int = 2) -> None:
    ensure_dir(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def quaternion_to_matrix(quat: Sequence[float]):
    """把 [w, x, y, z] 四元数转成 3x3 旋转矩阵。"""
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
    """把世界坐标系的点换算到自车坐标系。"""
    rot = quaternion_to_matrix(rotation)
    px = point[0] - translation[0]
    py = point[1] - translation[1]
    pz = point[2] - translation[2]
    # 正交矩阵的逆矩阵就是转置
    return (
        rot[0][0] * px + rot[1][0] * py + rot[2][0] * pz,
        rot[0][1] * px + rot[1][1] * py + rot[2][1] * pz,
        rot[0][2] * px + rot[1][2] * py + rot[2][2] * pz,
    )


def rotate_global_to_ego(vec: Sequence[float], rotation: Sequence[float]):
    """把世界系向量旋转到自车系。"""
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
    """返回 [0, 360) 范围的角度，+Y 方向视作车头前方（沿用 nuScenes 约定）。"""
    angle = math.degrees(math.atan2(x, -y))
    return angle if angle >= 0 else angle + 360.0


def rel_view_label(x: float, y: float) -> str:
    """
    按 (x, y) 粗略判断目标处于六视角中的哪一块，
    返回 front/front_left/front_right/back_left/back_right/back。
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
    根据视角顺序拼出提示词头部，用来罗列图片。

    参数说明：
        images: 键为带尖括号的视角名字，例如 '<FRONT VIEW>'。
        view_order: 期望展示的视角顺序（不带尖括号）。
    """
    lines = []
    for view in view_order:
        key = f"<{view}>"
        if key in images:
            lines.append(f"{key}:\n<image>\n")
    return "".join(lines)


def normalize_traffic_light_answer(text: str) -> str:
    """
    把模型或规则生成的信号灯回答规整到 Red/Green/Yellow/None 之一。

    输入可以包含任意大小写、附加标点或额外说明，函数会提取首个匹配项；
    若未匹配到已知枚举，则统一回退为 'None'。
    """
    if not isinstance(text, str):
        return "None"
    lowered = text.strip().lower()
    if not lowered:
        return "None"
    candidates = [
        ("red", "Red"),
        ("green", "Green"),
        ("yellow", "Yellow"),
        ("amber", "Yellow"),
        ("none", "None"),
        ("no", "None"),
    ]
    for token, canonical in candidates:
        if token in lowered:
            return canonical
    return "None"
