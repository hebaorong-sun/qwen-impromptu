from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from tqdm import tqdm

from . import utils
from .model_qwen import QwenRequest


# -----------------------------------------------------------------------------
# 常量与查表
# -----------------------------------------------------------------------------
VIEW_ORDER = [
    "FRONT VIEW",
    "FRONT LEFT VIEW",
    "FRONT RIGHT VIEW",
    "BACK LEFT VIEW",
    "BACK RIGHT VIEW",
    "BACK VIEW",
]

# 传感器通道（不区分大小写）映射到六视角标签。
CHANNEL_TO_VIEW = {
    "FRONT_PINHOLE_WIDE": "FRONT VIEW",
    "FRONT_PINHOLE_NORMAL": "FRONT VIEW",
    "FRONT_PINHOLE": "FRONT VIEW",
    "CAM_FRONT": "FRONT VIEW",
    "FRONT": "FRONT VIEW",
    "FRONT_LIDAR": None,
    "LEFT_FORWARD_PINHOLE": "FRONT LEFT VIEW",
    "CAM_FRONT_LEFT": "FRONT LEFT VIEW",
    "LEFT_FORWARD": "FRONT LEFT VIEW",
    "RIGHT_FORWARD_PINHOLE": "FRONT RIGHT VIEW",
    "CAM_FRONT_RIGHT": "FRONT RIGHT VIEW",
    "RIGHT_FORWARD": "FRONT RIGHT VIEW",
    "LEFT_BACKWARD_PINHOLE": "BACK LEFT VIEW",
    "LEFT_REAR_PINHOLE": "BACK LEFT VIEW",
    "CAM_BACK_LEFT": "BACK LEFT VIEW",
    "LEFT_BACKWARD": "BACK LEFT VIEW",
    "RIGHT_BACKWARD_PINHOLE": "BACK RIGHT VIEW",
    "RIGHT_REAR_PINHOLE": "BACK RIGHT VIEW",
    "CAM_BACK_RIGHT": "BACK RIGHT VIEW",
    "RIGHT_BACKWARD": "BACK RIGHT VIEW",
    "REAR_PINHOLE": "BACK VIEW",
    "REAR_PINHOLE_WIDE": "BACK VIEW",
    "CAM_BACK": "BACK VIEW",
    "REAR": "BACK VIEW",
}

VRU_TYPES = {3, 4}  # 行人与骑行类 ID
TYPE_NAME = {
    0: "unknown",
    1: "unknown_movable",
    2: "unknown_unmovable",
    3: "pedestrian",
    4: "cyclist",
    5: "vehicle",
}
SUB_TYPE_NAME = {
    0: "unknown",
    1: "unknown_movable",
    2: "unknown_unmovable",
    3: "car",
    4: "van",
    5: "truck",
    6: "bus",
    7: "cyclist",
    8: "motorcyclist",
    9: "tricyclist",
    10: "pedestrian",
    11: "traffic_cone",
    12: "small_vehicle",
    13: "large_vehicle",
    14: "non_motor",
}

NAVIGATION_FROM_PATH = {
    "STRAIGHT": "go straight",
    "LEFT_CHANGE": "change to the left lane",
    "RIGHT_CHANGE": "change to the right lane",
    "LEFT_TURN": "turn left",
    "RIGHT_TURN": "turn right",
    "STOP": "stop",
}

LOCATION_DEFAULT_ORIGINS: Dict[str, Tuple[float, float]] = {
    "boston-seaport": (-71.040728, 42.346997),
    "singapore-hollandvillage": (103.793022, 1.310222),
    "singapore-queenstown": (103.784877, 1.294890),
    "singapore-onenorth": (103.787444, 1.299147),
    "suzhou, qidongqu": (120.628431, 31.424630),
    "suzhou,qidongqu": (120.628431, 31.424630),
}


def _normalize_location_tokens(raw: str) -> List[str]:
    """生成一组用于匹配 location 名称的变体，兼容大小写/分隔符差异。"""
    base = str(raw).strip().lower()
    if not base:
        return []
    variants = {base}
    # 替换常见分隔符
    for sep in [",", "_", "-", "/"]:
        for item in list(variants):
            variants.add(item.replace(sep, " "))
            variants.add(item.replace(sep, ""))
    # 去重空格，并追加无空格版本
    normalized = set()
    for item in variants:
        compact = "".join(item.split())
        spaced = " ".join(item.split())
        if compact:
            normalized.add(compact)
        if spaced:
            normalized.add(spaced)
    return sorted(normalized)


LOCATION_KEY_INDEX: Dict[str, Tuple[float, float]] = {}
for name, coord in LOCATION_DEFAULT_ORIGINS.items():
    for key in _normalize_location_tokens(name):
        LOCATION_KEY_INDEX.setdefault(key, coord)


class GeoConverter:
    """Approximate local-meter coordinates to geodetic lon/lat using a shared origin."""

    def __init__(self, origin: Optional[Tuple[float, float]] = None) -> None:
        self._origin = origin
        if origin:
            self._prepare_scale(origin[1])
        else:
            self._meters_per_deg_lat = None
            self._meters_per_deg_lon = None

    def _prepare_scale(self, lat_deg: float) -> None:
        lat_rad = math.radians(lat_deg)
        # Use a common local projection approximation (see Snyder, 1987).
        self._meters_per_deg_lat = (
            111132.92
            - 559.82 * math.cos(2 * lat_rad)
            + 1.175 * math.cos(4 * lat_rad)
            - 0.0023 * math.cos(6 * lat_rad)
        )
        self._meters_per_deg_lon = (
            111412.84 * math.cos(lat_rad)
            - 93.5 * math.cos(3 * lat_rad)
            + 0.118 * math.cos(5 * lat_rad)
        )
        # Guard against degenerate scales near the poles.
        if abs(self._meters_per_deg_lon) < 1e-3:
            self._meters_per_deg_lon = 1e-3
        if abs(self._meters_per_deg_lat) < 1e-3:
            self._meters_per_deg_lat = 1e-3

    @property
    def has_origin(self) -> bool:
        return self._origin is not None and self._meters_per_deg_lat is not None

    def to_lonlat(self, xy: Sequence[float]) -> Tuple[float, float]:
        if not self.has_origin or len(xy) < 2:
            raise ValueError("GeoConverter requires an origin and 2D coordinates to convert.")
        x, y = xy[0], xy[1]
        origin_lon, origin_lat = self._origin
        lon = origin_lon + x / self._meters_per_deg_lon
        lat = origin_lat + y / self._meters_per_deg_lat
        return lon, lat

    def format(self, xy: Sequence[float], precision: int = 6) -> str:
        if self.has_origin and len(xy) >= 2:
            lon, lat = self.to_lonlat(xy)
            return f"{lon:.{precision}f},{lat:.{precision}f}"
        if len(xy) < 2:
            return "0.000000,0.000000"
        return f"{xy[0]:.{precision}f},{xy[1]:.{precision}f}"


def _normalize_channel(channel: str) -> str:
    return channel.upper()


def _to_view_label(channel: str) -> Optional[str]:
    norm = _normalize_channel(channel)
    return CHANNEL_TO_VIEW.get(norm)


def _format_speed(speed: float) -> str:
    return f"{speed:.1f}"


def _format_distance_description(x: float, y: float) -> str:
    if x >= 0:
        longitudinal = f"{abs(int(round(x)))} meters ahead"
    else:
        longitudinal = f"{abs(int(round(x)))} meters behind"
    if y >= 0:
        lateral = f"{abs(int(round(y)))} meters to the left"
    else:
        lateral = f"{abs(int(round(y)))} meters to the right"
    return f"{longitudinal}, {lateral}"


def _driving_decision_text(speed_plan: str, path_plan: str) -> str:
    speed_plan = speed_plan.upper()
    path_plan = path_plan.upper()
    if speed_plan == "STOP":
        return "stop the car"
    speed_action = {
        "KEEP": "maintain the current speed",
        "ACCELERATE": "accelerate",
        "DECELERATE": "decelerate",
    }.get(speed_plan, "maintain the current speed")
    path_action = {
        "STRAIGHT": "go straight",
        "LEFT_CHANGE": "change to the left lane",
        "RIGHT_CHANGE": "change to the right lane",
        "LEFT_TURN": "turn left",
        "RIGHT_TURN": "turn right",
    }.get(path_plan, "go straight")
    return f"{speed_action} and {path_action}"


def _speed_plan_from_series(speeds: List[float], stop_thresh: float = 0.5,
                            accel_thresh: float = 1.5, decel_thresh: float = -1.5) -> List[str]:
    plans = []
    n = len(speeds)
    for i, curr in enumerate(speeds):
        future_idx = min(n - 1, i + 2)
        dv = speeds[future_idx] - curr
        if curr <= stop_thresh:
            plans.append("STOP")
        elif dv >= accel_thresh:
            plans.append("ACCELERATE")
        elif dv <= decel_thresh:
            plans.append("DECELERATE")
        else:
            plans.append("KEEP")
    return plans


def _path_plan_from_xy(xy_series: List[Tuple[float, float]], angle_thresh: float = 8.0,
                       lat_thresh: float = 1.5) -> List[str]:
    if not xy_series:
        return []
    plans = []
    n = len(xy_series)
    for i in range(n):
        j0 = max(0, i - 2)
        j1 = min(n - 1, i + 2)
        seg = xy_series[j0:j1 + 1]
        if len(seg) < 3:
            plans.append("STRAIGHT")
            continue
        start_vec = (seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])
        end_vec = (seg[-1][0] - seg[-2][0], seg[-1][1] - seg[-2][1])
        start_angle = math.degrees(math.atan2(start_vec[1], start_vec[0]))
        end_angle = math.degrees(math.atan2(end_vec[1], end_vec[0]))
        angle_diff = end_angle - start_angle
        while angle_diff <= -180:
            angle_diff += 360
        while angle_diff > 180:
            angle_diff -= 360
        # 计算末点到首线段的横向距离
        x1, y1 = seg[0]
        x2, y2 = seg[1]
        xn, yn = seg[-1]
        A = y2 - y1
        B = x1 - x2
        C = x2 * y1 - x1 * y2
        denom = math.sqrt(A * A + B * B) or 1.0
        lat_dis = abs(A * xn + B * yn + C) / denom
        plan = "STRAIGHT"
        if lat_dis <= lat_thresh and abs(angle_diff) <= angle_thresh:
            plan = "STRAIGHT"
        elif angle_diff <= -angle_thresh:
            plan = "RIGHT_TURN"
        elif angle_diff >= angle_thresh:
            plan = "LEFT_TURN"
        else:
            plan = "RIGHT_CHANGE" if angle_diff < 0 else "LEFT_CHANGE"
        plans.append(plan)
    return plans


@dataclass
class EgoFrame:
    sample_token: str
    timestamp: int
    ego_pose_token: str
    translation: Tuple[float, float, float]
    rotation: Tuple[float, float, float, float]
    speed: float
    speed_plan: str
    path_plan: str


@dataclass
class DynamicObject:
    id: int
    type: str
    sub_type: str
    world_position: Tuple[float, float, float]
    ego_position: Tuple[float, float, float]
    velocity: Tuple[float, float, float]
    speed: float
    distance: float
    rel_view: str
    speed_plan: str
    path_plan: str


class W7PromptGenerator:
    """
    针对每个关键帧生成六条问答，其中 Q1/Q2/Q6 用规则直接给答案，
    Q3-Q5 留空，后续交给多模态模型补全。
    """

    def __init__(
        self,
        clip_root: Path,
        *,
        vru_distance: float = 20.0,
        q2_distance: float = 40.0,
        show_progress: bool = True,
    ) -> None:
        self.clip_root = Path(clip_root)
        self.meta_dir = self.clip_root / "meta"
        self.vru_distance = vru_distance
        self.q2_distance = q2_distance
        self.show_progress = show_progress

        # 基础元数据
        self.samples = utils.load_json(self.meta_dir / "sample.json")
        self.sample_data = utils.load_json(self.meta_dir / "sample_data.json")
        self.sensor = utils.load_json(self.meta_dir / "sensor.json")
        self.calibrated_sensor = utils.load_json(self.meta_dir / "calibrated_sensor.json")
        self.ego_pose = utils.load_json(self.meta_dir / "ego_pose.json")
        self.can_bus = self._load_optional("can_bus.json", default=[])
        self.navi = self._load_optional("navi.json", default=[])
        self.annotations = self._load_annotation()
        self.geo_converter = GeoConverter(self._load_geo_origin())

        # 常用索引
        self.ego_pose_by_token = {e["token"]: e for e in self.ego_pose}
        self.sensor_by_token = {s["token"]: s for s in self.sensor}
        self.calibrated_by_token = {c["token"]: c for c in self.calibrated_sensor}

        self.sample_data_by_sample: Dict[str, List[dict]] = {}
        for sd in self.sample_data:
            self.sample_data_by_sample.setdefault(sd["sample_token"], []).append(sd)
        for entries in self.sample_data_by_sample.values():
            entries.sort(key=lambda x: x.get("timestamp", 0))

        self.can_bus_by_sample = self._index_can_bus()
        self.navi_by_sample = {entry["sample_token"]: entry for entry in self.navi if "sample_token" in entry}

        self.ego_frames = self._compute_ego_frames()

    # ------------------------------------------------------------------
    # 对外主流程
    # ------------------------------------------------------------------
    def generate(self) -> Tuple[List[Dict], List[QwenRequest]]:
        frames: List[Dict] = []
        model_reqs: List[QwenRequest] = []
        iterator: Iterable[EgoFrame]
        if self.show_progress:
            iterator = tqdm(self.ego_frames, desc="Building prompts", unit="frame")
        else:
            iterator = self.ego_frames

        for ego in iterator:
            frame = self._build_frame_record(ego)
            frames.append(frame)
            for qa in frame["qa_pairs"]:
                if qa.get("needs_inference"):
                    prompt = qa["question"].replace("{{images}}", utils.render_image_prompt(qa["images"], VIEW_ORDER))
                    qa["prompt"] = prompt
                    model_reqs.append(
                        QwenRequest(
                            sample_token=frame["sample_token"],
                            qa_index=qa["qa_index"],
                            question=prompt,
                            images=qa["images"],
                        )
                    )
        return frames, model_reqs

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------
    def _load_optional(self, filename: str, default):
        path = self.meta_dir / filename
        if path.exists():
            return utils.load_json(path)
        return default

    def _load_annotation(self) -> Dict[str, dict]:
        """
        读取感知标注信息。

        优先级：
            1. meta/anno_perc_obstacles_3d.json（旧格式，集中存储）
            2. annotations/*.json（新版，每个关键帧一个文件）
        返回值用 sample_token 做键，便于后面直接查。
        """
        legacy_path = self.meta_dir / "anno_perc_obstacles_3d.json"
        if legacy_path.exists():
            data = utils.load_json(legacy_path)
            if isinstance(data, dict):
                return data
            return {entry["sample_token"]: entry for entry in data}

        ann_dir = self.clip_root / "annotations"
        if not ann_dir.exists():
            return {}

        annotations: Dict[str, dict] = {}
        for ann_file in ann_dir.glob("*.json"):
            try:
                entry = utils.load_json(ann_file)
            except Exception:
                continue
            sample_token = entry.get("sample_token")
            if not sample_token:
                continue
            annotations[sample_token] = entry
        return annotations

    @staticmethod
    def _extract_origin_from_dict(data) -> Optional[Tuple[float, float]]:
        if not isinstance(data, dict):
            return None

        def _get_pair(obj) -> Optional[Tuple[float, float]]:
            if not isinstance(obj, dict):
                return None
            lon = obj.get("lon") or obj.get("lng") or obj.get("longitude")
            lat = obj.get("lat") or obj.get("latitude")
            if lon is None or lat is None:
                return None
            try:
                return float(lon), float(lat)
            except (TypeError, ValueError):
                return None

        candidates = [
            data.get("origin"),
            data.get("geo_origin"),
            data.get("origin_geo"),
            data.get("originGeo"),
            data.get("geoOrigin"),
        ]
        for cand in candidates:
            pair = _get_pair(cand)
            if pair:
                return pair

        lon = data.get("origin_lon") or data.get("longitude") or data.get("lon")
        lat = data.get("origin_lat") or data.get("latitude") or data.get("lat")
        if lon is None or lat is None:
            return None
        try:
            return float(lon), float(lat)
        except (TypeError, ValueError):
            return None

    def _load_geo_origin(self) -> Optional[Tuple[float, float]]:
        env_lon = os.environ.get("W7_ORIGIN_LON")
        env_lat = os.environ.get("W7_ORIGIN_LAT")
        if env_lon and env_lat:
            try:
                return float(env_lon), float(env_lat)
            except ValueError:
                pass

        prompt_path = self.meta_dir / "prompt.json"
        if prompt_path.exists():
            try:
                prompt_meta = utils.load_json(prompt_path)
            except Exception:
                prompt_meta = None
            origin = self._extract_origin_from_dict(prompt_meta) if prompt_meta else None
            if origin:
                return origin

        scene_path = self.meta_dir / "scene.json"
        if scene_path.exists():
            try:
                scene_meta = utils.load_json(scene_path)
            except Exception:
                scene_meta = None
            scene_entry = None
            if isinstance(scene_meta, list) and scene_meta:
                scene_entry = scene_meta[0]
                origin = self._extract_origin_from_dict(scene_entry)
            else:
                scene_entry = scene_meta if isinstance(scene_meta, dict) else None
                origin = self._extract_origin_from_dict(scene_entry)
            if origin:
                return origin
            if scene_entry and scene_entry.get("location"):
                for variant in _normalize_location_tokens(scene_entry["location"]):
                    if variant in LOCATION_KEY_INDEX:
                        return LOCATION_KEY_INDEX[variant]

        return None

    def _index_can_bus(self) -> Dict[str, dict]:
        index: Dict[str, dict] = {}
        for item in self.can_bus:
            sample_token = item.get("sample_token")
            if not sample_token:
                continue
            if item.get("is_key_frame"):
                # 优先使用关键帧的整车信息
                index[sample_token] = item
            elif sample_token not in index:
                index[sample_token] = item
        return index

    def _compute_ego_frames(self) -> List[EgoFrame]:
        frames: List[EgoFrame] = []
        if not self.samples:
            return frames

        origin_translation = None
        origin_rotation = None

        xy_series: List[Tuple[float, float]] = []
        timestamp_series: List[int] = []
        speed_series: List[float] = []

        ego_pose_tokens: List[str] = []
        translations: List[Tuple[float, float, float]] = []
        rotations: List[Tuple[float, float, float, float]] = []

        for sample in self.samples:
            sample_token = sample["token"]
            timestamp = sample["timestamp"]
            primary_sd = self._select_primary_sample_data(sample_token)
            if not primary_sd:
                continue
            ego_pose_token = primary_sd["ego_pose_token"]
            ego = self.ego_pose_by_token[ego_pose_token]
            translation = tuple(ego["translation"])
            rotation = tuple(ego["rotation"])
            if origin_translation is None:
                origin_translation = translation
                origin_rotation = rotation
            local = utils.transform_global_to_ego(translation, origin_translation, origin_rotation)
            xy_series.append((local[0], local[1]))
            timestamp_series.append(timestamp)
            ego_pose_tokens.append(ego_pose_token)
            translations.append(translation)
            rotations.append(rotation)
            speed_series.append(self._lookup_vehicle_speed(sample_token))

        if not xy_series:
            return frames

        # 用位置增量补齐缺失的车速
        speeds = self._fill_speed_series(speed_series, xy_series, timestamp_series)
        speed_plans = _speed_plan_from_series(speeds)
        path_plans = _path_plan_from_xy(xy_series)

        for i, sample in enumerate(self.samples[:len(xy_series)]):
            frames.append(
                EgoFrame(
                    sample_token=sample["token"],
                    timestamp=sample["timestamp"],
                    ego_pose_token=ego_pose_tokens[i],
                    translation=translations[i],
                    rotation=rotations[i],
                    speed=speeds[i],
                    speed_plan=speed_plans[i],
                    path_plan=path_plans[i] if i < len(path_plans) else "STRAIGHT",
                )
            )
        return frames

    def _fill_speed_series(self, base_speed: List[float], xy_series: List[Tuple[float, float]], timestamps: List[int]) -> List[float]:
        speeds = []
        for i, speed in enumerate(base_speed):
            if speed is not None:
                speeds.append(float(speed))
                continue
            if i == 0:
                speeds.append(0.0)
                continue
            dt = (timestamps[i] - timestamps[i - 1]) / 1e6
            if dt <= 0:
                speeds.append(speeds[-1])
                continue
            dx = xy_series[i][0] - xy_series[i - 1][0]
            dy = xy_series[i][1] - xy_series[i - 1][1]
            dist = math.hypot(dx, dy)
            speeds.append(dist / dt)
        return speeds

    def _lookup_vehicle_speed(self, sample_token: str) -> Optional[float]:
        entry = self.can_bus_by_sample.get(sample_token)
        if not entry:
            return None
        return entry.get("vehicle_spd")

    def _select_primary_sample_data(self, sample_token: str) -> Optional[dict]:
        entries = self.sample_data_by_sample.get(sample_token)
        if not entries:
            return None
        # 优先挑选前视相机的关键帧
        for entry in entries:
            if entry.get("is_key_frame") and entry.get("fileformat") == "jpg":
                channel = self._channel_for_sample_data(entry)
                if channel and "FRONT" in channel.upper():
                    return entry
        # 其次挑任意关键帧
        for entry in entries:
            if entry.get("is_key_frame"):
                return entry
        # 最后兜底用列表里的第一条
        return entries[0]

    def _channel_for_sample_data(self, sd: dict) -> Optional[str]:
        cal_token = sd.get("calibrated_sensor_token")
        if not cal_token:
            return None
        sensor_token = self.calibrated_by_token.get(cal_token, {}).get("sensor_token")
        if not sensor_token:
            return None
        return self.sensor_by_token.get(sensor_token, {}).get("channel")

    def _images_for_sample(self, sample_token: str) -> Dict[str, str]:
        images: Dict[str, str] = {}
        entries = self.sample_data_by_sample.get(sample_token, [])
        for entry in entries:
            if not entry.get("is_key_frame"):
                continue
            if entry.get("fileformat") not in {"jpg", "png", "jpeg"}:
                continue
            channel = self._channel_for_sample_data(entry)
            if not channel:
                continue
            view = _to_view_label(channel)
            if not view:
                continue
            key = f"<{view}>"
            if key not in images:
                images[key] = entry["filename"]
        return images

    def _collect_dynamic_objects(self, ego: EgoFrame) -> List[DynamicObject]:
        entry = self.annotations.get(ego.sample_token)
        if not entry:
            return []
        objects = []
        for obs in entry.get("perception_obstacle", []):
            world_pos = (
                float(obs["position"]["x"]),
                float(obs["position"]["y"]),
                float(obs["position"].get("z", 0.0)),
            )
            ego_pos = utils.transform_global_to_ego(world_pos, ego.translation, ego.rotation)
            vel_world = (
                float(obs["velocity"]["x"]),
                float(obs["velocity"]["y"]),
                float(obs["velocity"].get("z", 0.0)),
            )
            vel_ego = utils.rotate_global_to_ego(vel_world, ego.rotation)
            rel_view = utils.rel_view_label(ego_pos[0], ego_pos[1])
            speed = math.sqrt(vel_ego[0] * vel_ego[0] + vel_ego[1] * vel_ego[1] + vel_ego[2] * vel_ego[2])
            distance = math.hypot(ego_pos[0], ego_pos[1])
            speed_plan = self._object_speed_plan(speed)
            path_plan = self._object_path_plan(vel_ego)
            objects.append(
                DynamicObject(
                    id=int(obs.get("id", len(objects) + 1)),
                    type=TYPE_NAME.get(int(obs.get("type", 0)), "unknown"),
                    sub_type=SUB_TYPE_NAME.get(int(obs.get("sub_type", 0)), "unknown"),
                    world_position=world_pos,
                    ego_position=ego_pos,
                    velocity=vel_ego,
                    speed=speed,
                    distance=distance,
                    rel_view=rel_view,
                    speed_plan=speed_plan,
                    path_plan=path_plan,
                )
            )
        objects.sort(key=lambda o: o.id)
        return objects

    def _format_position(self, position: Sequence[float]) -> str:
        return self.geo_converter.format(position)

    @staticmethod
    def _object_label(obj: DynamicObject) -> str:
        for candidate in (obj.sub_type, obj.type):
            if not candidate:
                continue
            label = str(candidate).strip().lower()
            if label and label != "unknown":
                return label.replace("_", " ")
        return "unknown"

    @staticmethod
    def _object_speed_plan(speed: float) -> str:
        if speed < 0.5:
            return "STOP"
        if speed < 2.0:
            return "DECELERATE"
        if speed > 12.0:
            return "ACCELERATE"
        return "KEEP"

    @staticmethod
    def _object_path_plan(velocity: Tuple[float, float, float]) -> str:
        vx, vy, _ = velocity
        lateral_thresh = 1.0
        if abs(vy) <= lateral_thresh:
            return "STRAIGHT"
        if vy > lateral_thresh:
            return "LEFT_CHANGE"
        if vy < -lateral_thresh:
            return "RIGHT_CHANGE"
        return "STRAIGHT"

    def _navigation_command(self, sample_token: str, fallback_path: str) -> str:
        entry = self.navi_by_sample.get(sample_token)
        if entry and entry.get("command"):
            return entry["command"]
        return NAVIGATION_FROM_PATH.get(fallback_path, "go straight")

    def _build_frame_record(self, ego: EgoFrame) -> Dict:
        images = self._images_for_sample(ego.sample_token)
        dynamic_objects = self._collect_dynamic_objects(ego)
        vru_objects = [
            obj for obj in dynamic_objects
            if obj.distance <= self.vru_distance and obj.rel_view.startswith("front") and obj.type in {"pedestrian", "cyclist"}
        ]
        q2_objects = [
            obj for obj in dynamic_objects
            if obj.distance <= self.q2_distance and obj.rel_view in {"front", "front_left", "front_right"}
        ]

        nav_command = self._navigation_command(ego.sample_token, ego.path_plan)
        ego_status = {
            "position": self._format_position(ego.translation),
            "speed": _format_speed(ego.speed),
        }

        frame = {
            "token": ego.ego_pose_token,
            "sample_token": ego.sample_token,
            "timestamp": ego.timestamp,
            "ego_status": ego_status,
            "navi_command": nav_command,
            "qa_pairs": [],
        }

        frame["qa_pairs"].append(self._build_q1(images, vru_objects))
        frame["qa_pairs"].append(self._build_q2(images, q2_objects))
        frame["qa_pairs"].append(self._build_q3(images, ego))
        frame["qa_pairs"].append(self._build_q4(images))
        frame["qa_pairs"].append(self._build_q5(images))
        frame["qa_pairs"].append(self._build_q6(images, ego))
        return frame

    def _build_q1(self, images: Dict[str, str], vru_objects: List[DynamicObject]) -> Dict:
        qa_index = 1
        question = "{{images}} Do you see any vulnerable road users within 20 meters ahead of you, such as cyclists, motorcyclists, or pedestrians?"
        dynamic_objs = []
        descriptions = []
        for obj in vru_objects:
            label = self._object_label(obj)
            dynamic_objs.append({
                "id": obj.id,
                "type": label,
                "position": self._format_position(obj.world_position),
                "speed": _format_speed(obj.speed),
            })
            descriptions.append(
                f"Object {obj.id} ({label}) {int(round(obj.distance))} meters away "
                f"moving at {_format_speed(obj.speed)} m/s"
            )
        no_answer_text = "No, I don't see any vulnerable road users ahead of me, such as bicycles, motorcycles, or pedestrians."
        if dynamic_objs:
            obj_info = "; ".join(descriptions)
            answer = f"Yes, I see {obj_info}."
        else:
            answer = no_answer_text
        return {
            "qa_index": qa_index,
            "question": question,
            "images": self._select_images(images, ["FRONT VIEW", "FRONT LEFT VIEW", "FRONT RIGHT VIEW"]),
            "answer": answer,
            "dynamic_objects": dynamic_objs,
        }

    def _build_q2(self, images: Dict[str, str], objects: List[DynamicObject]) -> Dict:
        qa_index = 2
        question = (
            "{{images}} You are driving, I will now provide you with the location and velocity information of dynamic objects "
            "in the front view image. Please predict their future driving behaviors, which can be divided into SPEED decisions "
            "and PATH decisions. SPEED includes KEEP, ACCELERATE, DECELERATE, and STOP, while PATH includes STRAIGHT, RIGHT_CHANGE, "
            "LEFT_CHANGE, RIGHT_TURN, and LEFT_TURN. I will now provide you with the position and velocity information of the dynamic "
            "objects: {{obj_info}} Please predict the future driving behaviors of these objects based on the front view image. "
            "For example, a correct answer format is like '<DYNAMIC OBJECTS>Object 1: KEEP, STRAIGHT Object 2: STOP, STRAIGHT </DYNAMIC OBJECTS>'."
        )
        dynamic_objs = []
        obj_descriptions = []
        for idx, obj in enumerate(objects, start=1):
            distance_desc = _format_distance_description(obj.ego_position[0], obj.ego_position[1])
            label = self._object_label(obj)
            dynamic_objs.append({
                "id": obj.id,
                "type": label,
                "position": self._format_position(obj.world_position),
                "speed": _format_speed(obj.speed),
            })
            obj_descriptions.append(
                f"Object {idx}: {label}, {distance_desc}, speed of {_format_speed(obj.speed)} m/s."
            )
        obj_info_section = " ".join(obj_descriptions) if obj_descriptions else "No dynamic objects are detected."
        answer_entries = []
        for idx, obj in enumerate(objects, start=1):
            answer_entries.append(f"Object {idx}: {obj.speed_plan}, {obj.path_plan}")
        answer_body = " ".join(answer_entries) if answer_entries else "No dynamic objects are detected."
        answer = f"<DYNAMIC OBJECTS>{answer_body}</DYNAMIC OBJECTS>"
        return {
            "qa_index": qa_index,
            "question": question.replace("{{obj_info}}", obj_info_section),
            "images": self._select_images(images, ["FRONT VIEW"]),
            "answer": answer,
            "dynamic_objects": dynamic_objs,
        }

    def _build_q3(self, images: Dict[str, str], ego: EgoFrame) -> Dict:
        qa_index = 3
        question = (
            "{{images}} You are driving, your current speed is {speed} m/s, and the navigation command is '{navi_cmd}', "
            "your driving decision for the next three seconds is to {decision}. Based on the provided image of the driving environment, "
            "explain the most likely reason for this decision in one or two concise sentence."
        )
        decision = _driving_decision_text(ego.speed_plan, ego.path_plan)
        formatted_question = question.format(
            speed=_format_speed(ego.speed),
            navi_cmd=self._navigation_command(ego.sample_token, ego.path_plan),
            decision=decision,
        )
        formatted_question = formatted_question.replace("{images}", "{{images}}")
        return {
            "qa_index": qa_index,
            "question": formatted_question,
            "images": self._select_images(images, ["FRONT VIEW"]),
            "answer": "",
            "needs_inference": True,
        }

    def _build_q4(self, images: Dict[str, str]) -> Dict:
        qa_index = 4
        question = (
            "Given the provided forward-facing image {{images}} from a car's perspective, identify if there is a traffic light "
            "that affects the car's behavior. Respond with 'Red', 'Green', 'Yellow', or 'None'."
        )
        return {
            "qa_index": qa_index,
            "question": question,
            "images": self._select_images(images, ["FRONT VIEW"]),
            "answer": "",
            "needs_inference": True,
        }

    def _build_q5(self, images: Dict[str, str]) -> Dict:
        qa_index = 5
        question = (
            "{{images}} Suppose you are driving, and I'm providing you with the image captured by the car's front camera, "
            "generate a description of the driving scene which includes the key factors for driving planning, including the positions "
            "and movements of vehicles and pedestrians; prevailing weather conditions; time of day, distinguishing between daylight "
            "and nighttime; road conditions, indicating smooth surfaces or the presence of obstacles; and the status of traffic lights "
            "which influence your decision making, specifying whether they are red or green. The description should be concise, "
            "providing an accurate understanding of the driving environment to facilitate informed decision-making."
        )
        return {
            "qa_index": qa_index,
            "question": question,
            "images": self._select_images(images, ["FRONT VIEW"]),
            "answer": "",
            "needs_inference": True,
        }

    def _build_q6(self, images: Dict[str, str], ego: EgoFrame) -> Dict:
        qa_index = 6
        question = (
            "{{images}} Your current speed is {speed} m/s, the navigation command is '{navi_cmd}', based on the understanding of the driving scene "
            "and the navigation information, what is your plan for the next three seconds? Please answer your SPEED plan and your PATH plan. "
            "SPEED includes KEEP, ACCELERATE and DECELERATE, and STOP, PATH includes STRAIGHT, RIGHT_CHANGE, LEFT_CHANGE, RIGHT_TURN, LEFT_TURN. "
            "For example, a correct answer format is like '<SPEED PATH PLAN>KEEP, LEFT_CHANGE</SPEED PATH PLAN>'."
        )
        rendered_question = question.format(
            speed=_format_speed(ego.speed),
            navi_cmd=self._navigation_command(ego.sample_token, ego.path_plan),
        )
        rendered_question = rendered_question.replace("{images}", "{{images}}")
        answer = f"<SPEED PATH PLAN>{ego.speed_plan}, {ego.path_plan}</SPEED PATH PLAN>"
        return {
            "qa_index": qa_index,
            "question": rendered_question,
            "images": self._select_images(images, VIEW_ORDER),
            "answer": answer,
            "dynamic_objects": [],
        }

    @staticmethod
    def _select_images(images: Dict[str, str], preferred_views: Iterable[str]) -> Dict[str, str]:
        selected: Dict[str, str] = {}
        for view in preferred_views:
            key = f"<{view}>"
            if key in images:
                selected[key] = images[key]
        if selected:
            return selected
        # 如果上述视角都没有，就把现有图片全带上
        return images
