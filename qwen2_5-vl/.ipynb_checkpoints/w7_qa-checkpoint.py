from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from tqdm import tqdm

from . import utils
from .model_qwen import QwenRequest


# -----------------------------------------------------------------------------
# Constants & lookups
# -----------------------------------------------------------------------------
VIEW_ORDER = [
    "FRONT VIEW",
    "FRONT LEFT VIEW",
    "FRONT RIGHT VIEW",
    "BACK LEFT VIEW",
    "BACK RIGHT VIEW",
    "BACK VIEW",
]

# Channel name (case-insensitive) to logical surround-view label.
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

VRU_TYPES = {3, 4}  # pedestrian, bicycle/motorcycle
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


def _normalize_channel(channel: str) -> str:
    return channel.upper()


def _to_view_label(channel: str) -> Optional[str]:
    norm = _normalize_channel(channel)
    return CHANNEL_TO_VIEW.get(norm)


def _format_position_str(position: Sequence[float]) -> str:
    """Format world position (x, y) into the required 'lon,lat' style string."""
    if len(position) < 2:
        return "0.0,0.0"
    return f"{position[0]:.6f},{position[1]:.6f}"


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
        # lateral distance from line through first segment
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
    Generate six QA pairs per key frame for a nuScenes-like custom dataset.
    Rule-based answers are produced for Q1, Q2, and Q6. Q3-Q5 contain empty
    answers that should be filled by a vision-language model.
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

        # Meta files
        self.samples = utils.load_json(self.meta_dir / "sample.json")
        self.sample_data = utils.load_json(self.meta_dir / "sample_data.json")
        self.sensor = utils.load_json(self.meta_dir / "sensor.json")
        self.calibrated_sensor = utils.load_json(self.meta_dir / "calibrated_sensor.json")
        self.ego_pose = utils.load_json(self.meta_dir / "ego_pose.json")
        self.can_bus = self._load_optional("can_bus.json", default=[])
        self.navi = self._load_optional("navi.json", default=[])
        self.annotations = self._load_annotation()

        # Index helpers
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
    # Public API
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
    # Internal helpers
    # ------------------------------------------------------------------
    def _load_optional(self, filename: str, default):
        path = self.meta_dir / filename
        if path.exists():
            return utils.load_json(path)
        return default

    def _load_annotation(self) -> Dict[str, dict]:
        """
        Load perception annotations.

        Priority:
            1. meta/anno_perc_obstacles_3d.json (legacy aggregated format)
            2. annotations/*.json (one file per key frame in the new dataset)
        The returned dict is always keyed by sample_token for fast lookup.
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

    def _index_can_bus(self) -> Dict[str, dict]:
        index: Dict[str, dict] = {}
        for item in self.can_bus:
            sample_token = item.get("sample_token")
            if not sample_token:
                continue
            if item.get("is_key_frame"):
                # prefer key-frame specific entries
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

        # Fill missing speeds using position deltas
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
        # prefer front camera key-frame
        for entry in entries:
            if entry.get("is_key_frame") and entry.get("fileformat") == "jpg":
                channel = self._channel_for_sample_data(entry)
                if channel and "FRONT" in channel.upper():
                    return entry
        # fallback: first key-frame entry
        for entry in entries:
            if entry.get("is_key_frame"):
                return entry
        # fallback: first available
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
            "position": _format_position_str(ego.translation),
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
            dynamic_objs.append({
                "id": obj.id,
                "type": obj.type,
                "position": _format_position_str(obj.world_position),
                "speed": _format_speed(obj.speed),
            })
            descriptions.append(f"Object {obj.id} ({obj.type}) {int(round(obj.distance))} meters away "
                                f"moving at {obj.speed:.1f} m/s")
        if dynamic_objs:
            obj_info = "; ".join(descriptions)
            answer = f"Yes, I see {obj_info}."
        else:
            answer = "No, I don't see any vulnerable road users ahead of me, such as bicycles, motorcycles, or pedestrians."
        return {
            "qa_index": qa_index,
            "question": question,
            "images": self._select_images(images, ["FRONT VIEW", "FRONT LEFT VIEW", "FRONT RIGHT VIEW"]),
            "answer": answer,
            "answer_no": "No, I don't see any vulnerable road users ahead of me, such as bicycles, motorcycles, or pedestrians.",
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
            dynamic_objs.append({
                "id": obj.id,
                "type": obj.type,
                "position": _format_position_str(obj.world_position),
                "speed": _format_speed(obj.speed),
            })
            obj_descriptions.append(
                f"Object {idx}: {obj.type}, {distance_desc}, speed of {int(round(obj.speed))} m/s."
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
        # fallback to whatever images exist
        return images
