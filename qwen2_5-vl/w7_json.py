from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List

from . import utils


TRANSIENT_QA_KEYS = {"prompt", "needs_inference"}
DEFAULT_VIEW_SEQUENCE = [
    "FRONT VIEW",
    "FRONT LEFT VIEW",
    "FRONT RIGHT VIEW",
    "BACK LEFT VIEW",
    "BACK RIGHT VIEW",
    "BACK VIEW",
]


def _inject_image_prompt(question: str, images: Dict[str, str]) -> str:
    if not isinstance(question, str):
        return question
    if "{{images}}" not in question and "{images}" not in question:
        return question
    prompt = utils.render_image_prompt(images, DEFAULT_VIEW_SEQUENCE)
    if "{{images}}" in question:
        question = question.replace("{{images}}", prompt)
    elif "{images}" in question:
        question = question.replace("{images}", prompt)
    return question


def _strip_transient_fields(frame: Dict) -> Dict:
    clean = deepcopy(frame)
    for qa in clean.get("qa_pairs", []):
        images = qa.get("images", {})
        qa["question"] = _inject_image_prompt(qa.get("question"), images)
        if qa.get("qa_index") == 4:
            qa["answer"] = utils.normalize_traffic_light_answer(qa.get("answer", ""))
        for key in list(qa.keys()):
            if key in TRANSIENT_QA_KEYS:
                qa.pop(key, None)
    return clean


def write_frame_json(frame: Dict, output_dir: Path) -> Path:
    """写单帧问答结果，返回落地后的文件路径。"""
    target = output_dir / f"{frame['sample_token']}.json"
    utils.save_json(_strip_transient_fields(frame), target)
    return target


def write_frames(frames: Iterable[Dict], output_dir: Path) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for frame in frames:
        written.append(write_frame_json(frame, output_dir))
    return written


def write_aggregate(frames: Iterable[Dict], output_path: Path) -> Path:
    utils.save_json([_strip_transient_fields(f) for f in frames], output_path)
    return output_path
