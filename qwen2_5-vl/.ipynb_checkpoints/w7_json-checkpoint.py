from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List

from . import utils


TRANSIENT_QA_KEYS = {"prompt", "needs_inference"}


def _strip_transient_fields(frame: Dict) -> Dict:
    clean = deepcopy(frame)
    for qa in clean.get("qa_pairs", []):
        for key in list(qa.keys()):
            if key in TRANSIENT_QA_KEYS:
                qa.pop(key, None)
    return clean


def write_frame_json(frame: Dict, output_dir: Path) -> Path:
    """Write a single frame QA JSON and return the path."""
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
