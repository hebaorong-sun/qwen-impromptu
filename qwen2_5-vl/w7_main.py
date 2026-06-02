from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

from .model_qwen import QwenRequest, QwenVLClient
from .utils import normalize_traffic_light_answer
from .w7_json import write_aggregate, write_frames
from .w7_qa import W7PromptGenerator


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="针对 W7 裁剪数据集生成问答，并可选接入 Qwen2.5-VL 推理。")
    parser.add_argument("clip_root", type=Path, help="clip 根目录，里面要有 meta/、samples/ 等子目录。")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Root directory for generated JSON files (defaults to ./outputs).",
    )
    parser.add_argument(
        "--aggregate-file",
        type=Path,
        default=None,
        help="汇总 JSON 的输出路径，默认写到 <output-dir>/all_frames.json。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅生成 prompt，跳过模型推理（默认会自动加载模型并推理）。",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen2.5-VL-7B-Instruct",
        help="本地模型目录或 HuggingFace 模型名，默认使用仓库中的 Qwen2.5-VL-7B-Instruct。",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="推理阶段生成的最大 token 数。",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="采样温度（0 表示贪心解码）。",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p（核采样）阈值，仅在温度 > 0 时生效。",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="重复惩罚系数。",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="关闭所有进度条显示。",
    )
    return parser.parse_args()


def _run_inference_if_needed(
    run_model: bool,
    model_name: str,
    requests,
    clip_root: Path,
    *,
    show_progress: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
):
    if not run_model or not requests:
        return {}
    client = QwenVLClient(
        model_name=str(model_name),
        dry_run=not run_model,
        image_root=clip_root,
        show_progress=show_progress,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    return client.generate(requests)


def _normalize_answer(qa_index: int, text: str) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = text.strip()
    if qa_index == 4:
        return normalize_traffic_light_answer(cleaned)
    return cleaned


def main():
    args = _parse_args()
    clip_root: Path = args.clip_root
    output_dir: Path = args.output_dir
    per_frame_dir = output_dir / "frames"
    aggregate_path = args.aggregate_file or (output_dir / "all_frames.json")

    show_progress = not args.no_progress
    run_model = not args.dry_run

    generator = W7PromptGenerator(clip_root, show_progress=show_progress)
    frames, model_requests = generator.generate()

    predictions: Dict[Tuple[str, int], str] = _run_inference_if_needed(
        run_model,
        args.model_name,
        model_requests,
        clip_root,
        show_progress=show_progress,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )

    for frame in frames:
        for qa in frame.get("qa_pairs", []):
            key = (frame["sample_token"], qa["qa_index"])
            if key in predictions:
                qa["answer"] = _normalize_answer(qa["qa_index"], predictions[key])
            else:
                qa["answer"] = _normalize_answer(qa["qa_index"], qa.get("answer", ""))

    per_frame_paths = write_frames(frames, per_frame_dir)
    write_aggregate(frames, aggregate_path)

    print(f"Generated {len(frames)} frame-level QA files → {per_frame_dir}")
    print(f"Aggregate JSON written to {aggregate_path}")
    if model_requests and not run_model:
        print("提示：当前为 dry-run 模式，Q3-Q5 的答案仍为空白。使用默认设置或移除 --dry-run 开关即可自动推理。")


if __name__ == "__main__":
    main()
