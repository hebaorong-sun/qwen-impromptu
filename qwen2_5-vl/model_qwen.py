from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from tqdm import tqdm
from qwen_vl_utils import process_vision_info


@dataclass
class QwenRequest:
    """描述一次 Qwen 推理任务需要的最小信息。"""

    sample_token: str
    qa_index: int
    question: str
    images: Mapping[str, str]


class QwenVLClient:
    """
    简单包装了一层 Qwen2.5-VL 推理接口。

    如果 dry_run=True，就只走流程不真正推理，用来验证数据链路；
    dry_run=False 时会真的加载本地模型，通过 transformers 生成回答。
    """

    def __init__(
        self,
        *,
        model_name: str = "qwen2.5-vl-7b",
        dry_run: bool = True,
        image_root: Optional[Path] = None,
        show_progress: bool = False,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        batch_size: int = 1,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        attn_implementation: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.dry_run = dry_run
        self.image_root = Path(image_root) if image_root else Path(".")
        self.show_progress = show_progress
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.batch_size = max(1, int(batch_size))
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.attn_implementation = attn_implementation

        self._torch = None
        self._processor = None
        self._tokenizer = None
        self._model = None
        self._device = None

        if not dry_run:
            self._load_backend()

    def generate(self, requests: Iterable[QwenRequest]) -> Dict[tuple, str]:
        outputs: Dict[tuple, str] = {}
        req_list: List[QwenRequest] = list(requests)

        # dry-run：只走流程，不真正推理
        if self.dry_run:
            for req in req_list:
                key = (req.sample_token, req.qa_index)
                outputs[key] = ""
            return outputs

        progress = None
        if self.show_progress:
            progress = tqdm(total=len(req_list), desc="执行 Qwen 推理", unit="qa")
        try:
            for i in range(0, len(req_list), self.batch_size):
                batch = req_list[i : i + self.batch_size]
                answers = self._infer_batch(batch)
                for req, ans in zip(batch, answers):
                    key = (req.sample_token, req.qa_index)
                    outputs[key] = ans
                if progress is not None:
                    progress.update(len(batch))
        finally:
            if progress is not None:
                progress.close()

        return outputs

    def _load_backend(self) -> None:
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoProcessor,
                AutoTokenizer,
            )
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration
            except ImportError:
                Qwen2_5_VLForConditionalGeneration = None
        except ImportError as exc:
            raise RuntimeError(
                "运行推理前请确认已经安装 transformers 和 torch。"
            ) from exc

        model_path = self.model_name
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        processor_kwargs = {"trust_remote_code": True}
        if self.min_pixels is not None:
            processor_kwargs["min_pixels"] = self.min_pixels
        if self.max_pixels is not None:
            processor_kwargs["max_pixels"] = self.max_pixels
        self._processor = AutoProcessor.from_pretrained(model_path, **processor_kwargs)
        try:
            self._tokenizer = self._processor.tokenizer
        except AttributeError:
            self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        # Decoder-only 建议左侧 padding；若无 pad_token 则回退到 eos
        try:
            self._tokenizer.padding_side = "left"
            if getattr(self._tokenizer, "pad_token_id", None) is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
            # 同步到 processor 内部的 tokenizer（若存在）
            if hasattr(self._processor, "tokenizer") and self._processor.tokenizer is not None:
                self._processor.tokenizer.padding_side = "left"
                if getattr(self._processor.tokenizer, "pad_token_id", None) is None:
                    self._processor.tokenizer.pad_token = self._processor.tokenizer.eos_token
        except Exception:
            pass

        device_map = None
        if torch.cuda.is_available():
            try:
                import accelerate  # noqa: F401

                device_map = "auto"
            except ImportError:
                device_map = None

        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch_dtype,
            "device_map": device_map,
        }
        if Qwen2_5_VLForConditionalGeneration is not None:
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_path,
                **model_kwargs,
                attn_implementation=self.attn_implementation if self.attn_implementation else None,
            )
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                model_path,
                **model_kwargs,
                attn_implementation=self.attn_implementation if self.attn_implementation else None,
            )
        if not torch.cuda.is_available():
            self._model.to(torch.device("cpu"))
        self._model.eval()

        self._torch = torch
        self._device = next(self._model.parameters()).device

    def _move_to_device(self, inputs: Dict[str, object]) -> Dict[str, object]:
        result: Dict[str, object] = {}
        for key, value in inputs.items():
            if hasattr(value, "to"):
                result[key] = value.to(self._device)
            else:
                result[key] = value
        return result

    def _infer_single(self, req: QwenRequest) -> str:
        if self._model is None or self._processor is None or self._tokenizer is None or self._torch is None:
            raise RuntimeError("QwenVLClient 尚未完成初始化，请在构造时关闭 dry_run。")

        content_blocks: List[Dict[str, str]] = []
        for rel_path in req.images.values():
            img_path = (self.image_root / rel_path).resolve()
            content_blocks.append({"type": "image", "image": f"file://{img_path}"})

        question_lines = []
        for line in req.question.splitlines():
            stripped = line.strip()
            if "<image>" in stripped:
                continue
            if stripped.startswith("<") and stripped.endswith(">:"):
                continue
            question_lines.append(line)
        question_text = "\n".join(question_lines).strip()
        if question_text:
            content_blocks.append({"type": "text", "text": question_text})

        messages = [{"role": "user", "content": content_blocks}]
        chat_text = self._processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self._processor(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = self._move_to_device(inputs)

        do_sample = self.temperature > 0.0
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": self.repetition_penalty,
            "pad_token_id": (self._tokenizer.pad_token_id if getattr(self._tokenizer, "pad_token_id", None) is not None else self._tokenizer.eos_token_id),
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = self.temperature
            generation_kwargs["top_p"] = self.top_p

        with self._torch.inference_mode():
            output_ids = self._model.generate(**inputs, **generation_kwargs)

        input_length = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[0, input_length:]
        answer = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        return answer.strip()

    def _infer_batch(self, reqs: Sequence[QwenRequest]) -> List[str]:
        if self._model is None or self._processor is None or self._tokenizer is None or self._torch is None:
            raise RuntimeError("QwenVLClient 尚未完成初始化，请在构造时关闭 dry_run。")

        # 组装每条样本的多模态输入
        messages_list: List[List[Dict[str, str]]] = []
        for req in reqs:
            content_blocks: List[Dict[str, str]] = []
            for rel_path in req.images.values():
                img_path = (self.image_root / rel_path).resolve()
                content_blocks.append({"type": "image", "image": f"file://{img_path}"})

            question_lines = []
            for line in req.question.splitlines():
                stripped = line.strip()
                if "<image>" in stripped:
                    continue
                if stripped.startswith("<") and stripped.endswith(">:"):
                    continue
                question_lines.append(line)
            question_text = "\n".join(question_lines).strip()
            if question_text:
                content_blocks.append({"type": "text", "text": question_text})

            messages_list.append([{"role": "user", "content": content_blocks}])

        # 文本模板与视觉张量批处理
        texts: List[str] = [
            self._processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages_list
        ]
        image_inputs, video_inputs = process_vision_info(messages_list)
        inputs = self._processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = self._move_to_device(inputs)

        do_sample = self.temperature > 0.0
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": self.repetition_penalty,
            "pad_token_id": (self._tokenizer.pad_token_id if getattr(self._tokenizer, "pad_token_id", None) is not None else self._tokenizer.eos_token_id),
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = self.temperature
            generation_kwargs["top_p"] = self.top_p

        with self._torch.inference_mode():
            generated_ids = self._model.generate(**inputs, **generation_kwargs)

        # 按样本长度截去提示部分，仅保留生成内容
        input_ids_per_sample = inputs["input_ids"]
        trimmed_tensors = [
            out_ids[in_ids.shape[-1] : ] for in_ids, out_ids in zip(input_ids_per_sample, generated_ids)
        ]
        trimmed: List[List[int]] = [t.tolist() for t in trimmed_tensors]

        answers: List[str] = self._tokenizer.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return [ans.strip() for ans in answers]


def load_image_bytes(root: Path, relative_path: str) -> bytes:
    """辅助函数：按相对路径读取图片二进制内容。"""
    with (root / relative_path).open("rb") as f:
        return f.read()
