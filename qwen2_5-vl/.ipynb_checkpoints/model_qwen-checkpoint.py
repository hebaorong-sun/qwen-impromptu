from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from tqdm import tqdm
from qwen_vl_utils import process_vision_info


@dataclass
class QwenRequest:
    """Container describing a single Qwen inference task."""

    sample_token: str
    qa_index: int
    question: str
    images: Mapping[str, str]


class QwenVLClient:
    """
    Wrapper around a Qwen2.5-VL backend with optional real inference.

    When `dry_run=True` the class returns empty answers but still keeps the
    interface intact for pipeline validation. If `dry_run=False`, the local
    Qwen model is loaded via `transformers` and used for decoding answers.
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
    ) -> None:
        self.model_name = model_name
        self.dry_run = dry_run
        self.image_root = Path(image_root) if image_root else Path(".")
        self.show_progress = show_progress
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty

        self._torch = None
        self._processor = None
        self._tokenizer = None
        self._model = None
        self._device = None

        if not dry_run:
            self._load_backend()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate(self, requests: Iterable[QwenRequest]) -> Dict[tuple, str]:
        """
        Run inference for each `QwenRequest` and return a mapping
        keyed by (sample_token, qa_index) to the generated answer.
        """
        outputs: Dict[tuple, str] = {}
        req_list: List[QwenRequest] = list(requests)
        iterator: Sequence[QwenRequest]
        if self.show_progress and not self.dry_run:
            iterator = tqdm(req_list, desc="Running Qwen", unit="qa")
        else:
            iterator = req_list

        for req in iterator:
            key = (req.sample_token, req.qa_index)
            if self.dry_run:
                outputs[key] = ""
            else:
                outputs[key] = self._infer_single(req)
        return outputs

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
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
                "transformers and torch are required for Qwen inference. "
                "Install them before running with --run-model."
            ) from exc

        model_path = self.model_name
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self._processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        try:
            self._tokenizer = self._processor.tokenizer
        except AttributeError:
            self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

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
            )
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                model_path,
                **model_kwargs,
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
            raise RuntimeError("QwenVLClient backend not initialised. Set dry_run=False during construction.")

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

        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "do_sample": self.temperature > 0.0,
            "repetition_penalty": self.repetition_penalty,
        }

        with self._torch.inference_mode():
            output_ids = self._model.generate(**inputs, **generation_kwargs)

        input_length = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[0, input_length:]
        answer = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        return answer.strip()


def load_image_bytes(root: Path, relative_path: str) -> bytes:
    """Helper to read image bytes when implementing a concrete backend."""
    with (root / relative_path).open("rb") as f:
        return f.read()
