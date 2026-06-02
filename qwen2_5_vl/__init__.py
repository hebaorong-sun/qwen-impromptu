from pathlib import Path as _Path

# 将下划线包名映射到实际目录 qwen2_5-vl，方便使用 python -m 调度。
__path__ = [str((_Path(__file__).resolve().parent.parent / "qwen2_5-vl").resolve())]
