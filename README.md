# 项目使用说明

本工具链主要完成两件事：先根据自采的 W7 裁剪数据集生成六条问答提示词，再把需要模型补齐的问答交给本地 Qwen2.5-VL-7B-Instruct 推理，最后产出逐帧和汇总的高层语义标注。

## 数据准备

请保证输入目录满足下述结构：

```
w7-0001-clip-2025-06-17-04
├── annotations/                 # 新版数据的逐帧感知标注，可选
├── meta/
│   ├── sample.json              # 关键帧列表
│   ├── sample_data.json         # 传感器文件索引
│   ├── ego_pose.json            # 自车位姿
│   ├── calibrated_sensor.json   # 传感器外参
│   ├── sensor.json              # 传感器类型
│   ├── can_bus.json             # 车身信号，可选
│   └── navi.json                # 导航指令，可选
├── samples/                     # 关键帧图片 / 点云
└── sweeps/                      # 非关键帧补帧（可留空）
```



## 快速上手

1. 将模型权重放在项目根目录下的 `Qwen2.5-VL-7B-Instruct/`，该目录需要包含 `model-0000*.safetensors`、`config.json`、`preprocessor_config.json`、`tokenizer.json` 等文件。
2. 安装依赖（如未安装）：

   ```bash
   pip install torch transformers qwen-vl-utils tqdm pillow accelerate
   ```

3. 运行主流程，`<clip_root>` 请替换成实际的数据目录：

   ```bash
   python -m qwen2_5-vl.w7_main <clip_root> --output-dir outputs
   ```

   程序会显示两段进度条：第一段生成提示词，第二段逐条执行模型推理。

## 输出结果

运行结束后，`--output-dir`（默认 `outputs/`）下会出现：

- `frames/`：每个关键帧一个 JSON，命名为 `<sample_token>.json`，结构与需求文档一致；
- `all_frames.json`：将所有帧汇总成列表，便于后续统一处理；
- 控制台会打印生成帧数以及汇总文件路径，确认全部完成即可。

每条问答包含以下要点：

- Q1/Q2/Q6 由规则自动给答案，`dynamic_objects` 字段记录筛选后的目标；
- Q3/Q4/Q5 的 `answer` 字段由模型推理填充，可直接用于标注；
- `prompt` 和 `needs_inference` 仅在中间流程使用，最终写盘前会被清理。

## 常用参数

- `--dry-run`：只生成提示词，不跑模型；用于快速检查数据准备是否正确。
- `--model-name`：指定模型目录或 Hugging Face 名称，默认使用 `Qwen2.5-VL-7B-Instruct`。
- `--max-new-tokens`、`--temperature`、`--top-p`、`--repetition-penalty`：常规解码参数，如需更自由的回答可自行调整。
- `--no-progress`：关闭进度条输出，方便日志采集。

## 注意事项

- 目前只支持本地推理，确保显卡显存充足；若无 GPU，会自动落到 CPU，速度较慢。
- 数据中若缺失 `annotations/`，请提供 `anno_perc_obstacles_3d.json`；两者都缺少时，动态目标相关问答会返回“无检测目标”。
- 如果只想生成提示词再另行调用其它服务，可在 dry-run 模式下读取 `frames/*.json` 中的 `prompt` 字段。

按照以上步骤即可得到完整的高层语义标注结果。若有新的数据或模型，替换目录后重复上述命令即可。祝使用顺利。***

python -m qwen2_5-vl.w7_main W7_SUTY00002_clip_20250909_1 --output-dir outputs
