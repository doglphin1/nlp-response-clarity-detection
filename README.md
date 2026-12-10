# 对话问答回避检测与跨场景迁移

源任务为 QEvasion 三分类，目标任务为 GLUE QNLI 二分类。项目比较多数类、TF-IDF 和冻结 MiniLM，并在固定 QNLI 评估集上比较不同标注比例。

## 环境与运行

用 Windows、Python 3.13 和 CPU 实测。建议在项目根目录创建虚拟环境后运行。首次下载包括约 90 MB 的 MiniLM ONNX 文件。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_inputs.py
```

`prepare_inputs.py` 会核对文件的 SHA-256。也可以从下方官方页面手动下载，按 `input_manifest.json` 的 `path` 放置后再运行校验。完整迁移会在 `work/transfer_cache/` 缓存约 350 MB 的向量。首次 MiniLM 编码在实测机器上约需 8 分钟。

按下面顺序运行。结果已预置在 `results/`，复跑会更新同名指标文件。

```powershell
.\.venv\Scripts\python.exe audit_qevasion.py --parquet-dir .
.\.venv\Scripts\python.exe audit_qnli.py
.\.venv\Scripts\python.exe run_baseline_a.py
.\.venv\Scripts\python.exe run_baseline_b.py --threads 4
.\.venv\Scripts\python.exe analyze_qevasion_errors.py
.\.venv\Scripts\python.exe run_qnli_transfer.py --threads 4
.\.venv\Scripts\python.exe run_qnli_data_efficiency.py
```

## 实验设置

- **QEvasion**：官方 train 3,448 条、test 308 条。A 将问题和回答拼接后用 TF-IDF 与逻辑回归，比较单词和单词＋相邻双词。B 用冻结 all-MiniLM-L6-v2 分别编码问答，各得到 384 维表示，拼接后用逻辑回归。B 的每段输入上限为 256 个词片。
- **QNLI**：用官方 train 104,743 条训练，用带公开标签的 validation 5,463 条固定评估。直接迁移把 Clear Reply 映射到 entailment，Ambivalent 和 Clear Non-Reply 合并映射为 not_entailment。这是操作性近似。目标域适配中，A 按 QNLI 重新拟合词表和分类器，B 保留编码器并拟合新分类头。
- **数据效率**：10% 和 30% 分别使用 10,475、31,423 条。随机种子为 42、43、44。每个种子按标签分层抽样，A/B 共用子集，10% 子集嵌套于对应的 30% 子集。100% 复用完整目标域适配结果。
- **评估限制**：QEvasion 的 train/test 有 39 个访谈网址重叠。错例分析含按访谈网址和长度分组的结果，网址是访谈来源的近似标识。QNLI 与 QEvasion 标签定义不同，直接迁移无法单独区分场景差异和标签映射的影响。

## 主要结果

下表均为 Macro-F1（%）。

| 设置 | A：TF-IDF | B：MiniLM |
| --- | ---: | ---: |
| QEvasion 主实验 | 36.14 | 41.82 |
| QNLI 直接迁移 | 33.61 | 41.63 |
| QNLI 适配，10% 标注 | 57.34 ± 0.35 | 58.00 ± 0.66 |
| QNLI 适配，30% 标注 | 58.17 ± 0.51 | 58.99 ± 0.25 |
| QNLI 适配，100% 标注 | 58.78 | 59.33 |

QEvasion 的 A 主配置用单词＋相邻双词，仅单词对照为 38.93%。10% 和 30% 报告三个抽样种子的均值±样本标准差，100% 为一次完整训练。多数类基线、Accuracy、类别级指标、混淆矩阵、逐条预测和实际运行图片均见 `results/`。逐条预测以数据行号或样本 ID 对应原数据。

## 数据与参考

- [QEvasion 数据与说明](https://huggingface.co/datasets/ailsntua/QEvasion)
- [GLUE QNLI 文件](https://huggingface.co/datasets/nyu-mll/glue/tree/main/qnli)
- [all-MiniLM-L6-v2 模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [AncSetFit，EMNLP 2023](https://aclanthology.org/2023.emnlp-main.692/)。本项目的 B 借鉴句向量与轻量分类头的两阶段思路，编码器保持冻结。

