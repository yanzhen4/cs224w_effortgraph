# 主实验与复现入口

所有命令均从仓库根目录执行。配置固定在 `config.json`，每个模型设置训练一次；复现不重新选择配置。

| 文件 | 用途 | 输出 |
|---|---|---|
| `run_main_table.py` | 全部 13 个主表方法的推理、评价或重训 | CSV、Markdown、逐题动作、与报告的差值 |
| `train_effortgraph.py` | 从头训练报告中的 EffortGraph | checkpoint、预测、四项 reward |
| `run_analysis.py` | 图结构消融与五种冻结编码器比较 | 每个设置的 checkpoint、动作和指标 |
| `build_tables.py` | 用保存的逐题结果重建报告数据 | `Report/data/results.json` |
| `config.json` | 当前一次运行的初始化和各实验训练轮数 | 复现配置 |

## 主表

```bash
python main_experiments/run_main_table.py --mode checkpoints
python main_experiments/run_main_table.py --mode train --device auto --output runs/colab/train
```

Checkpoint 模式自动下载 EffortGraph 和 MLP 权重；RouteLLM 是小型 CPU 模型，会现场训练。两种模式都实际执行模型并根据同一份逐题质量/成本记录计分。checkpoint 模式核对报告数值，不匹配时保留输出并报错。

```bash
python main_experiments/train_effortgraph.py --output runs/reproduction/effortgraph
```

单模型入口使用冻结 Qwen 缓存训练 12 轮。已有结果目录不会被覆盖，可用 `--output` 指定新目录。

## 图消融

```bash
python main_experiments/run_analysis.py --experiment ablations
```

运行同模型图、同 effort 图、两种关系、随机图、Direct-Self 和 Duplicate-Self。随机图采用三份固定连接并取平均；它比较不同图连接，训练初始化固定。输出位于 `runs/reproduction/analysis/ablations/`。

## 编码器比较

```bash
python main_experiments/run_analysis.py --experiment encoders
```

使用公开的 MiniLM、Qwen、BERT、RoBERTa、DistilBERT embedding 缓存，分别运行图模型与 Direct-Self。缓存中的题目 ID 必须与统一划分完全一致。输出位于 `runs/reproduction/analysis/encoders/`。

## 评价协议

训练池 613 题、测试集 96 题；所有配置评分按题目共享划分。质量优先、均衡、省钱优先的权重分别为 `(1,0)`、`(0.5,0.5)`、`(0.2,0.8)`。质量与 log-cost 的归一化范围仅由训练数据计算；综合 reward 为三者平均。百分比显示为 reward × 100。

数据加载与归一化在 `common/dataset.py` 和 `common/data.py`，图模型训练与动作选择在 `common/training.py`。实际模型与 baseline 分别位于 `models/` 和 `baselines/`。
