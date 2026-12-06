# EffortGraph

CS224W final project：使用配置图联合选择语言模型与 reasoning effort。

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yanzhen4/cs224w_effortgraph/blob/main/Colab/EffortGraph_Main_Table.ipynb)

## 从哪里开始

| 内容 | 位置 |
|---|---|
| EffortGraph 主模型 | [`models/effortgraph.py`](models/effortgraph.py) |
| 全部 baseline | [`baselines/`](baselines/README.md)：固定 LM、MLP Frozen、MLP Two-Stage、RouteLLM |
| 主表与实验运行入口 | [`main_experiments/`](main_experiments/README.md) |
| 结果表与分析 | [`Report/README.md`](Report/README.md) |
| 模型、数据与训练设置 | [`Report/METHOD.md`](Report/METHOD.md) |
| 数据读取、文本格式、训练工具 | `common/` |

模型使用冻结 Qwen3-Embedding-0.6B 表示，将三个模型的三个 effort 组成九个节点。同模型节点通过一层 PyG 均值消息传递交换信息，再由线性头预测质量与 log-cost。

报告展示当前固定的一次运行，使用 613 道训练题和 96 道测试题。精确初始化与训练配置保存在 [`main_experiments/config.json`](main_experiments/config.json)；数据划分与结果选择记录保存在 [`Report/reproducibility/run.json`](Report/reproducibility/run.json)。

## 一键复现主表

打开上方 Colab，选择 **Runtime → Run all**；或在本地运行：

```bash
git clone https://github.com/yanzhen4/cs224w_effortgraph.git
cd cs224w_effortgraph
git lfs install
git lfs pull
python -m pip install -r Colab/requirements.txt
python main_experiments/run_main_table.py --mode checkpoints
```

该命令下载已发布的 EffortGraph 和 MLP checkpoint，执行真实推理；RouteLLM 在 CPU 上从头训练。九个固定配置直接使用公开的逐题评分。最终重新计算全部 **13 个方法**的质量优先、均衡、省钱优先和综合 reward，并与报告核对。无需 API key 或付费模型调用。

输出位于 `runs/colab/main/`：`main_table.csv`、`main_table.md`、`results.json`。预期综合 reward：EffortGraph **28.2%**，RouteLLM **26.7%**。

## 从头训练

只训练 EffortGraph（CPU 即可）：

```bash
python main_experiments/train_effortgraph.py
```

从头训练主表的全部学习方法（MLP Two-Stage 建议 GPU）：

```bash
python main_experiments/run_main_table.py --mode train --device auto --output runs/colab/train
```

MLP Frozen 对每个目标训练 1000 轮，Two-Stage 分别微调 50 轮，完整训练比 checkpoint 模式耗时更长。精确 CPU 复现环境见 `requirements.txt`；Colab 使用 `Colab/requirements.txt`。不同硬件的重训结果可能略有差异。

## 其他实验

```bash
python main_experiments/run_analysis.py --experiment ablations
python main_experiments/run_analysis.py --experiment encoders
```

图消融和编码器比较均读取固定配置，每个设置运行一次。详见 [主实验说明](main_experiments/README.md)。

`data/` 保存公开题目和评分，`runs/` 保存已发布的实验记录与文本缓存。JSONL、Parquet 使用 Git LFS；模型权重从 [checkpoint release](https://github.com/yanzhen4/cs224w_effortgraph/releases/tag/effortgraph-checkpoints-v1) 下载。评分数据结构见 [数据说明](data/README_STRUCTURE.md)。
