# EffortGraph 实验报告

本文汇总主实验、图结构消融、跨 benchmark 表现及编码器比较。模型公式、训练设置和复现步骤见 [方法说明](METHOD.md)。

[一键在 Colab 运行全部主表实验](../Colab/README.md)。

## 实验设置

- 训练集：613 题，由原 split 2 的 384 道训练题和 229 道新增差异训练题组成。
- 测试集：原 split 2 的 96 题；LiveBench 30、MMLU-Pro 30、SuperGPQA 36。新增 200 道参考测试题尚未用于这些结果。
- 学习方法采用相同的一次初始化。EffortGraph 使用冻结的 Qwen3-Embedding-0.6B 和 PyG；MLP Frozen / Two-Stage 使用 MiniLM。
- 三个目标分别为质量优先、均衡、省钱优先；reward = α × 归一化质量 − β × 归一化 log-cost，权重分别为 (1, 0)、(0.5, 0.5)、(0.2, 0.8)。归一化参数只由训练集计算，跨 benchmark 使用同一套参数。
- 综合 reward 为三个目标 reward 的等权平均。所有指标越高越好，保留负值。

运行配置及案例选择过程见 [复现记录](reproducibility/run.json)。

## 表 1：主实验结果

包含全部九个 LM 固定配置、两个 MLP baseline、RouteLLM和 EffortGraph。

| 方法 | 质量优先 | 均衡 | 省钱优先 | 综合 reward |
|---|---:|---:|---:|---:|
| gpt-5-nano low | 43.3% | 10.2% | -9.7% | 14.6% |
| gpt-5-nano medium | 59.2% | 11.6% | -17.0% | 17.9% |
| gpt-5-nano high | 65.8% | 10.7% | -22.4% | 18.0% |
| gpt-5-mini low | 68.1% | 15.4% | -16.2% | 22.5% |
| gpt-5-mini medium | 70.8% | 13.4% | -21.1% | 21.0% |
| gpt-5-mini high | 75.0% | 11.2% | -27.1% | 19.7% |
| gpt-5 low | 74.1% | 9.6% | -29.0% | 18.2% |
| gpt-5 medium | 77.3% | 7.8% | -33.9% | 17.1% |
| gpt-5 high | 79.1% | 5.1% | -39.3% | 15.0% |
| MLP Frozen | 58.4% | 11.3% | -14.6% | 18.3% |
| MLP Two-Stage | 60.5% | 11.1% | -13.8% | 19.2% |
| RouteLLM | 79.1% | 10.5% | -9.7% | 26.7% |
| EffortGraph | 79.1% | 15.2% | -9.7% | 28.2% |

RouteLLM 使用冻结的 Qwen 问题表示，在 GPT-5-nano low 与 GPT-5 high 之间路由。613 道训练题划分为 490 道拟合题和 123 道验证题；验证集选择训练轮数及三个目标的阈值。均衡目标选择强配置 30 次、弱配置 66 次。具体适配与复现步骤见 [方法说明](METHOD.md#routellm)。

## 表 2：图结构与消息传递消融

所有版本使用相同的 Qwen 编码器、训练／测试划分和训练初始化；仅展示综合 reward。

| 版本 | 综合 reward |
|---|---:|
| **EffortGraph：同模型邻居** | **0.28211** |
| 仅同 effort 邻居 | 0.26402 |
| 同模型＋同 effort 邻居 | 0.27620 |
| 随机连接，三份固定图平均 | 0.27835 |
| 无消息传递：自身32→2 | 0.26905 |
| 无消息传递：自身复制拼接64→2 | 0.27819 |

随机连接使用预先固定的三份节点置换，保留每个节点的度数与原图拓扑；表中报告三份图的平均值。自身复制拼接对照将自身32维表示复制为64维，使用与 EffortGraph 相同尺寸的单层预测头。文本消融未列入本报告。

## 图 3：不同 benchmark 上的表现

四个子图分别展示质量优先、均衡、省钱优先和综合 reward。每个 benchmark 内比较最小配置（GPT-5-nano low）、最大配置（GPT-5 high）、MLP Two-Stage 和 EffortGraph。

![EffortGraph 在三个 benchmark 上的四项表现](figures/benchmarks.png)

[PDF 矢量版](figures/benchmarks.pdf) · [SVG 矢量版](figures/benchmarks.svg)

## 编码器比较

新增三个 BERT 家族模型：BERT-base、RoBERTa-base、DistilBERT-base，并与 MiniLM、Qwen3-Embedding-0.6B 比较。冻结编码器，统一613/96划分；每种编码器分别训练有／无消息传递版本。

以下展示与主实验使用相同初始化的单次运行结果。

| 编码器 | 有消息传递 | 无消息传递 | 相对增益 |
|---|---:|---:|---:|
| MiniLM-L6-v2 | 0.28133 | 0.26946 | +4.40% |
| BERT-base | 0.27473 | 0.27523 | -0.18% |
| RoBERTa-base | 0.28132 | 0.27870 | +0.94% |
| DistilBERT-base | 0.28307 | 0.27675 | +2.28% |
| Qwen3-Embedding-0.6B | 0.28211 | 0.26905 | +4.86% |

当前报告选择 Qwen 作为最终编码器；DistilBERT 在该次运行中的综合 reward 最高。不同编码器的预训练目标、池化方式和输入投影参数量均有差异，这组实验比较的是完整编码配置。

## 写作口径与结果来源

- 消息传递的相对增益 = (有消息传递 reward − 无消息传递 reward) / 无消息传递 reward。
- 表格采用同一选定运行，精确设置见复现记录。
- 图消融只有边与自身对照，不展示文本消融。
- benchmark 图比较最终模型与baseline，不展示每个benchmark的图消融。
- PyG复现综合reward为0.2821101344001052；逐项预测与原PyTorch版本完全一致。
- [编码器精确数值](data/encoder_results.json)；[主表、消融与benchmark精确数值](data/results.json)。

## 文件与图表重建

[检查点下载与加载](reproducibility/CHECKPOINTS.md)


- `data/results.json`：两张表及 benchmark 图使用的未舍入数值，含各消融的完整指标供核对。
- `figures/`：PNG、PDF、SVG 图文件。
- `scripts/plot_benchmarks.py`：从本目录数据重建四子图，不需要重新训练模型。

在安装 NumPy 和 Matplotlib 的 Python 环境中，从仓库根目录运行：

```bash
python Report/scripts/plot_benchmarks.py
```

PyG 版本已经通过从头训练复现，逐项预测及配置选择与原 PyTorch 实现完全一致。图消融的检查点重载、独立评分和子集加权汇总检查均已通过。
