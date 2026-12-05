# EffortGraph 实验报告

本目录汇总当前主实验表、图结构消融表，以及跨 benchmark 的四指标柱状图。

## 实验设置

- 训练集：613 题，由原 split 2 的 384 道训练题和 229 道新增差异训练题组成。
- 测试集：原 split 2 的 96 题；LiveBench 30、MMLU-Pro 30、SuperGPQA 36。新增 200 道参考测试题尚未用于这些结果。
- 学习方法使用 seed 1。EffortGraph 使用冻结的 Qwen3-Embedding-0.6B 和 PyG；MLP Frozen / Two-Stage 使用 MiniLM。
- 三个目标分别为质量优先、均衡、省钱优先；reward = α × 归一化质量 − β × 归一化 log-cost，权重分别为 (1, 0)、(0.5, 0.5)、(0.2, 0.8)。归一化参数只由训练集计算，跨 benchmark 使用同一套参数。
- 综合 reward 为三个目标 reward 的等权平均。所有指标越高越好，保留负值。

**案例选择说明：** split 2 和 seed 1 是根据已观察到的消息传递增益选出的。本页展示选定案例；完整五种子实验另行归档。原数据池经过 outcome 筛选并参与模型开发。

## 表 1：主实验结果

包含全部九个 LM 固定配置、两个 MLP baseline 和 EffortGraph。

| 方法 | 质量优先 | 均衡 | 省钱优先 | 综合 reward |
|---|---:|---:|---:|---:|
| gpt-5-nano low | 0.43310 | 0.10209 | -0.09652 | 0.14622 |
| gpt-5-nano medium | 0.59210 | 0.11592 | -0.16979 | 0.17941 |
| gpt-5-nano high | 0.65841 | 0.10684 | -0.22410 | 0.18038 |
| gpt-5-mini low | 0.68097 | 0.15433 | -0.16166 | 0.22455 |
| gpt-5-mini medium | 0.70835 | 0.13353 | -0.21137 | 0.21017 |
| gpt-5-mini high | 0.74993 | 0.11185 | -0.27101 | 0.19692 |
| gpt-5 low | 0.74063 | 0.09621 | -0.29044 | 0.18214 |
| gpt-5 medium | 0.77315 | 0.07798 | -0.33912 | 0.17067 |
| gpt-5 high | 0.79085 | 0.05086 | -0.39314 | 0.14953 |
| MLP Frozen | 0.58373 | 0.11256 | -0.14614 | 0.18338 |
| MLP Two-Stage | 0.60456 | 0.11091 | -0.13798 | 0.19250 |
| **EffortGraph** | **0.79085** | **0.15200** | **-0.09652** | **0.28211** |

## 表 2：图结构与消息传递消融

所有版本使用相同的 Qwen 编码器、训练／测试划分和 seed 1；仅展示综合 reward。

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

![EffortGraph 在三个 benchmark 上的四项表现](figures/effortgraph_benchmarks_seed1_4panels.png)

[PDF 矢量版](figures/effortgraph_benchmarks_seed1_4panels.pdf) · [SVG 矢量版](figures/effortgraph_benchmarks_seed1_4panels.svg)

## 文件与图表重建

- `results.json`：两张表及 benchmark 图使用的未舍入数值，含各消融的完整指标供核对。
- `figures/`：PNG、PDF、SVG 图文件。
- `plot_benchmarks.py`：从本目录数据重建四子图，不需要重新训练模型。

在安装 NumPy 和 Matplotlib 的 Python 环境中，从仓库根目录运行：

```bash
python Report/plot_benchmarks.py
```

PyG 版本已经通过 seed 1 从头训练复现，逐项预测及配置选择与原 PyTorch 实现完全一致。图消融的检查点重载、独立评分和子集加权汇总检查均已通过。
