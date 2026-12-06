# 一键复现主实验表

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yanzhen4/cs224w_effortgraph/blob/main/Colab/EffortGraph_Main_Table.ipynb)

打开 notebook 后，选择 **Runtime → Run all**。默认使用 CPU，自动下载代码、613/96 数据、文本缓存和检查点，执行模型推理并生成全部 13 行主表结果。

## 两种运行方式

| 模式 | 执行内容 | 运行环境 |
|---|---|---|
| `checkpoints`（默认） | 对 EffortGraph 和两个 MLP baseline 执行推理，从逐题评分重新计算主表 | CPU 即可 |
| `train` | 从头训练 EffortGraph；训练三个目标的 MLP Frozen，再分别微调 MiniLM 得到 MLP Two-Stage；随后执行推理并计算主表 | 推荐 GPU |

九个固定 LM 配置直接使用公开的逐题质量与成本测量记录。无需 API key。冻结文本编码器的输出已缓存，因此无需下载 Qwen 编码器权重。MLP Two-Stage 使用原始题目文本进行训练与推理。

点击运行后会依次完成数据准备、模型执行、指标计算和结果导出。主表包含质量优先、均衡、省钱优先和综合 reward，计算时使用训练集归一化参数。

完整训练执行三个目标各自 1000 轮 Frozen 训练及 50 轮 Two-Stage 微调。微调每 5 轮保存恢复点；同一运行环境中重跑可继续。Colab 重置后本地文件会清空，需要自行保存训练目录。不同硬件上的重新训练可能产生不同结果；输出会显示与报告的逐项差值。

## 输出

- `main_table.csv`、`main_table.md`：本次实际计算的主表。
- `results.json`：指标、配置选择、EffortGraph 预测与报告差值。
- `main_table_results.zip`：可直接下载的结果包。

结果来自本次模型执行。报告数值只用于最后核对；默认模式发现指标不一致时会报错并保留本次输出。

本地运行相同入口：

```bash
python main_experiments/run_main_table.py --mode checkpoints --output runs/colab/checkpoints
python main_experiments/run_main_table.py --mode train --device auto --output runs/colab/train
```

## 消融实验

图消融的运行命令、结构差异和设置见 [方法说明](../main_experiments/README.md#图消融)。主表 notebook 专注于九个固定配置、MLP Frozen、MLP Two-Stage、RouteLLM 和 EffortGraph。

## 验证范围

当前目录结构下，主表入口已通过公开 checkpoint 下载、真实模型推理和 RouteLLM 训练，全部 13 行、52 个指标与报告一致。EffortGraph、图消融和编码器比较已重新运行并核对。Google Colab 托管环境中的端到端执行仍待验证。

RouteLLM在两种模式下均使用 CPU 从头训练，随后加入主表。它使用缓存的 Qwen 问题表示，训练内部验证集选择轮数和阈值；无需下载额外权重。
