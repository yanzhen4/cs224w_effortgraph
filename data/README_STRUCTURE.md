# 数据目录

| 路径 | 用途 |
|---|---|
| `expanded613_split2_v1/` | 当前实验的 613 道训练题、96 道测试题、九配置评分、MiniLM 缓存及样本清单 |
| `combined_v2_800.jsonl` | 早期原始 800 题评测池，供 LM 评测工具及来源核对使用 |
| `raw/` | LiveBench、MMLU-Pro、SuperGPQA 原始数据、下载工具与来源记录 |
| `README_STATISTICS.md` | 当前训练／测试数据规模 |

Colab 和主表复现直接读取 `expanded613_split2_v1/`，Qwen 文本缓存位于 `runs/router/strong_encoder613_qwen_v1/embeddings.npz`。无需重新抽样或调用付费模型。原始 LM 调用与评分记录位于 `runs/full/`。

当前实验方法与运行入口见 [方法说明](../Report/METHOD.md)，主表一键复现见 [Colab](../Colab/README.md)。
