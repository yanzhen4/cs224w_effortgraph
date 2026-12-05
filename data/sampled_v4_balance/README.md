# 筛选后的 480 题数据池

从原始 800 题中筛去 320 道在三个目标下都选择 GPT-5-nano low 的题，保留 LiveBench 150、SuperGPQA 180、MMLU-Pro 150。`all.jsonl` 保存题目，`manifest.json` 保存筛选来源与统计。

当前实验使用 [expanded613_split2_v1](../expanded613_split2_v1/) 中独立准备的 613 道训练题与 96 道测试题。

[fixed_380_100](fixed_380_100/README.md) 为早期固定划分。
