# 当前固定划分：380 训练 / 100 测试

从统一筛选后的 480 题中，按 dataset、task group 和三个 setting 的标签组合分层抽样，seed=224。

- Frozen、Two-Stage、Joint 共用题目和标签，训练 seed=0。
- 训练：LiveBench 119、SuperGPQA 142、MMLU-Pro 119。
- 测试：LiveBench 31、SuperGPQA 38、MMLU-Pro 31。
- Reward 归一化参数仅使用这 380 道训练题计算。
- `train.jsonl`、`test.jsonl` 保存题目；`manifest.json` 保存标签和统计。
- 复现：`python data/sampled_v4_balance/split_fixed.py`。此前五折保留作历史划分。
