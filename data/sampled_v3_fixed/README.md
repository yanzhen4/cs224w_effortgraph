# 固定训练 / 测试划分

所有 setting 和 router 共用 `train.jsonl`（320 题）、`test.jsonl`（160 题）。

| Dataset | 训练 | 测试 | 从训练候选池移除 |
|---|---:|---:|---:|
| LiveBench | 100 | 50 | 100 |
| SuperGPQA | 120 | 60 | 120 |
| MMLU-Pro | 100 | 50 | 100 |
| 合计 | 320 | 160 | 320 |

## 关键决策

- 固定使用原 v2 的 fold 0 作为测试集。沿用 quality/fold_0 的抽样结果，seed=224。
- 从剩余 640 题中移除 320 道质量优先 gold label 为 nano low 的题；同分时优先成本最低的配置。
- 题目列表在三个 setting 间完全相同，gold label 分别按各 setting 的 reward 计算。训练集 nano-low 占比分别为 37.19%、37.19%、57.50%。
- 沿用原 640 题训练候选池的归一化参数，记录在 `manifest.json`。
- `split` 字段标记本次 train/test；`fold` 字段保留原 v2 元数据。
- 原始 800 题与历史实验保留。移除题目的 ID 记录在 manifest 中。
- 后续评估在固定 160 题上进行；已有主表记录的是五折共 800 题的历史结果。

## 文件与复现

- `train.jsonl`、`test.jsonl`：完整题目记录。
- `manifest.json`：训练、测试、移除 ID，各 setting 的训练标签，统计、归一化参数和文件校验值。
- `sample.py`：从原始题库、评分和已冻结的 quality/fold_0 抽样记录生成本划分。

在项目根目录运行：`python3 data/sampled_v3_fixed/sample.py`。

MLP：`../.venvs/effortgraph/bin/python router/mlp.py --fixed-split --seeds 1 --workers 3`

全参（先完成对应 MLP baseline）：`../.venvs/effortgraph/bin/python router/finetune_full.py --fixed-split --setting quality --init warm --epochs 50 --save-every 10`

三个 setting 分别为 `quality`、`balanced`、`cost`；初始化为 `warm` 或 `scratch`。新结果写入 `runs/router/mlp_fixed/` 和 `runs/router/full_fixed_*/`。
