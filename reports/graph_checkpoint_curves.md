# GNN＋MLP 头：每 100 epochs 验证

380 训练 / 100 验证，seed=0。综合分为同一 epoch 下三个 setting reward 的等权平均。
本次评估 83 个已保存 checkpoint；未完成部分留空。

![验证曲线](figures/graph_mlp_checkpoint_curves.png)

| 宽度 | 质量优先最佳 epoch / reward | 均衡最佳 epoch / reward | 省钱最佳 epoch / reward | 同 epoch 最佳综合分 |
|---|---|---|---|---|
| 16 | 200 / 0.5988 | 200 / 0.1166 | 100 / -0.1403 | 200 / 0.1899 |
| 32 | 200 / 0.5624 | 100 / 0.1069 | 100 / -0.1342 | 100 / 0.1740 |
| 64 | 500 / 0.5913 | 300 / 0.1064 | 300 / -0.1396 | 300 / 0.1815 |
| 128 | 待完成 | 待完成 | 待完成 | 待完成 |

可复现评估：`python router/evaluate_graph_checkpoints.py`；绘图：`python reports/plot_graph_checkpoints.py`。
原始评估记录：`runs/router/graph_mlp_full380_seed0/checkpoint_evaluation.json`。
