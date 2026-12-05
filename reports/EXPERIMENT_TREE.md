# EffortGraph 三小时实验树

固定 380 道训练题与 100 道验证题。目标为质量优先、均衡、省钱优先三项平均 reward 的等权均值 0.30。训练内选参，固定验证集用于比较各分支的候选。所有结果保存在 [实验目录](../runs/router/sol_3h_20261205/)。

```text
固定划分和现有基线
├── 0. 已有 GNN + MLP head，完成 120 个 checkpoint 的复核
├── A. 局部相似图，连续得分和成本，加任务先验（保留全局基线）
│   ├── A0. 全局 0.26900 / 任务先验 0.26701
│   └── A1. MiniLM 近邻 0.26610（回退）
├── B. 多跳扩散 0.26922 / RBF 核 0.26083（回退到稳定基线）
├── C. 配置图和回退阈值，分开拟合得分与成本（保留任务/结构边版本）
├── D. 折外邻域校准（保留语义 OOF 对照，回退风格邻域）
├── E. 题干、选项、词面多视图（保留题干图 0.27250）
├── F. 冻结模型置信度图（均衡有增益，综合回退）
├── G. 训练内邻接信号诊断（成本图信号强于动作间质量差）
└── H. 将相似图专门用于预测成本（进行中）
```

## 0. 已有 GNN + MLP head

宽度 16、32、64、128，各有三设置、1000 epochs。L4 重跑 checkpoint 评估，共 120 个快照，末轮预测逐一与原训练输出一致。各设置共享 epoch 时，验证最高 composite 为 0.19548（宽度 128，epoch 400），低于固定 mini-low 的 0.21821。保留为历史对照，后续使用连续 outcome 监督。

```sh
/home/ubuntu/CS224W/.venvs/effortgraph/bin/python router/evaluate_graph_checkpoints.py
```

完整 [GNN 末轮结果](../runs/router/sol_3h_20261205/prior_gnn_summary.json) 和 [120 个快照预测与曲线数据](../runs/router/sol_3h_20261205/prior_gnn_checkpoints.json) 已从 L4 同步。

## A. MiniLM 局部图

三次五折训练内 CV，各折按 task group 分配题目，各折只从支持集计算 reward 归一化。28 个训练内候选产生三个固定验证集试验。最优近邻使用 60 条均匀边，邻域均值权重 0.4，其余权重交给分层任务先验。

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| 全局 | 0.26689 | 0.77063 | 0.14553 | -0.10915 | 0.26900 | 保留，无相似图基线 |
| 任务先验 | 0.26651 | 0.76313 | 0.14704 | -0.10915 | 0.26701 | 保留为消融 |
| kNN | 0.26219 | 0.76063 | 0.14681 | -0.10915 | 0.26610 | 回退 |

## B. 多跳连续标签扩散与核岭回归

训练图移除自环，验证节点仅连接训练节点。扩散在训练图上做四步重启随机游走。RBF 核岭回归对连续 score 和 log cost 同时求解；任务核消融只连接数据集和任务类别。18 个训练内候选产生三个固定验证集试验。

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| 多跳扩散 | 0.26166 | 0.76063 | 0.15649 | -0.10947 | 0.26922 | 保存为图对照 |
| RBF + 任务核 | 0.26361 | 0.75063 | 0.14102 | -0.10915 | 0.26083 | 回退 |
| 仅任务核 | 0.26311 | 0.75063 | 0.14234 | -0.10915 | 0.26127 | 保留为消融 |

扩散在验证集的均衡增益约 +0.01096，质量下降 0.01000。相邻方法的训练 CV 都低于全局基线。C 分支用训练选出的全局动作作默认选项，测试更强的收缩和按设置分开的切换条件。

```sh
../.venvs/effortgraph/bin/python router/sol_experiment.py verify
../.venvs/effortgraph/bin/python router/sol_experiment.py neighbors
../.venvs/effortgraph/bin/python router/sol_experiment.py diffusion
```

[A 的参数和预测](../runs/router/sol_3h_20261205/neighbors.json) · [B 的参数和预测](../runs/router/sol_3h_20261205/diffusion.json) · [指标校验与固定策略](../runs/router/sol_3h_20261205/verification.json)

## C. 配置结构和带阈值的动态切换

以训练集每个设置的最佳固定动作作回退。候选动作超过回退动作的预测 reward 达到 CV 所选阈值时才切换。共享 Ridge 对 score 和 log cost 用同一线性算子，等价于直接回归各设置 reward；分开拟合时成本核使用文本结构与任务边，质量允许独立收缩，模型 × effort 配置图只平滑偏离全局动作均值的质量差。63 个训练内候选，四个固定验证集试验。

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| 任务先验 + 阈值 | 0.26841 | 0.75063 | 0.14673 | -0.10915 | 0.26273 | 回退 |
| 共享算子 | 0.26983 | 0.76063 | 0.14822 | -0.10849 | 0.26679 | 回退 |
| 分开拟合 + MiniLM | 0.27132 | 0.77063 | 0.14687 | -0.11016 | 0.26911 | 回退语义边 |
| 分开拟合 + 任务/结构边 | 0.27159 | 0.77063 | 0.15020 | -0.10772 | 0.27104 | 保留为训练内最优对照 |

## D. 折外邻域特征校准

外层每折支持集再切四折。每个支持节点的邻域均值和质量/成本中心化向量仅使用另外三个内折的 outcome；外层查询仅使用外层支持集构图。24 个训练内候选，三个固定验证集试验。

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| 语义邻域 | 0.27018 | 0.76813 | 0.15386 | -0.10915 | 0.27095 | 保留折外语义对照 |
| 风格邻域 | 0.27110 | 0.75313 | 0.14042 | -0.10915 | 0.26147 | 回退 |
| 去除邻域 outcome | 0.27080 | 0.76063 | 0.15090 | -0.10915 | 0.26746 | 保留为消融 |

## E. 文本视图和选项几何

在 L4 用缓存 MiniLM 编码 480 道题的题干与 3132 个选项。长题分窗编码后按 token 数平均。候选图使用题干、题干加选项、或按词面哈希得到的相似边；对照保留任务和选项几何统计。16 个训练内候选，四个固定验证集试验。

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| 题干图 | 0.27063 | 0.77063 | 0.15603 | -0.10915 | 0.27250 | 保留为当前验证最优 |
| 题干 + 选项图 | 0.27073 | 0.77063 | 0.15581 | -0.10915 | 0.27243 | 保留为对照 |
| 词面图 | 0.26960 | 0.77063 | 0.15094 | -0.10915 | 0.27081 | 回退 |
| 去除视图相似边 | 0.27021 | 0.77063 | 0.15460 | -0.10915 | 0.27202 | 保留为匹配消融 |

```sh
../.venvs/effortgraph/bin/python router/sol_experiment.py structure
../.venvs/effortgraph/bin/python router/sol_experiment.py calibration
../.venvs/effortgraph/bin/python router/sol_views.py --device cpu
../.venvs/effortgraph/bin/python router/sol_experiment.py views
../.venvs/effortgraph/bin/python router/sol_audit.py verify
```

[C 的参数和预测](../runs/router/sol_3h_20261205/structure.json) · [D 的参数和预测](../runs/router/sol_3h_20261205/calibration.json) · [E 的参数和预测](../runs/router/sol_3h_20261205/views.json) · [预测与屏蔽校验](../runs/router/sol_3h_20261205/audit.json)

## F. 本地冻结模型置信度图

在现有 L4 上运行冻结的 Qwen2.5-1.5B-Instruct。题干提供 token surprisal，选择题另外提供三种选项顺序下的字母概率分布统计。把这组无监督量用于线性或 RBF 核，使用同样的 380 道训练 outcome 拟合。16 个训练内候选，四个固定验证集试验。

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| 置信度 RBF 图 | 0.26799 | 0.75313 | 0.15942 | -0.10915 | 0.26780 | 回退 |
| 置信度线性核 | 0.26743 | 0.75313 | 0.16388 | -0.11047 | 0.26885 | 保留均衡证据，综合回退 |
| 题干 surprisal 图 | 0.26889 | 0.75313 | 0.15746 | -0.10915 | 0.26715 | 回退 |
| 去除冻结模型特征 | 0.27070 | 0.75313 | 0.14913 | -0.10915 | 0.26437 | 保留为消融 |

```sh
../.venvs/effortgraph/bin/python router/sol_local_signal.py --prepare
../.venvs/effortgraph/bin/python router/sol_local_signal.py
../.venvs/effortgraph/bin/python router/sol_experiment.py signal
```

[模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [冻结特征](../runs/router/sol_3h_20261205/query_signal.json) · [参数和预测](../runs/router/sol_3h_20261205/signal.json)

## G. 哪些 outcome 在图上有信号

训练集按任务中心化后，题干图的 log cost Moran's I 为 0.192，动作间质量差为 -0.011。同任务内随机置换 1023 次的单侧 p 值分别为 0.001 和 0.119。题干图的折外 log cost MSE 比全局动作均值低 42.9%，质量差 MSE 只低 0.76%。以 0.27250 的题干图对每设置固定基线做按数据集分层的配对 bootstrap，综合差为 +0.00350，描述性 95% 区间为 [-0.00271, 0.00965]。

据此把下一支的相似图主要用于估计 log cost 的动作差，质量部分使用强收缩先验。SuperGPQA 发布的难度字段部分取自模型答题表现，本次特征采用题干、选项和主题信息。 [SuperGPQA 论文](https://openreview.net/pdf/0c3ff6d59ece615cdb1908032b66d40f1cc1a1c0.pdf#page=2)

```sh
../.venvs/effortgraph/bin/python router/sol_analysis.py training
../.venvs/effortgraph/bin/python router/sol_analysis.py validation
```

[训练集诊断](../runs/router/sol_3h_20261205/analysis_training.json) · [验证集分解](../runs/router/sol_3h_20261205/analysis_validation.json)
