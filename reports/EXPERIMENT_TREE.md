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
├── H. 将相似图专门用于预测成本（综合 0.26940，回退）
├── I. 直接优化 reward 的浅决策树（交叉验证回退到固定动作）
├── J. 24 次嵌套 CV 与整任务留出（固定动作总体更稳）
├── K. 任务动作差的经验贝叶斯收缩（词面残差 0.27180，保留对照）
├── L. 精确留一预测学习多核组合（最优 0.27113，回退语义核）
├── M. 固定宽度 GNN 的连续 outcome 监督（0.26876，保留消息边对照）
├── N. 训练样本量学习曲线（题干图在最大档有小幅增益）
├── O. 保守预测集成（中位数 0.27297，保留）
├── P. 第二语义编码器的主题和推理视图（0.27233，回退）
├── Q. 基于配对差值不确定度的图切换（0.27119，回退）
├── R. 动作胜负的折外图概率模型（0.27105，保留对照）
├── S. 谱图坐标回归（仅训练 CV，回退）
├── T. 96 次扩展嵌套 CV，检验仅动态均衡设置（进行中）
├── U. 同任务随机换边（题干图均衡增益小且可测）
├── V. 任务节点跨组传递（125 种整任务留出，回退）
├── W. 长题题头、题尾与双视图（检查截断，回退）
├── X. 整数据集留出（图和结构策略均回退到固定动作）
├── Y. 同一 GNN 用期望 regret 训练（训练 CV 0.26902，回退）
├── Z. 均衡设置按数据集收缩选择（一次验证 0.27253，保留对照）
├── AA. 对三种决赛策略重新嵌套选参（进行中）
└── AB. GNN 目标与消息边的随机初始化复核（L4 进行中）
```

## 0. 已有 GNN + MLP head

宽度 16、32、64、128，各有三设置、1000 epochs。L4 重跑 checkpoint 评估，共 120 个快照，末轮预测逐一与原训练输出一致。质量设置的四个宽度末轮在线训练标签准确率均为 99.74%。各设置共享 epoch 时，验证最高 composite 为 0.19548（宽度 128，epoch 400），低于固定 mini-low 的 0.21821。保留为历史对照，后续使用连续 outcome 监督。

```sh
/home/ubuntu/CS224W/.venvs/effortgraph/bin/python router/evaluate_graph_checkpoints.py
../.venvs/effortgraph/bin/python reports/plot_graph_checkpoints.py \
  --source runs/router/sol_3h_20261205/prior_gnn_checkpoints.json \
  --svg runs/router/sol_3h_20261205/prior_gnn_curves.svg
```

完整 [GNN 末轮结果](../runs/router/sol_3h_20261205/prior_gnn_summary.json) 和 [120 个快照预测与曲线数据](../runs/router/sol_3h_20261205/prior_gnn_checkpoints.json) 已从 L4 同步。 [更新的验证曲线](../runs/router/sol_3h_20261205/prior_gnn_curves.svg)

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

## H–I. 成本专用图、直接 reward 树

H 用全局或任务先验估计质量，用结构核拟合平均 log cost，再用带配置边收缩的成本差核拟合各动作相对成本；消融去除题干和词面边。I 保持相同固定动作回退，并比较仅用结构、使用语义邻域 outcome、使用风格邻域 outcome 的浅树。树直接最大化训练 reward，邻域特征从四折折外生成。H 的 18 个训练内候选产生两个验证试验；I 的 15 个训练内候选产生三个验证试验。

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| 成本题干/词面图 | 0.27059 | 0.77063 | 0.14673 | -0.10915 | 0.26940 | 回退 |
| 成本结构核 | 0.27023 | 0.77063 | 0.14234 | -0.10915 | 0.26794 | 保留为消融 |
| 三种直接 reward 树 | 0.26689 | 0.77063 | 0.14553 | -0.10915 | 0.26900 | 三者均选固定动作 |

## J. 独立检查选参过程

仅在 380 道训练题内做两组 24 次五折嵌套 CV。第一组按任务分层，第二组每外折整组留出三个任务，各数据集一个。内层用两次四折选择候选，比较训练内 reward 最大、对固定动作的配对下界、保留语义边或去除语义边等选择规则。固定验证集试验数为零。运行目录保留每个种子的结果。

| 内层选择方法 | 任务分层外折综合 | 整任务留出外折综合 |
|---|---:|---:|
| 每设置固定配置 | 0.26654 | 0.26878 |
| 训练 CV 最大 | 0.26496 | 0.26399 |
| 配对下界 | 0.26688 | 0.26562 |
| 语义边候选 | 0.26586 | 0.26494 |
| 去除语义边候选 | 0.26530 | 0.26470 |

按任务分层时，训练 CV 最大策略的均衡分增加 0.00956，质量分下降 0.01384。整任务留出时，两者分别下降 0.00492 和 0.00933。保留固定动作作为新任务与稀疏支持的对照。

[分层嵌套 CV](../runs/router/sol_3h_20261205/analysis_stability_stratified.json) · [整任务留出](../runs/router/sol_3h_20261205/analysis_stability_task_blocked.json)

## K–L. 动作差的后验收缩与核组合

K 在 380 道训练题内估计动作差的组内协方差和任务间协方差，对任务效应做经验贝叶斯收缩，再比较加入词面残差边。L 在每次拟合的固定图几何上，用精确留一预测拟合非负的多核权重，比较动作差目标、绝对 outcome 目标及去除文本相似边的消融。留一公式与 30 次显式重拟合逐项一致。K 的 10 个训练内候选产生两个验证试验；L 的 15 个训练内候选产生三个验证试验。

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| 经验贝叶斯任务先验 | 0.27048 | 0.77063 | 0.14673 | -0.10915 | 0.26940 | 保留为消融 |
| 经验贝叶斯 + 词面残差 | 0.26972 | 0.77063 | 0.15392 | -0.10915 | 0.27180 | 保留为图对照 |
| 动作差核组合 | 0.27069 | 0.77063 | 0.15038 | -0.10915 | 0.27062 | 回退 |
| 绝对 outcome 核组合 | 0.27110 | 0.77063 | 0.14992 | -0.10915 | 0.27047 | 回退 |
| 动作差核组合，去除语义边 | 0.27079 | 0.77063 | 0.15192 | -0.10915 | 0.27113 | 保留为消融 |

```sh
for stage in cost_focus policy_tree hierarchical kernel_mix; do
  ../.venvs/effortgraph/bin/python router/sol_experiment.py "$stage"
done
for mode in stratified task_blocked; do
  ../.venvs/effortgraph/bin/python router/sol_stability.py "$mode" \
    --repeats 24 --inner-repeats 2 --workers 2 --scratch ../.cache/sol_3h_20261205/nested \
    --stages neighbors diffusion structure calibration views signal cost_focus policy_tree
done
```

[成本图](../runs/router/sol_3h_20261205/cost_focus.json) · [reward 树](../runs/router/sol_3h_20261205/policy_tree.json) · [经验贝叶斯](../runs/router/sol_3h_20261205/hierarchical.json) · [留一核组合](../runs/router/sol_3h_20261205/kernel_mix.json)

## M. 原 GNN 的连续监督

固定宽度 16。复用已有任务和配置图，预测中心化的 score 与 log cost 残差。每批仅用其它训练题构造 outcome 边、归一化以及任务先验。匹配消融去除消息边，保留相同解码头和任务先验。三次五折训练内 CV 从 epoch 20、60、120、180 和三个阈值中选参，加固定回退，共 26 个候选和两个验证试验。L4 完成后逐题重放与保存预测一致。

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| 连续监督，保留消息边 | 0.26948 | 0.77063 | 0.14482 | -0.10915 | 0.26876 | 保留连续监督与消息边对照 |
| 连续监督，去除消息边 | 0.26827 | 0.77063 | 0.13205 | -0.10915 | 0.26451 | 保留为消融 |

```sh
/home/ubuntu/CS224W/.venvs/effortgraph/bin/python router/sol_continuous_gnn.py
/home/ubuntu/CS224W/.venvs/effortgraph/bin/python router/sol_continuous_gnn.py --replay
```

[连续 GNN 试验](../runs/router/sol_3h_20261205/continuous_gnn.json)

## N. 训练样本量和收益

仅在 380 道训练题内用 24 次外层 CV，对比同一外折支持集的四个规模档。内层选择策略，所有规模档均用完整外折支持集的归一化数值评估。固定验证集试验数为零。

| 平均支持题数 | 固定配置 | 题干图 | 去除题干边 |
|---|---:|---:|---:|
| 79 | 0.26051 | 0.25965 | 0.25974 |
| 157 | 0.26422 | 0.26256 | 0.26264 |
| 225 | 0.26527 | 0.26519 | 0.26506 |
| 304 | 0.26677 | 0.26769 | 0.26726 |

## O. 配对收益的保守集成

四个专家分别使用任务/结构特征、MiniLM 题干图、词面残差和冻结模型置信度。每个外折内重新选专家参数。按 setting 对相对固定动作的预测收益差取中位数，或要求多数专家同意后取均值。匹配消融替换后三个专家的相关视图，保留训练与选参流程。16 个外层候选条目产生四个验证试验。

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| 中位数 | 0.27149 | 0.77063 | 0.15743 | -0.10915 | 0.27297 | 保留验证最优 |
| 多数同意均值 | 0.27110 | 0.77063 | 0.14578 | -0.10915 | 0.26908 | 回退 |
| 训练 CV 单专家 | 0.26981 | 0.77063 | 0.15053 | -0.10915 | 0.27067 | 回退 |
| 中位数，去除语义/词面/置信度视图 | 0.27094 | 0.77063 | 0.14643 | -0.10915 | 0.26930 | 保留为匹配消融 |

```sh
../.venvs/effortgraph/bin/python router/sol_sample_size.py --repeats 24 --workers 1
../.venvs/effortgraph/bin/python router/sol_consensus.py
../.venvs/effortgraph/bin/python router/sol_consensus.py --ablation
```

[训练学习曲线](../runs/router/sol_3h_20261205/analysis_sample_size.json) · [集成](../runs/router/sol_3h_20261205/consensus.json) · [集成消融](../runs/router/sol_3h_20261205/consensus_ablation.json)

## P–R. 额外图视图与动作切换

P 用冻结的 Qwen3-Embedding-0.6B 在 L4 将同一段题目文本编码成主题视图和推理视图，成本模型维持相同的结构核。Q 用图权重估计相对固定动作的配对收益及其加权标准误，每设置从训练内 CV 选惩罚。R 以折外近邻 outcome 为特征，预测相对固定动作的质量胜负概率，并与同特征的线性收益差回归比较。15、12、15 个候选条目各产生三个验证试验。 [Qwen3 模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

| 策略 | 训练 CV 综合 | 验证质量 | 验证均衡 | 验证省钱 | 验证综合 | 决策 |
|---|---:|---:|---:|---:|---:|---|
| Qwen 主题图 | 0.27020 | 0.77063 | 0.15552 | -0.10915 | 0.27233 | 回退 |
| Qwen 推理图 | 0.27019 | 0.77063 | 0.15552 | -0.10915 | 0.27233 | 回退 |
| 去除 Qwen 图 | 0.27022 | 0.77063 | 0.15659 | -0.10915 | 0.27269 | 保留为消融 |
| MiniLM 配对切换 | 0.26955 | 0.76063 | 0.15387 | -0.11047 | 0.26801 | 回退 |
| Qwen 配对切换 | 0.26829 | 0.77063 | 0.15210 | -0.10915 | 0.27119 | 回退 |
| 仅任务先验配对切换 | 0.26993 | 0.77063 | 0.14673 | -0.10915 | 0.26940 | 保留为消融 |
| 折外图 + 胜负 logistic | 0.26819 | 0.77063 | 0.15167 | -0.10915 | 0.27105 | 保留为概率目标对照 |
| 折外图 + 线性收益差 | 0.26689 | 0.77063 | 0.14553 | -0.10915 | 0.26900 | 选回固定动作 |
| 去除折外图的胜负 logistic | 0.26807 | 0.77063 | 0.14541 | -0.10915 | 0.26896 | 保留为消融 |

## S. 训练图谱坐标

抽取近邻图归一化邻接矩阵的前 8 或 16 个非常量谱坐标，经 Nyström 扩展为查询特征。MiniLM 和 Qwen 图的训练 CV 综合分分别为 0.27049 和 0.27050，去除图坐标后为 0.27174。停止该支，固定验证集试验数为零。

## T. 仅动态均衡的扩展嵌套 CV

以 J 为起点加入后续简单策略。每个外折再次从训练支持集选择策略，比较三设置一起选择与质量、省钱固定后只选择均衡策略。分别运行 96 次分层和 96 次整任务留出，每次仍是外五折、内两次四折。固定验证集试验数为零，单个种子完成后原子保存。

```sh
../.venvs/effortgraph/bin/python router/sol_embedding.py --prepare --device cpu
../.venvs/effortgraph/bin/python router/sol_embedding.py --device cpu
for stage in retrieval paired_gate dueling; do
  ../.venvs/effortgraph/bin/python router/sol_experiment.py "$stage"
done
../.venvs/effortgraph/bin/python router/sol_experiment.py spectral --train-only
for mode in stratified task_blocked; do
  ../.venvs/effortgraph/bin/python router/sol_stability.py "$mode" \
    --repeats 96 --inner-repeats 2 --workers 2 --balanced-only --label extended \
    --scratch ../.cache/sol_3h_20261205/nested_extended
done
```

[检索编码器](../runs/router/sol_3h_20261205/retrieval.json) · [配对切换](../runs/router/sol_3h_20261205/paired_gate.json) · [成对胜负](../runs/router/sol_3h_20261205/dueling.json) · [训练谱诊断](../runs/router/sol_3h_20261205/analysis_spectral_cv.json)

## U–X. 训练图信号与外推边界

| 诊断 | 结果 | 决策 |
|---|---|---|
| U. 同任务内打乱题干边的训练节点对应关系，1023 次 | 保持配对的均衡增益 +0.00095，打乱后均值 -0.00074，单侧置换尾部比例 0.0303 | 保留弱图信号证据 |
| V. 任务名图，穷举 125 个三任务留出组合 | 固定策略 0.26875，任务图 0.26673，按数据集中心化后 0.26821 | 回退到固定动作 |
| W. 只编码题头、只编码题尾、双视图 | 训练 CV 最优 0.26860，去除分段边的最优 0.26821，已有结构策略 0.27159 | 停止该支 |
| X. 训练集内整数据集留出 | 图和结构策略对三个留出数据集均选择同一组固定动作，汇总综合 0.27387 | 保留为外推对照 |

训练与验证共有两对题的原始 MiniLM 最近余弦大于 0.95，题干和选项的规范化全文匹配数为零。一对 LiveBench 数学题的原始向量余弦为 1.00000，题尾视图可区分这两题。U–X 的固定验证集试验数为零。

```sh
../.venvs/effortgraph/bin/python router/sol_graph_null.py --draws 1023 --workers 1
../.venvs/effortgraph/bin/python router/sol_task_transfer.py
../.venvs/effortgraph/bin/python router/sol_segment_graph.py --extract
../.venvs/effortgraph/bin/python router/sol_domain_transfer.py
```

[置换](../runs/router/sol_3h_20261205/analysis_graph_null.json) · [任务图](../runs/router/sol_3h_20261205/analysis_task_transfer.json) · [分段](../runs/router/sol_3h_20261205/analysis_segment_graph.json) · [整数据集留出](../runs/router/sol_3h_20261205/analysis_domain_transfer.json)

## Y. GNN 直接优化期望 regret

复用 M 的宽度、训练批次、配置图和图边消融。用预测 reward 的 softmax 分配动作概率，训练目标改为三个设置的期望 regret，损失使用同一训练支持集归一化的真实 reward。三次五折训练内 CV 中，消息图为 0.26902，去除消息边为 0.26708。M 的连续 outcome 回归消息图为 0.26948，因此回退到连续回归。固定验证集试验数为零。

```sh
/home/ubuntu/CS224W/.venvs/effortgraph/bin/python router/sol_continuous_gnn.py \
  --objective expected_regret --train-only
```

[期望 regret 的训练内预测](../runs/router/sol_3h_20261205/analysis_gnn_expected_regret_cv.json)

## Z. 按数据集学习选择器

质量和省钱设置各用训练集选出的固定配置。均衡设置在同一个小候选库上做内层 CV，并把每个数据集的配对收益向全局收缩。常规外折中，按数据集选参达到 0.27217，同候选库的全局选择为 0.27061。整任务留出时两者为 0.26860 和 0.26843，固定配置为 0.26870。按常规外折成绩锁定优胜规则，再做一次固定验证，质量 0.77063、均衡 0.15613、省钱 -0.10915、综合 0.27253。保留为当前训练内 CV 最高的已验证对照。

```sh
../.venvs/effortgraph/bin/python router/sol_dataset_selector.py
../.venvs/effortgraph/bin/python router/sol_dataset_selector.py --validate-winner
```

[训练内选择](../runs/router/sol_3h_20261205/analysis_dataset_selector.json) · [一次验证的预测](../runs/router/sol_3h_20261205/dataset_selector.json)

## AA. 决赛策略的训练内复核

对任务/结构核、按数据集选择、中位数集成用两个模式各做 48 次外层五折。质量和省钱设为训练选出的固定动作。结构核与数据集策略在每个外折重新选择参数。集成的专家、切换阈值分别经过内层支持集和中层留出，外折仅用于计算 reward。固定验证集试验数为零。

```sh
for mode in stratified task_blocked; do
  ../.venvs/effortgraph/bin/python router/sol_finalists.py "$mode" \
    --repeats 48 --workers 1 --scratch ../.cache/sol_3h_20261205/finalists
done
../.venvs/effortgraph/bin/python router/sol_stability_groups.py \
  --scratch ../.cache/sol_3h_20261205/nested_extended --repeats 96
```

## AB. 固定训练设置的随机初始化复核

在两个额外五折划分下，配对比较 12 个初始化。所有模型固定宽度 16、20 epochs，均衡切换阈值 0.015。比较连续 outcome 与期望 regret 两种训练目标、保留与去除消息边两种图条件。质量和省钱使用训练选出的固定动作，固定验证集试验数为零。

```sh
/home/ubuntu/CS224W/.venvs/effortgraph/bin/python router/sol_gnn_repeats.py --seeds 12 --fold-repeats 2
```
