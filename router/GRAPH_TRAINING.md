# GraphRouter 风格 GNN：容量实验

## 当前实验：380 训练 / 100 验证

按最新要求，使用全部 380 道训练题，并将原固定 100 道测试题作为验证集比较配置。MLP 打分头，宽度 16/32/64/128，seed=0，各三个设置、1,000 epochs。直接按这 100 题的最终综合分比较宽度，不再做 304/76 划分或额外重训。结果按验证分数报告。

运行 `python router/graph_full380.py`，输出 `runs/router/graph_mlp_full380_seed0/`。原来的点积实验保留；304/76 的 MLP 头队列已由当前实验替代。

## 此前实验设计

以 GraphRouter 论文的任务 / 问题 / 模型关系和遮边预测为基础，将九个 model＋effort 组合视为九个候选节点。实现为两层异构 GAT、单头 attention，每类关系有独立权重。官方仓库当前使用 GeneralConv；本实验是适配我们数据的 GAT 版本。

| 隐藏维度 | 可训练参数 |
|---|---:|
| 16 | 25,713 |
| 32 | 64,225 |
| 64 | 179,649 |
| 128 | 564,097 |

- 冻结 MiniLM，输入为 384 维、L2 归一化的文本向量。Query 沿用已有缓存；task 使用固定任务描述；候选描述包含模型名、版本、effort 和历史实验使用的 token 单价。描述及 embedding 保存到输出目录。
- 参数量包括节点投影、两层 GAT、自身节点变换和 query-task 预测层；MiniLM 的参数另计且冻结。
- 历史回答边使用训练集归一化的质量和 log-cost 两个特征；任务关系使用常数 1。
- 当前 380 道训练题再分成 304 训练 / 76 验证，按任务分层、seed=224。原 100 道测试题固定。
- 每个大小各训练 quality、balanced、cost 三个设置，训练 seed=0。按最终 epoch 的三个验证 reward 等权平均选宽度，同分选较小者。
- 选定后，用全部 380 题重训三个设置，再评估原 100 题并计算综合分。
- 所有任务统一 1,000 epochs、batch=32、BCE、Adam、初始 lr=1e-3，学习率线性衰减至零。Linear 用 Xavier 初始化，GAT 使用 PyG 默认初始化。
- 每个训练 batch 遮住当前题目的全部九条回答边，双向一起移除；这些题也不向任务节点发送消息。预测时新题仅接收任务上下文，历史图只包含训练题。
- 已验证：改变被遮住题目的回答属性不会改变输入图；单独预测与批量预测一致。CUDA scatter 的微小浮点差异按容差检查。
- 每 100 epochs 保存权重及最新 optimizer / scheduler / 抽样随机状态；相同命令支持断点续训。

服务器环境：`/home/ubuntu/CS224W/.venvs/effortgraph`。实测 PyTorch 2.10.0+cu128、PyG 2.8.1、Transformers 5.6.0；新增依赖仅安装到该环境。

```bash
cd /home/ubuntu/CS224W/EffortGraph
../.venvs/effortgraph/bin/python -u router/graph_capacity.py
```

输出在 `runs/router/graph_capacity_seed0/`：`status.json` 为进度，`summary.json` 为各宽度验证结果、选定宽度及最终测试结果；每个任务保存 `config.json`、`history.json`、`result.json` 和 checkpoint。

本轮使用一个训练 seed 比较宽度；后续在多个划分上验证选中配置的稳定性。与已有 MLP 比较时，本版本同时加入图结构、任务描述和候选描述；图结构的独立收益可通过保持相同描述的无图消融实验测量。

参考：[论文](https://arxiv.org/abs/2410.03834)、[官方代码](https://github.com/ulab-uiuc/GraphRouter)、[PyG GATConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GATConv.html)。

## MLP 打分头对照

`graph_mlp_head.py` 复用上述训练流程，只把 query-task decoder 和点积打分替换为 `[h_query; h_task; h_config] → Linear(192,64) → ReLU → Linear(64,1)`。九个配置共享打分头。

两种打分头下的整网均为 179,649 个可训练参数，已逐项验证相同 seed 下 GNN 的初始权重一致。使用相同的 304/76 验证划分与 380/100 最终划分、seed=0、1,000 epochs；暂不加入额外正则化。

```bash
../.venvs/effortgraph/bin/python -u router/graph_mlp_head.py
```

结果写入 `runs/router/graph_mlp_head_seed0/`，`head_variant.json` 记录打分结构及两份代码的校验值。后续过拟合实验优先检查验证曲线，再测试早停、dropout 和 weight decay。
