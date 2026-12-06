# EffortGraph 主模型

- `effortgraph.py`：报告使用的 `PyGEffortGraph` 与 `SameModelMean` 消息传递层。
- `reference.py`：共享配置特征与 checkpoint 兼容的初始化；同时提供无消息传递对照。

输入为问题与任务类别的冻结 embedding 拼接向量 `[batch, 2048]`。三个模型各三个 effort 构成九节点图；同模型的两个邻居均值与自身表示拼接，线性头输出 `[batch, 9, 2]`，两个通道分别对应归一化质量与 log-cost。

训练入口：`python main_experiments/train_effortgraph.py`。
