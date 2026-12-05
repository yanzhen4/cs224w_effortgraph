# L4：Frozen / Two-Stage / Joint

当前数据为 `data/sampled_v4_balance/fixed_380_100/`：380 题训练、100 题测试，三个方法和三个目标设置共用，seed=0。

| 方法 | 训练方式 | Epochs |
|---|---|---:|
| Frozen | 固定 MiniLM，训练 MLP | 1,000 |
| Two-Stage | 从对应 Frozen 的 MLP 开始，联合微调 MiniLM 和 MLP | 50 |
| Joint | 从预训练 MiniLM 和随机 MLP 开始联合训练 | 50 |

Frozen 使用缓存的 384 维 embedding，Adam、lr=1e-3、batch=32。全参使用 AdamW，encoder lr=2e-5、head lr=1e-4、weight decay=0.01、gradient clip=1；microbatch=8，有效 batch=32，最大文本长度 256，FP32。最后一个不足 32 题的 batch 按实际样本数加权。

服务器目录：`/home/ubuntu/CS224W`。独立环境在 `.venvs/effortgraph`，模型缓存在 `.cache/huggingface`，项目在 `EffortGraph`。环境从服务器现有可用 CUDA 环境复制到本目录，原环境保持原样。

启动或续训：

```bash
cd /home/ubuntu/CS224W/EffortGraph
../.venvs/effortgraph/bin/python -u router/run_l4_fixed.py
```

输出：`runs/router/l4_fixed_380_100_seed0/`。

- `config.json`：超参数、版本和数据/代码校验值。
- `status.json`、`suite.log`：当前任务和进度。
- `<method>/<setting>/history.json`：逐轮训练记录。
- 全参每 10 epochs 保留权重，并更新 `resume.pt`（模型、优化器、随机状态）；Frozen 每 100 epochs 更新。停机前等待最近一次 checkpoint 写完。
- 重启后运行相同命令：已完成任务跳过，其余从最新保存点继续。
- `result.json` 保存测试预测；`summary.json` 和 `README.md` 汇总最终结果。评估统一使用最终 epoch。

三个目标为 quality (1,0)、balanced (0.5,0.5)、cost (0.2,0.8)。Reward 的归一化参数来自 380 道训练题。模型权重和环境留在服务器，代码、数据划分及轻量结果同步 GitHub。
