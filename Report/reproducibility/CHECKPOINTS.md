# 下载并使用检查点

[GitHub Release：EffortGraph checkpoints](https://github.com/yanzhen4/cs224w_effortgraph/releases/tag/effortgraph-checkpoints-v1)

- `effortgraph-checkpoint.zip`：最终 PyG 路由网络、预测与评分记录、冻结编码器配置和运行记录。
- `mlp-checkpoints.zip`：质量、均衡、省钱三个目标各自的 Frozen 与 Two-Stage 权重；Two-Stage 包含微调后的 MiniLM 参数。
- `SHA256SUMS`：两个压缩包的 SHA-256；包内 `manifest.json` 记录每个文件的来源与校验值。

在仓库根目录执行：

```bash
mkdir -p checkpoints
 gh release download effortgraph-checkpoints-v1 --repo yanzhen4/cs224w_effortgraph --dir checkpoints
(cd checkpoints && shasum -a 256 -c SHA256SUMS)
unzip checkpoints/effortgraph-checkpoint.zip -d checkpoints/effortgraph
unzip checkpoints/mlp-checkpoints.zip -d checkpoints/mlp
```

加载最终模型：

```python
import sys
import numpy as np
import torch
sys.path.insert(0, 'router')
from pyg_effortgraph import PyGEffortGraph

model = PyGEffortGraph().eval()
model.load_state_dict(torch.load('checkpoints/effortgraph/effortgraph.pt',
                                map_location='cpu', weights_only=True))
z = np.load('runs/router/strong_encoder613_qwen_v1/embeddings.npz')
x = torch.tensor(z['x'][613:])
with torch.no_grad():
    predictions = model(x)  # [96, 9, 2]: normalized quality and log-cost
```

冻结的 Qwen 编码器权重通过 Hugging Face 下载，精确 revision 见包内 `encoder_protocol.json`；仓库缓存足以复现当前测试集。新问题的文本处理、预测归一化和配置选择规则见 [方法说明](../METHOD.md)。MLP 权重为包含 `state_dict` 的字典，模型类分别为 `router/mlp.py` 和 `router/mlp_encoder.py` 中定义的类；构建方式见 `router/mlp_expanded613.py`。
