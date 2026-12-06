# Download and use checkpoints

[GitHub checkpoint release](https://github.com/yanzhen4/cs224w_effortgraph/releases/tag/effortgraph-checkpoints-v1)

- `effortgraph-checkpoint.zip`: the final PyG router, predictions, scores, and encoder configuration.
- `mlp-checkpoints.zip`: Frozen and Two-Stage weights for each of the three objectives; Two-Stage includes the fine-tuned MiniLM encoder.

The main-table runner downloads and verifies these assets automatically. For manual use, run from the repository root:

```bash
mkdir -p checkpoints
gh release download effortgraph-checkpoints-v1 --repo yanzhen4/cs224w_effortgraph --dir checkpoints
(cd checkpoints && shasum -a 256 -c SHA256SUMS)
unzip checkpoints/effortgraph-checkpoint.zip -d checkpoints/effortgraph
unzip checkpoints/mlp-checkpoints.zip -d checkpoints/mlp
```

```python
import numpy as np
import torch
from models.effortgraph import PyGEffortGraph

model = PyGEffortGraph().eval()
model.load_state_dict(torch.load('checkpoints/effortgraph/effortgraph.pt',
                                map_location='cpu', weights_only=True))
z = np.load('runs/router/strong_encoder613_qwen_v1/embeddings.npz')
with torch.no_grad():
    predictions = model(torch.tensor(z['x'][613:]))  # [96, 9, 2]
```

Frozen Qwen weights are available through Hugging Face; the precise encoder configuration is included in the release. Cached embeddings suffice for the reported test set. Text formatting and routing are described in the [method](../METHOD.md). MLP checkpoints contain a `state_dict`; their model classes are in `baselines/mlp.py` and `baselines/mlp_encoder.py`. RouteLLM is trained locally by the main-table runner and writes its checkpoint and threshold configuration to the output directory.
