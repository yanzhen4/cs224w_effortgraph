# EffortGraph model

- `effortgraph.py`: the reported `PyGEffortGraph` and its `SameModelMean` PyG layer.
- `reference.py`: configuration features, checkpoint-compatible initialization, and the dense reference/direct-self model.

Input shape: `[batch, 2048]`, concatenating frozen question and task-category embeddings. Nine nodes represent three language models at three effort levels. Each node averages its two same-model neighbors, concatenates that average with its own representation, and predicts two values through a shared linear head.

Output shape: `[batch, 9, 2]`. The channels are normalized quality and normalized log-cost. Training updates the text projection, configuration projection, and output head. The text encoder remains frozen.

Train with `python main_experiments/train_effortgraph.py`. The [Colab notebook](../Colab/EffortGraph.ipynb) shows the PyG message-passing code and forward pass in one modeling cell, followed by the training loop.
