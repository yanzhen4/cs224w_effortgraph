# EffortGraph

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yanzhen4/cs224w_effortgraph/blob/experiments/sol-3h-20261205/Colab/EffortGraph_Main_Table.ipynb)

Run all notebook cells to reproduce every main-table method. Choose checkpoint evaluation or full retraining. [Instructions](Colab/README.md).

CS224W final project: joint language-model and reasoning-effort routing with a configuration graph.

- [Experiment results](Report/README.md): full LM/MLP baselines, graph ablation, benchmark figure and encoder comparisons.
- [Method and reproducibility](Report/METHOD.md): model equations, PyG implementation, data, training settings and commands for teammates.

Current model: frozen Qwen3-Embedding-0.6B, nine model/effort nodes, one same-model mean-message-passing layer implemented in PyG, and a linear quality/cost head. Current experiments use 613 training questions and the original split-2 test set of 96 questions. Tables report a selected single run; [run provenance](Report/reproducibility/run.json) records its configuration and selection.

## Reproduce the final model

```bash
git lfs install
git lfs pull
python -m pip install -r router/requirements.txt
python router/reproduce_main.py --seed 1 --output runs/router/reproduction/main_seed1
```

The prepared scores and frozen embeddings avoid paid model calls. Expected composite reward: `0.2821101344001052`. See the method document for environment details and the longer baseline/ablation experiments.

## Repository

- `Report/`: teammate-facing results and methods, figures and plotting data.
- `router/`: final model, baseline, ablation, encoder-comparison and verification code.
- `data/`: public benchmark inputs, sampling records and prepared splits.
- `baseline/`: original LM evaluation and grading tools.
- `runs/`: saved evaluation records and predictions; download model weights from the [checkpoint release](https://github.com/yanzhen4/cs224w_effortgraph/releases/tag/effortgraph-checkpoints-v1).

JSONL and Parquet files use Git LFS. [Data structure](data/README_STRUCTURE.md) · [Historical sampling statistics](data/README_STATISTICS.md).
