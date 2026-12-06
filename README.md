# EffortGraph

CS224W final project: joint language-model and reasoning-effort selection with a configuration graph.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yanzhen4/cs224w_effortgraph/blob/main/Colab/EffortGraph_Main_Table.ipynb)

## Start here

The notebook walks through the data, graph construction, PyG model, training loop, routing decisions, main table, graph ablations, and encoder comparisons. Each stage has its own explanation and executable cells. **Runtime → Run all** uses cached text embeddings and published baseline weights; it also trains EffortGraph, the small RouteLLM router, and the analysis models on CPU. No paid language-model calls are needed.

| Component | Location |
|---|---|
| EffortGraph model | [`models/effortgraph.py`](models/effortgraph.py) |
| All baselines | [`baselines/`](baselines/README.md): fixed configurations, MLP Frozen, MLP Two-Stage, RouteLLM |
| Experiment entry points | [`main_experiments/`](main_experiments/README.md) |
| Results | [`Report/README.md`](Report/README.md) |
| Method and experimental settings | [`Report/METHOD.md`](Report/METHOD.md) |
| Shared data, text formatting, and training utilities | `common/` |

EffortGraph uses frozen Qwen3-Embedding-0.6B features, nine model/effort nodes, one same-model mean-message-passing layer in PyG, and a linear quality/cost head. The report presents one fixed run on 613 training and 96 test questions. Exact initialization and training settings are in [`config.json`](main_experiments/config.json); evaluation selection is documented in [`run.json`](Report/reproducibility/run.json).

## Reproduce the main table locally

```bash
git clone https://github.com/yanzhen4/cs224w_effortgraph.git
cd cs224w_effortgraph
git lfs install
git lfs pull
python -m pip install -r Colab/requirements.txt
python main_experiments/run_main_table.py --mode checkpoints
```

Checkpoint mode downloads the released EffortGraph and MLP weights, executes inference, trains RouteLLM on CPU, and recomputes all **13 methods × 4 metrics** from measured outcomes. It checks the results against the report. Outputs in `runs/colab/main/` include `main_table.csv`, `main_table.md`, and `results.json`. Expected composite rewards: EffortGraph **28.2%**, RouteLLM **26.7%**.

Install PyTorch first if your environment does not already provide it. `Colab/requirements.txt` preserves Colab's preinstalled CUDA-enabled PyTorch; `requirements.txt` records the exact local reproduction environment.

## Training and analyses

```bash
# Train only EffortGraph on CPU.
python main_experiments/train_effortgraph.py

# Retrain every learned main-table method; a GPU is recommended for Two-Stage.
python main_experiments/run_main_table.py --mode train --device auto --output runs/colab/train

# Run the fixed graph and encoder experiments.
python main_experiments/run_analysis.py --experiment ablations
python main_experiments/run_analysis.py --experiment encoders
```

Full MLP training uses 1,000 Frozen epochs and 50 Two-Stage epochs per objective and takes substantially longer than checkpoint evaluation. Hardware-dependent numerical differences may affect retraining results.

Prepared questions and outcomes are in `data/`; published experiment records and embedding caches are in `runs/`. JSONL and Parquet files use Git LFS. Model weights are distributed through the [checkpoint release](https://github.com/yanzhen4/cs224w_effortgraph/releases/tag/effortgraph-checkpoints-v1). See the [data guide](data/README_STRUCTURE.md) and [notebook guide](Colab/README.md).
