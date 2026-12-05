# EffortGraph

CS224W final project: joint model and reasoning effort selection with graph neural networks.

- Three datasets: LiveBench, SuperGPQA, and MMLU-Pro.
- 600 sampled questions per dataset; 1,800 questions across 17 task groups.
- [Data structure and reproduction](data/README_STRUCTURE.md)
- [Dataset statistics and sampling decisions](data/README_STATISTICS.md)
- [GPT-5 baseline report](reports/baseline_report.md): 800-question v2 set (`data/sampled_v2`), 9 configurations (gpt-5-nano / gpt-5-mini / gpt-5 x low / medium / high), responses and scores in `runs/`, MLP router baseline.
- [Data expansion round 1](reports/data_expansion_report.md): 1,000 new questions (800 training candidates / 200 fixed reference test), two-end screening, nine-configuration completion, retests and gold labels; data in [`data/expansion_1000`](data/expansion_1000/README.md).
- [Balance router comparison](reports/router_reward_comparison.md): original versus balanced training data; [CPU training and environment](router/TRAINING.md).

## Current results

- [GraphRouter-style GNN capacity experiment](router/GRAPH_TRAINING.md): compare hidden widths 16/32/64/128 using validation selection, then refit on 380 questions and evaluate on the fixed 100-question test set.

Current experiments use a [fixed 380-train / 100-test split](data/sampled_v4_balance/fixed_380_100/README.md) from the filtered 480-question set. Frozen, Two-Stage, and Joint share this split across all three objectives, with seed 0 on an NVIDIA L4. [L4 training and resume instructions](router/L4_TRAINING.md). The table below records the earlier five-fold experiments.

The current pilot contains 800 questions and 7,200 scored model responses. The table compares seed 0 across five folds, using identical held-out questions and the final checkpoint. Balance uses 320 training questions per fold; Original MLP uses 640. Full fine-tuning jointly updates MiniLM and the routing head for 50 epochs.

| Router | Quality-first | Balanced | Cost-first |
|---|---:|---:|---:|
| Original MLP | 0.6741 | 0.1835 | -0.0865 |
| Balance MLP | 0.6923 | 0.1708 | -0.1266 |
| Full fine-tuning, warm start | 0.6916 | 0.1801 | -0.1088 |
| Full fine-tuning, fresh head | 0.6005 | 0.1879 | -0.0597 |

Increasing trainable parameters from 31,105 to 22.60M did not yield consistent reward improvements. Warm start improves the cost-aware Balance MLP results but remains below Original MLP; fresh-head training always selects nano low. No learned router beats the best fixed configuration for its objective. The graph router is the next experiment.

- [Milestone report (PDF)](reports/milestone/milestone.pdf) · [LaTeX source](reports/milestone/milestone.tex), using the proposal's NeurIPS template.
- Training: [MLP](router/mlp.py), [full fine-tuning](router/finetune_full.py), [suite runner](router/run_full_suite.py).
- [Balance splits and sampling code](data/sampled_v2_balance/); predictions and metrics in `runs/router/`.
- Recompute the milestone table: `python reports/milestone/build_metrics.py`. Model checkpoints remain local.

## Download

Install [Git LFS](https://git-lfs.com/), then run:

```bash
git lfs install
git clone https://github.com/yanzhen4/cs224w_effortgraph.git
cd cs224w_effortgraph
git lfs pull
```

JSONL and Parquet files are stored with Git LFS. Sampling scripts are in `data/sampled/{dataset}/sample.py`.
