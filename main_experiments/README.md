# Experiments and reproduction

Run commands from the repository root. `config.json` fixes initialization and training epochs for the reported run. Reproduction uses these settings directly.

| File | Purpose | Output |
|---|---|---|
| `run_main_table.py` | Evaluate or retrain 13 methods and compute the Oracle upper bound | CSV, Markdown, actions, and differences from the report |
| `train_effortgraph.py` | Train EffortGraph from scratch | Checkpoint, predictions, and four rewards |
| `run_analysis.py` | Graph ablations and frozen-encoder comparisons | Checkpoints, actions, and metrics for each setting |
| `build_tables.py` | Rebuild report data from saved per-question records | `Report/data/results.json` |
| `config.json` | Fixed initialization and per-experiment training epochs | Reproduction settings |

## Main table

```bash
python main_experiments/run_main_table.py --mode checkpoints
python main_experiments/run_main_table.py --mode train --device auto --output runs/colab/train
```

Checkpoint mode downloads the released EffortGraph and MLP weights; both modes train the small RouteLLM model on CPU. Both execute the models and score their decisions using the same measured quality/cost records. Checkpoint mode raises an error on a mismatch with the report and keeps the computed outputs for inspection.

```bash
python main_experiments/train_effortgraph.py --output runs/reproduction/effortgraph
```

This trains EffortGraph for 12 epochs using frozen Qwen features. It preserves existing result directories; choose a new `--output` path to run again.

## Graph ablations

```bash
python main_experiments/run_analysis.py --experiment ablations
```

Runs same-model edges, same-effort edges, both relations, random graphs, Direct-Self, and Duplicate-Self. Random-Graph averages three fixed connectivity permutations with the same training initialization. Outputs are in `runs/reproduction/analysis/ablations/`.

## Encoder comparisons

```bash
python main_experiments/run_analysis.py --experiment encoders
```

Runs graph and Direct-Self models on released MiniLM, Qwen, BERT, RoBERTa, and DistilBERT embedding caches. Each cache must match the shared question IDs exactly. Outputs are in `runs/reproduction/analysis/encoders/`.

## Evaluation protocol

The training pool contains 613 questions and the test set 96. All nine outcomes for a question share its split. Quality-first, Balanced, and Cost-first use quality/cost weights `(1,0)`, `(0.5,0.5)`, and `(0.2,0.8)`. Training-only bounds normalize quality and log-cost. Composite reward averages the three objectives; percentage displays multiply reward by 100.

Shared loading and normalization are in `common/dataset.py` and `common/data.py`; graph training and action selection are in `common/training.py`. Model implementations are in `models/` and `baselines/`. The notebook exposes these stages as separate executable cells.
