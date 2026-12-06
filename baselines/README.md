# Baselines

All baselines are evaluated on the same 96 test questions using the shared main-table evaluator.

| Baseline | Files | Method |
|---|---|---|
| Nine fixed LM configurations | `fixed.py` | Always choose one model/effort configuration |
| MLP Frozen | `mlp.py`, `train_mlp.py` | Train an objective-specific routing head on frozen MiniLM features |
| MLP Two-Stage | `mlp_encoder.py`, `train_mlp.py` | Jointly fine-tune MiniLM and the head from the Frozen checkpoint |
| RouteLLM | `routellm.py` | Learn quality preferences with matrix factorization and route between GPT-5-nano low and GPT-5 high |

## Run from the repository root

```bash
# All baselines and EffortGraph, using published weights where available.
python main_experiments/run_main_table.py --mode checkpoints

# Train both MLP baselines; cpu and mps are also supported.
python baselines/train_mlp.py --device cuda --output runs/reproduction/mlp

# Train and evaluate RouteLLM on CPU.
python baselines/routellm.py --output runs/reproduction/routellm
```

MLP outputs are organized by routing objective and include checkpoints, per-question choices, and rewards. RouteLLM uses frozen Qwen question embeddings and pairwise benchmark-quality labels. Of the 613 training questions, 490 fit the model and 123 select the epoch and objective-specific thresholds. The checkpoint and thresholds are saved before test evaluation. Its structure follows the [official RouteLLM MF implementation](https://github.com/lm-sys/RouteLLM/blob/main/routellm/routers/matrix_factorization/model.py), with this project's encoder, supervision, and candidate configurations.

## Original response collection and grading

`run.py`, `retry_timeouts.py`, and `trapi.py` collect LM responses. `score.py`, `grade_mc.py`, and `grade_livebench.py` grade them; `analyze.py` summarizes raw runs. Collection requires the original service configuration and may incur API charges. Main-table reproduction uses the released measurements directly.

Offline prompt and grading checks: `python baselines/test_offline.py`.
