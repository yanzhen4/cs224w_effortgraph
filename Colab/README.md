# EffortGraph: executable tutorial and reproduction notebook

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yanzhen4/cs224w_effortgraph/blob/main/Colab/EffortGraph_Main_Table.ipynb)

Open the notebook and select **Runtime → Run all**. Its 31 cells separate method explanations, model construction, optimization, evaluation, and analysis. The default workflow is suitable for CPU and needs no API key or paid model calls.

## Notebook walkthrough

| Section | What the reader learns | What executes |
|---|---|---|
| 1. Controls | Which experiments and training modes are enabled | Experiment switches |
| 2. Setup | Repository layout, dependencies, and prepared data | Clone, Git LFS pull, dependency installation |
| 3. Inputs | Question/category formatting and frozen embeddings | Check split IDs, shapes, and benchmark counts |
| 4. Graph construction | Nine nodes, 15 identity features, 18 directed edges | Build tensors and draw three triangles |
| 5. PyG model | Shared projections, mean propagation, and prediction head | Instantiate the real model and trace intermediate shapes |
| 6. Training | MSE, normalization, minibatches, gradients, and AdamW | Explicit 12-epoch EffortGraph training loop and loss plot |
| 7. Routing | Convert predicted quality/cost into choices | Score actual choices and inspect configuration frequencies |
| 8. Main table | Fixed, MLP, RouteLLM, and graph baselines | Compute all 13 methods and display all four metrics |
| 9. Graph ablations | Edge relations and matched self-only controls | Retrain variants and display their measured rewards |
| 10. Encoders | Effects of frozen representation pipelines | Train graph/self models for five caches and plot paired results |
| 11. Benchmark breakdown | Evaluate task subsets with common bounds | Recompute and plot four metrics across three benchmarks |
| 12. Export | Locate and interpret generated artifacts | Zip tables, actions, summaries, and figures |

## Controls and runtime

- `BASELINE_MODE="checkpoints"` loads published MLP/EffortGraph weights for the main-table runner and trains the small RouteLLM model on CPU.
- `BASELINE_MODE="train"` retrains all learned main-table methods. MLP Frozen uses 1,000 epochs per objective, followed by 50 Two-Stage fine-tuning epochs. A GPU is recommended for this substantially longer mode.
- `TRAIN_EFFORTGRAPH=True` runs the explicit tutorial training loop. Set it to false to load the published graph checkpoint in that section.
- `RUN_ABLATIONS=True` and `RUN_ENCODERS=True` enable separate analysis cells. Both default to true. Turn either off for a shorter session.

The notebook uses prepared question/outcome records and cached frozen embeddings, avoiding paid LM calls and large encoder downloads. Analysis cells train the small routing models. Each cache is checked against the shared manifest. Actual runtimes depend on the machine and asset-download speed.

## Outputs and verification

Outputs are under `runs/colab/tutorial/`: the tutorial model checkpoint, loss curve, configuration graph, per-question decisions, main-table CSV/Markdown/JSON, ablation and encoder summaries/checkpoints, benchmark plot, and a compact results ZIP. The ZIP includes enabled experiment results and excludes model weights.

Checkpoint-mode main-table evaluation fails if metrics differ from the report. Tutorial training and analysis cells show the computed differences. Reference metrics are used for comparison after evaluation. The report's selected-run provenance remains in `Report/reproducibility/run.json`.

## Local execution

Install dependencies with PyTorch available, open the notebook, and run it from the repository root. It detects that checkout automatically. Alternatively set `EFFORTGRAPH_REPO` to an existing checkout. A fresh Colab session clones the public repository. An existing checkout is left intact.

The equivalent command-line workflows are documented in [main_experiments](../main_experiments/README.md). The notebook uses the same implementation but exposes graph construction, the forward pass, and optimization as readable cells.

## Validation performed

All 18 code cells were executed in order in a local Jupyter kernel, with default training and both analysis sections enabled. The explicit training loop reproduced EffortGraph; all 52 main-table metrics, graph-ablation results, and 10 encoder/model combinations matched the report. Graphs and the results archive were inspected. Google Colab's hosted runtime has not yet been tested end to end.
