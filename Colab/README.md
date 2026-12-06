# EffortGraph: model and main results

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yanzhen4/cs224w_effortgraph/blob/main/Colab/EffortGraph.ipynb)

Select **Runtime → Run all**. The notebook has 14 cells, including 8 executable cells, organized around one workflow:

1. **Setup and data:** load the 613/96 split and cached Qwen features.
2. **Build and train:** inspect the PyG message-passing code and forward pass, then run the explicit 12-epoch training loop.
3. **Main results:** evaluate the trained model and reproduce all 13 main-table methods and the Oracle upper bound with four metrics.
4. **Optional graph ablation:** compare edge relations and self-only controls.
5. **Export:** download computed tables, decisions, and enabled ablation summaries.

## Running options

The default `BASELINE_MODE="checkpoints"` loads released MLP weights and trains RouteLLM on CPU. EffortGraph is trained in the visible tutorial loop and evaluated separately; the main-table runner evaluates its released checkpoint. Set `BASELINE_MODE="train"` to retrain all learned main-table methods. A GPU is recommended for that longer run.

Graph ablations are disabled by default. Enable `RUN_ABLATIONS` in the setup cell to run the optional section. Encoder and benchmark experiments are documented in the [experiment guide](../main_experiments/README.md).

Outputs are saved under `runs/colab/tutorial/`. The exported ZIP contains current results and excludes model weights. Main-table checkpoint evaluation checks the computed metrics against the report.

## Local execution

Open the notebook from the repository root with dependencies installed, or set `EFFORTGRAPH_REPO` to an existing checkout. A fresh Colab session clones the public repository and downloads prepared data. No API keys or paid model calls are required.

The workflow is validated in a local Jupyter kernel. Hosted Colab execution has not yet been tested end to end.
