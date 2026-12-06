# EffortGraph experimental results

This report covers the main comparison, graph ablations, benchmark breakdown, and frozen-encoder comparisons. See the [method](METHOD.md) for model equations and settings, and the [Colab guide](../Colab/README.md) for a step-by-step executable tutorial.

## Evaluation setting

The training pool contains 613 questions: 384 original training questions and 229 additional questions with configuration-dependent outcomes. The test set contains 96 questions: 30 LiveBench, 30 MMLU-Pro, and 36 SuperGPQA. An additional fixed pool of 200 questions remains unused here.

The tables present one selected run; [selection and configuration](reproducibility/run.json) are recorded for reproducibility. EffortGraph uses frozen Qwen embeddings and PyG; MLP baselines use MiniLM. Quality-first, Balanced, and Cost-first reward quality and penalize normalized log-cost with weights `(1,0)`, `(0.5,0.5)`, and `(0.2,0.8)`. Normalization uses training data only. Composite reward averages the three objectives. Higher is better; percentages equal reward × 100.

## Table 1: Main comparison

| Method | Quality-first | Balanced | Cost-first | Composite |
|---|---:|---:|---:|---:|
| gpt-5-nano low | 43.3% | 10.2% | -9.7% | 14.6% |
| gpt-5-nano medium | 59.2% | 11.6% | -17.0% | 17.9% |
| gpt-5-nano high | 65.8% | 10.7% | -22.4% | 18.0% |
| gpt-5-mini low | 68.1% | 15.4% | -16.2% | 22.5% |
| gpt-5-mini medium | 70.8% | 13.4% | -21.1% | 21.0% |
| gpt-5-mini high | 75.0% | 11.2% | -27.1% | 19.7% |
| gpt-5 low | 74.1% | 9.6% | -29.0% | 18.2% |
| gpt-5 medium | 77.3% | 7.8% | -33.9% | 17.1% |
| gpt-5 high | 79.1% | 5.1% | -39.3% | 15.0% |
| MLP Frozen | 58.4% | 11.3% | -14.6% | 18.3% |
| MLP Two-Stage | 60.5% | 11.1% | -13.8% | 19.2% |
| RouteLLM | 79.1% | 10.5% | -9.7% | 26.7% |
| EffortGraph | 79.1% | 15.2% | -9.7% | 28.2% |
| Oracle | 91.8% | 29.4% | -6.4% | 38.3% |

Oracle selects the highest measured reward among the nine configurations for each test question and objective. It is a hindsight upper bound; its composite averages the three objective-specific maxima.

RouteLLM learns quality preferences from frozen Qwen question embeddings and selects GPT-5-nano low or GPT-5 high. Its 490/123 internal training/validation partition selects the model and thresholds. Under Balanced, it selects the stronger configuration on 30 test questions and the weaker configuration on 66. See [baseline details](METHOD.md#baselines).

## Table 2: Graph ablations

All variants use the same Qwen features, question split, and training initialization.

| Variant | Composite reward |
|---|---:|
| EffortGraph: same-model neighbors | 0.28211 |
| Same-effort neighbors | 0.26402 |
| Both relations | 0.27620 |
| Random-Graph: mean of three fixed graphs | 0.27835 |
| Direct-Self: 32 → 2 | 0.26905 |
| Duplicate-Self: 64 → 2 | 0.27819 |

Random graphs preserve topology and node degree through fixed node permutations. Duplicate-Self repeats the own-node state to match EffortGraph's head size and parameter count. The matched controls show a smaller graph gain than the comparison with Direct-Self alone.

## Figure 3: Performance across benchmarks

Four panels show Quality-first, Balanced, Cost-first, and Composite. Each benchmark compares the smallest configuration, largest configuration, MLP Two-Stage, and EffortGraph.

![Four routing objectives on three benchmarks](figures/benchmarks.png)

[Vector PDF](figures/benchmarks.pdf) · [Vector SVG](figures/benchmarks.svg)

## Encoder comparisons

Each frozen encoder is evaluated with graph and Direct-Self models on the shared 613/96 split.

| Encoder | Graph | Direct-Self | Relative gain |
|---|---:|---:|---:|
| MiniLM-L6-v2 | 0.28133 | 0.26946 | +4.40% |
| BERT-base | 0.27473 | 0.27523 | -0.18% |
| RoBERTa-base | 0.28132 | 0.27870 | +0.94% |
| DistilBERT-base | 0.28307 | 0.27675 | +2.28% |
| Qwen3-Embedding-0.6B | 0.28211 | 0.26905 | +4.86% |

Relative gain is `(Graph / Direct-Self − 1) × 100%`, computed before rounding. Qwen has the largest relative gain; DistilBERT has the highest composite reward. Encoders differ in pretraining, pooling, and projection size, so this comparison measures complete encoding pipelines.

## Data and figure generation

- [Full-precision main, ablation, and benchmark results](data/results.json).
- [Full-precision encoder results](data/encoder_results.json).
- [Checkpoint download and loading](reproducibility/CHECKPOINTS.md).
- `figures/`: PNG, PDF, and SVG exports.
- `scripts/plot_benchmarks.py`: regenerates the four-panel benchmark figure from report data.

```bash
python Report/scripts/plot_benchmarks.py
```

The final PyG model was retrained and matched the reference predictions and choices. Main-table evaluation, graph ablations, and all encoder/model combinations were checked after reorganizing the experiment entry points. The notebook exposes these computations and their differences from the report.
