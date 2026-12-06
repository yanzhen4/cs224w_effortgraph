# EffortGraph: method and experimental settings

This guide explains the model and the settings needed to reproduce the report. See [results](README.md), the [experiment guide](../main_experiments/README.md), and the [step-by-step notebook](../Colab/EffortGraph_Main_Table.ipynb).

## Architecture

```mermaid
flowchart TD
    Q[Question text] --> E[Frozen shared Qwen encoder]
    T[Task category text] --> E
    E --> X[Concatenate two 1024-dimensional embeddings]
    X --> U[Shared linear projection: 2048 to 32]
    C[Configuration identity: 15 one-hot features] --> V[Shared linear projection: 15 to 32]
    U --> H[Add and apply SiLU: 32-dimensional node state]
    V --> H
    H --> M[PyG mean of two same-model neighbors]
    H --> Z[Concatenate own state and neighbor mean: 64 dimensions]
    M --> Z
    Z --> P[Shared linear head: quality and log-cost]
    P --> R[Choose the highest predicted weighted reward]
```

Each question has an independent nine-node configuration graph. Training updates the text projection, identity projection, and output head using measured quality and log-cost. The text encoder is frozen.

## Task and configuration nodes

Given a question and its known task category, the router chooses a language model and reasoning effort.

| Node IDs | Model | Effort levels |
|---|---|---|
| 0–2 | GPT-5-nano | low, medium, high |
| 3–5 | GPT-5-mini | low, medium, high |
| 6–8 | GPT-5 | low, medium, high |

At inference, the router receives question/category text and configuration identities. Measured answers, quality, and costs serve as supervision and evaluation data. One EffortGraph model supports all three routing objectives through different quality/cost weights.

## Data preparation and selection

The original pool contained 800 questions evaluated under all nine configurations. Outcome-based filtering retained 480 questions, split into 384 training and 96 test questions. An additional 229 training questions had complete outcomes and a quality change from below 0.5 to at least 0.5 when increasing model size at fixed effort or effort at fixed model. These questions were deduplicated against the original training set, giving 613 training questions.

Of the additional questions, 114 retained the relevant difference in a repeat measurement. Training uses the first measurements for all 229; repeats record stability without replacing labels. The test set contains 30 LiveBench, 30 MMLU-Pro, and 36 SuperGPQA questions. A separately fixed pool of 200 questions remains unused in the reported results.

All methods share the released [training IDs](../data/expanded613_split2_v1/train.jsonl), [test IDs](../data/expanded613_split2_v1/test.jsonl), [outcomes](../data/expanded613_split2_v1/scores.jsonl), and [manifest](../data/expanded613_split2_v1/manifest.json). The reported evaluation split and run were selected after observing message-passing gains; the [reproduction record](reproducibility/run.json) documents that selection.

## Text representations

[Text formatting](../common/embed.py) uses the question stem followed by labeled answer options for MMLU-Pro and SuperGPQA, and the first turn for LiveBench. Task text is a category name such as `SuperGPQA: Clinical Medicine`. Questions and categories are encoded separately with the same encoder, without answer labels, historical outcomes, or an extra retrieval instruction. Each tokenizer truncates at 256 tokens.

The final encoder is `Qwen/Qwen3-Embedding-0.6B`. With left padding, the last valid token's final-layer state is L2-normalized. Question and category each contribute 1,024 features, concatenated into a 2,048-dimensional vector. The released [Qwen cache](../runs/router/strong_encoder613_qwen_v1/embeddings.npz) contains `ids` and `x`; its 709 rows follow the manifest, with training questions first.

## Node representations and message passing

Each configuration has 15 identity features: nine configuration-ID indicators, three model-ID indicators, and three effort-ID indicators. Shared linear projections combine text and identity:

```text
u   = W_text x + b_text
v_i = W_config a_i + b_config
h_i = SiLU(u + v_i)                    # 32 dimensions
m_i = mean(h_j for same-model neighbors j)
z_i = concat(h_i, m_i)                 # 64 dimensions
[p_hat_i, c_hat_i] = W_out z_i + b_out  # 2 predictions
```

Same-model edges form three disjoint triangles. Every node receives messages from the other two effort settings of its model. Nine undirected edges become 18 directed PyG edges, with no self-loops. Questions remain separate graphs.

[`SameModelMean`](../models/effortgraph.py) uses `MessagePassing(aggr="mean", flow="source_to_target", node_dim=1)`. Hidden states have shape `[batch, 9, 32]`; `edge_index[0]` gives sources and `edge_index[1]` destinations. Aggregation is an unweighted mean with no trainable message transform. The same linear output head is applied to every node.

| Component | Shape | Trainable? |
|---|---|---|
| Text encoder | text → 1,024 | Frozen |
| Text projection | 2,048 → 32 | Yes |
| Identity projection | 15 → 32 | Yes |
| SiLU and neighbor mean | 32-dimensional states | No parameters |
| Output head | 64 → 2 | Yes |

The router has 66,210 trainable parameters, excluding Qwen. Direct-Self has 66,146; Duplicate-Self matches the full model's 66,210 parameters. Checkpoint-compatible initialization is implemented in [`reference.py`](../models/reference.py).

## Training targets and routing

Each configuration supplies a measured quality score and the natural logarithm of its dollar cost. Both channels use min–max normalization:

```text
quality_norm = (quality - quality_min) / (quality_max - quality_min)
cost_norm = (log(cost) - log_cost_min) / (log_cost_max - log_cost_min)
loss = mean((prediction - [quality_norm, cost_norm]) ** 2)
```

For the full training pool, quality ranges from 0 to 1; log-cost has lower bound −10.612764115025957 and span 10.16694174814115. During training, each minibatch's normalization bounds use the other questions in the training pool. Evaluation uses the complete training pool's bounds. [`batch_inputs`](../common/training.py) implements this procedure; it does not aggregate historical question representations.

| Objective | Quality weight α | Cost weight β |
|---|---:|---:|
| Quality-first | 1.0 | 0.0 |
| Balanced | 0.5 | 0.5 |
| Cost-first | 0.2 | 0.8 |

The router maximizes `α * predicted_quality − β * predicted_log_cost`. Ties prefer lower predicted cost, then a lower node ID. Evaluation substitutes the selected configuration's measured normalized outcomes. Composite reward is the unweighted mean of the three objectives. All benchmark subsets use the same training-derived bounds. Percentage displays equal reward × 100 and may be negative.

EffortGraph trains for 12 epochs with AdamW, learning rate 0.001, weight decay 0.01, batch size 32, and MSE. Reproduction uses fixed settings in [`config.json`](../main_experiments/config.json), single-threaded CPU execution, float32 parameters, and float64 normalization bounds. The model initialization order matches the released checkpoint.

## Baselines

- **Fixed configurations:** each of the nine strategies always selects its corresponding model/effort pair.
- **MLP Frozen:** freezes `sentence-transformers/all-MiniLM-L6-v2` and trains a separate classification router for each objective.
- **MLP Two-Stage:** jointly fine-tunes MiniLM and the routing head from the corresponding Frozen checkpoint.
- **RouteLLM:** uses matrix factorization to learn pairwise quality preferences from frozen Qwen question embeddings, then routes between GPT-5-nano low and GPT-5 high.

The MLP encodes question and task into 384-dimensional mean-pooled, L2-normalized vectors. Each passes through an independent `384 → 32 → 32` ReLU network. Model and effort embeddings each have 32 dimensions. The concatenated 128 features pass through a `128 → 32 → 1` head to score each configuration. Frozen training uses a one-hot best-reward configuration label, binary cross-entropy with logits, Adam at 0.001, batch size 32, and 1,000 epochs. Label ties prefer lower measured cost, then node ID.

Two-Stage uses 50 epochs of AdamW with encoder learning rate 0.00002, head learning rate 0.0001, weight decay 0.01, effective batch size 32, microbatch size 8, and gradient clipping at 1.0. Both MLP variants use the final epoch. The original Two-Stage training used Apple MPS; CPU and CUDA are also supported.

RouteLLM follows the [official MF architecture](https://github.com/lm-sys/RouteLLM/blob/main/routellm/routers/matrix_factorization/model.py), using this project's encoder, benchmark supervision, and candidate configurations. It trains on 490 questions and uses 123 held-out training-pool questions to select the epoch and objective-specific thresholds. Equal quality scores receive a neutral preference target of 0.5. Model and thresholds are saved before test evaluation. See [`baselines/`](../baselines/README.md) for commands.

MLP and EffortGraph differ in both encoder and objective. The graph ablations below provide the matched comparison for message passing.

## Graph ablations

| Variant | Change |
|---|---|
| Same-model | Final graph; two neighbors per node |
| Same-effort | Connect equal effort levels across models; two neighbors per node |
| Both relations | Union of both edge types; four neighbors per node |
| Random-Graph | Three fixed node permutations preserving topology and degree |
| Direct-Self | Predict directly from the node's own 32-dimensional state |
| Duplicate-Self | Replace `[h_i, m_i]` with `[h_i, h_i]`, preserving the 64-dimensional head and parameter count |

The random-graph result averages three fixed connectivity choices with the same training initialization. Per-variant epochs are fixed in the configuration. Run `python main_experiments/run_analysis.py --experiment ablations`.

## Encoder comparisons

| Encoder | Hugging Face model | Dimensions per text | Pooling |
|---|---|---:|---|
| MiniLM | sentence-transformers/all-MiniLM-L6-v2 | 384 | Masked mean + L2 |
| Qwen | Qwen/Qwen3-Embedding-0.6B | 1,024 | Last valid token + L2 |
| BERT | google-bert/bert-base-uncased | 768 | Masked mean + L2 |
| RoBERTa | FacebookAI/roberta-base | 768 | Masked mean + L2 |
| DistilBERT | distilbert/distilbert-base-uncased | 768 | Masked mean + L2 |

All encoders remain frozen and receive the same raw question/category text. Mean pooling includes unmasked special tokens. Each tokenizer applies a 256-token limit. The concatenated input sizes are 768 for MiniLM, 2,048 for Qwen, and 1,536 for the BERT family, with graph-router parameter counts of 25,250, 66,210, and 49,826 respectively.

Each encoding pipeline is evaluated with graph and Direct-Self models. The comparison covers pretrained representations, pooling, tokenization, and input-projection size together. Encoder experiments use the dense mean-aggregation reference; the final Qwen graph model has been reproduced with equivalent PyG propagation. Run `python main_experiments/run_analysis.py --experiment encoders`.

## Reproduction entry points

The [root README](../README.md) covers installation. The [experiment guide](../main_experiments/README.md) documents main-table evaluation, retraining, ablations, and encoder comparisons. The [notebook](../Colab/EffortGraph_Main_Table.ipynb) demonstrates data loading, graph construction, intermediate representations, optimization, and evaluation in separate cells. Models are in `models/`, baselines in `baselines/`, entry points in `main_experiments/`, and shared utilities in `common/`.
