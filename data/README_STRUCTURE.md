# Data directory

| Path | Contents |
|---|---|
| `expanded613_split2_v1/` | The prepared 613 training and 96 test questions, nine-configuration outcomes, MiniLM embeddings, and manifest |
| `combined_v2_800.jsonl` | The original 800-question evaluation pool, retained for response-collection tools and provenance |
| `raw/` | Public LiveBench, MMLU-Pro, and SuperGPQA data, download utilities, and source records |
| `README_STATISTICS.md` | Current training/test counts |

The notebook and main-table scripts load `expanded613_split2_v1/` directly. Qwen features are in `runs/router/strong_encoder613_qwen_v1/embeddings.npz`. Reproduction requires no resampling or paid model calls. Original response and scoring records are in `runs/full/`.

See the [method](../Report/METHOD.md) for selection and processing, and the [notebook guide](../Colab/README.md) for execution.
