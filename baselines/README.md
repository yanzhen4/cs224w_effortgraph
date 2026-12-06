# Baseline 代码与复现

所有 baseline 使用与 EffortGraph 相同的 96 道测试题，结果由共享主表评价器计算。

| Baseline | 文件 | 方法 |
|---|---|---|
| 九个固定 LM 配置 | `fixed.py`；原始评分工具为 `run.py`、`score.py` | 每题始终选择同一 model/effort 配置 |
| MLP Frozen | `mlp.py`、`train_mlp.py` | 冻结 MiniLM，针对三个目标分别学习配置分类器 |
| MLP Two-Stage | `mlp_encoder.py`、`train_mlp.py` | 从 Frozen checkpoint 开始，联合微调编码器与分类器 |
| RouteLLM | `routellm.py` | 矩阵分解学习配置质量偏好，在 GPT-5-nano low 和 GPT-5 high 之间路由 |

## 运行

在仓库根目录安装依赖、拉取 Git LFS 数据后：

```bash
# 完整主表，包括所有 baseline 与 EffortGraph
python main_experiments/run_main_table.py --mode checkpoints

# 训练 MLP Frozen 与 Two-Stage
python baselines/train_mlp.py --device cuda --output runs/reproduction/mlp

# 单独训练并评估 RouteLLM（CPU）
python baselines/routellm.py --output runs/reproduction/routellm
```

MLP 命令支持 `--device cpu` 或 `--device mps`。其输出按三个目标保存 Frozen 与 Two-Stage checkpoint、逐题选择和 reward。

RouteLLM 使用冻结的 Qwen 问题 embedding，以各配置的实际质量比较作为偏好标签。613 道训练题内部划分为 490 道拟合题与 123 道验证题，后者用于选择轮数与三个目标的路由阈值。保存模型及阈值后才评估测试题。结构依据 [官方 RouteLLM MF 实现](https://github.com/lm-sys/RouteLLM/blob/main/routellm/routers/matrix_factorization/model.py)，编码器、监督数据与强弱配置采用本项目设置。

## 原始 LM 数据采集和评分

`run.py`、`retry_timeouts.py`、`trapi.py` 用于收集模型回答；`score.py`、`grade_mc.py`、`grade_livebench.py` 用于评分；`analyze.py` 汇总原始运行。它们需要原项目的模型服务配置，可能产生 API 费用。复现主表直接读取已发布评分，不运行数据采集。

离线检查：`python baselines/test_offline.py`。
