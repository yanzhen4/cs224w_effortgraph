# 给队友 Agent：扩充能区分模型和 effort 的评测数据

## 目标

为 EffortGraph 补充两类题：**小模型答错、大模型答对**，以及**同一模型 low 答错、提高 effort 后答对**。同时保留简单题，让 router 学习什么时候省钱、什么时候升级。

交付重点是题目、模型回答、评分和成本矩阵。本轮由我们负责训练 Frozen、Two-Stage、Joint，你负责扩充评测数据。

仓库：https://github.com/yanzhen4/cs224w_effortgraph

## 现有数据与代码

| 路径 | 内容 |
|---|---|
| `data/combined_v2_800.jsonl` | 已评测的 800 题 |
| `runs/full/responses.jsonl`、`runs/full/scores.jsonl` | 800 题 × 9 配置的回答与评分 |
| `data/combined_1800.jsonl` | 最初采样的 1,800 题 |
| `data/raw/` | 三个 dataset 的完整原始数据 |
| `data/sampled_v4_balance/fixed_380_100/` | 当前实验：380 训练、100 测试 |
| `baseline/run.py`、`baseline/prompts.py` | 模型调用与提示词 |
| `baseline/score.py`、`baseline/grade_*.py` | 成本计算与评分 |

先拉取最新 `main`，执行 `git lfs pull`，在 `data-expansion` 分支工作。保留现有实验文件，新增结果使用独立目录。

1,800 题与已评测的 800 题按 `sample_id` 重合 **195 道**，剩余 **1,605 道**：LiveBench 454、SuperGPQA 571、MMLU-Pro 580。这两个题库存在领域差异，不能直接用 1,800−800 计算未评测题数。

## 执行步骤

### 1. 准备首批 1,000 道候选题

- 从上述 1,605 道开始，按 ID 和规范化题目内容去重，排除已评测 800 题及其重复版本。保留答案、选项和评分所需原始字段。
- 按 dataset、task group 分层，seed=224；dataset 比例尽量接近当前 250:300:250。优先延续已有领域，新增领域单独记录。
- 适当提高 SuperGPQA hard 和 LiveBench 数学、推理、代码题的占比；用实测模型差异决定最终保留。候选不足时从 `data/raw/` 补充。
- 调用前固定候选清单。从中预留约 200 道分层随机样本作为参考测试池，余下约 800 道用于训练候选筛选。参考测试池按模型作答结果保留全部题目。
- 记录候选抽样分布。参考测试池代表本次候选分布；若候选偏向难题，报告中明确这一点。

### 2. 两端初筛

对候选题先运行 **GPT-5-nano low** 和 **GPT-5 high**，共约 2,000 次调用。先跑 100 题验证调用、评分与成本，再继续余下批次。

沿用现有 GPT-5 系列 `2025-08-07` 部署、提示词、64,000 output-token 上限及评分流程。记录实际 deployment；若该版本不可用，明确记录替代版本。

重点标记 nano low 未完全答对、GPT-5 high 完全答对的题。LiveBench 保留连续分数，并另记两者的 score gap，完整答对定义为官方得分 1。

### 3. 补齐九种配置

完整配置为 **{gpt-5-nano, gpt-5-mini, gpt-5} × {low, medium, high}**。

- 对初筛中有能力差异的训练候选题补齐其余七个配置。
- 从其余训练候选题中再按 dataset / task group 随机抽约 200 道，补齐九个配置。覆盖 mini 和提高 effort 能解决的题，以及中间配置优于 GPT-5 high 的情况。
- 参考测试池补齐全部九个配置，保留完整矩阵。
- 复用已完成的调用，每条配置使用稳定键去重。部分配置的结果也保留，用于后续补测。

### 4. 分类与复测

完整评测后保存以下布尔标记，允许一题同时满足多个条件：

| 标记 | 定义 |
|---|---|
| `nano_low_solved` | nano low 得分为 1 |
| `model_gap` | 在相同 effort 下，较小模型得分 <1、较大模型得分为 1 |
| `effort_gap` | 同一模型 low 得分 <1，medium 或 high 得分为 1 |
| `nano_exhausted` | nano 三个 effort 都未完全答对，但 mini 或 GPT-5 至少一个配置完全答对 |
| `all_unsolved` | 九个配置均未完全答对 |

同时记录每个差异对应的具体配置和分数；部分得分题额外保存连续 score gap。

对准备纳入差异训练池的题，将支持该分类的一对配置各独立复测一次。保留每次回答、分数和成本，并标记差异是否重复出现。主矩阵固定使用首次有效回答，复测单独保存，避免挑选最好的一次。

初步希望训练候选池约为简单题 30%、模型差异题 40%、effort 差异题 30%。这是目标比例：先报告实际产出及类别交集，再确定最终抽样；交付全部完整矩阵，保留后续调整空间。

## 运行与评分

沿用仓库中的 TRAPI 配置、限流与断点续跑流程。先汇报预计调用量和费用，再按批次记录实际开销。

候选文件须兼容 `baseline/run.py`：包含 `sample_id`、`dataset`、`task_group`、`rank`、`record`。保留已有 ID；新增 `rank` 只用于稳定排序。

初筛示例，在项目根目录执行：

```bash
python baseline/run.py --run expansion_screen --set data/expansion/candidates.jsonl --models gpt-5-nano --efforts low
python baseline/run.py --run expansion_screen --set data/expansion/candidates.jsonl --models gpt-5 --efforts high
python baseline/score.py --run expansion_screen --set data/expansion/candidates.jsonl
```

完整评测阶段调用同一 run 目录，使用选出的题目子集运行全部模型和 effort，复用现有去重逻辑。评分时传入包含该 run 全部题目的候选文件。复测使用独立 run 目录，否则现有逻辑会跳过已完成配置。

MMLU-Pro / SuperGPQA 沿用选择题评分，LiveBench 沿用各任务官方 grader。调用失败、评分失败分别记录并重试；评分失败保留缺失状态。保留截断标记；用于能力差异分类的回答需完成生成和有效评分。

## 交付文件

```text
data/expansion/
  candidates.jsonl          # 首批候选题，含候选池/参考测试池标记
  complete_questions.jsonl  # 已有九配置有效评分的题目
  question_tags.jsonl       # 差异类型、配置对、score gap、复测结果
  manifest.json            # 来源、去重、seed、领域分布、题目 ID、校验值
  prepare.py               # 可复现候选抽样和池划分
  select.py                # 可复现分类与完整矩阵检查
runs/expansion_screen/
  responses.jsonl
  scores.jsonl
  run.json
runs/expansion_repeat/      # 独立复测记录
reports/data_expansion.md  # 数量、差异比例、质量、成本和下一步建议
```

`responses.jsonl`、`scores.jsonl` 沿用现有字段，保留原始回答、model、effort、deployment、response ID、score、token usage、cost、latency 和截断状态。评分文件可通过 response ID 关联部署版本和原始回答。

报告至少给出：

1. 候选数、完成两端初筛数、完成九配置数、复测数、总成本。
2. 每个 dataset / task group 的模型差异、effort 差异及复测稳定率。
3. 九个固定配置的平均得分和成本，以及最高得分优先、同分取最低成本的 oracle。
4. 三个目标设置下的 gold-label 分布：quality=(1,0)、balanced=(0.5,0.5)、cost=(0.2,0.8)。沿用 `router/data.py` 的 reward；归一化参数只从训练候选池计算，记录参数和题目范围，应用于参考测试池。
5. 新训练候选池和参考测试池的题目数量、领域分布、重合检查结果。

提交代码、清单、评分和简洁报告到分支并创建 PR。JSONL 沿用 Git LFS；凭据保留在本地配置中。首批完成后，根据实际差异题产出再决定下一批规模。
