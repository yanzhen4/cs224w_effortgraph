# 数据扩充第一轮：1,000 道新题

目标：增加“小模型答错、大模型答对”和“提高 effort 后才答对”的题，同时保留一部分简单题。结果与统计见 [评测报告](../../reports/data_expansion_report.md)，任务说明见 [交接文档](../../reports/data_expansion_handoff.md)。

## 流程

1. **抽样**（`expand.py sample`）：从 `combined_1800.jsonl` 去掉已评测的 v2 800 题（按 ID 和内容），再去掉候选内部的内容重复题。三个数据集各取约 333 道，数据集内按题组可选题数分配，组内按来源 / 难度 / 子任务分层轮转取题，seed=224。200 道参考测试题在任何调用之前固定。
2. **初筛**：全部 1,000 题跑 gpt-5-nano low 和 gpt-5 high（`screen_jobs.jsonl`）。
3. **选题**（`expand.py select`）：补齐九配置的题 = 全部 200 道参考测试题 + 初筛差异的训练候选 + 约 200 道对照题（其余训练候选按题组、再按初筛结果分层抽取）。对照题在补齐开始时按首版规则（gpt-5 high 比 nano low 高 ≥ 0.5 分）抽取，之后保持不变；首版规则只在 LiveBench 部分给分的题上与现定义不同，差别见下方“首版规则”。
4. **补齐**：上述题目补齐其余 7 个配置，初筛结果直接复用。
5. **复测**（`expand.py retest`）：差异训练池中每道题的关键配置对各复测一次（`retest_jobs.jsonl`）。
6. **汇总**（`expand.py finalize`）：每题标记、复测结果和 gold label。

整个流程由 `run_pipeline.sh` 在一个后台进程里依次执行，可断点续跑（`START_AT=<阶段号>`）。模型版本、提示词、输出上限（64k token）和评分方式与 v2 800 题相同（`baseline/`）。

## 定义

- **答对**：得分 ≥ 0.5。**nano low 可解**：nano low 答对。
- **初筛差异**：nano low 答错、gpt-5 high 答对。
- **模型升级有效**：同一 effort 下较小模型答错、更大的模型答对；**effort 升级有效**：同一模型下较低 effort 答错、更高 effort 答对。
- **关键配置对**：符合条件的配置对中目标配置最便宜的一对（按 v2 实验每题平均花费排序），源配置取离目标最近、仍然答错的那个。
- **差异训练池**：有完整九配置、且模型或 effort 升级有效的训练候选；复测仍是源配置答错、目标配置答对记为稳定。
- **首版规则**：第一版实现用“高 ≥ 0.5 分”判断提升，与“答错 → 答对”只在 LiveBench 部分给分的题上不同。改用现定义后：首版漏掉的 5 道初筛差异题已补齐九配置；nano low 恰好 0.5 分的 3 道（`train_round1_gap`）不再算差异，结果保留；对照题沿用首版抽取的 200 道，其中 3 道按现定义计入初筛差异；关键配置对按现定义重选，新增的配置已补测，不再使用的复测结果仍保留。
- **Gold label**：沿用 `data/sampled_v4_balance/split_fixed.py` 的收益定义；归一化参数只用有完整九配置的训练候选的首次作答计算，复测不参与。

## 文件

| 文件 | 内容 |
|---|---|
| `all.jsonl` | 1,000 道新题；`pool` 为 `train`（训练候选）或 `test`（参考测试），`stratum` 为分层，`record` 为原始题目 |
| `manifest.json` | 来源与哈希、去重明细（被删题及其重复对象）、各题组的配额和分层 |
| `order/` | 各题组去重后的完整分层顺序，后续扩充可接着往后取 |
| `test_ids.txt` | 200 道参考测试题（固定） |
| `screen_jobs.jsonl` | 初筛调用清单 |
| `completion.json`、`complete_ids.txt` | 补齐九配置的题及原因（test / train_screen_gap / train_control / train_round1_gap） |
| `retest_jobs.jsonl` | 复测调用清单 |
| `question_flags.jsonl` | 每题：初筛得分、是否有完整九配置、九配置得分、各项标记、关键配置对及复测结果 |
| `labels.json` | 归一化参数，三个设置下训练候选与参考测试的 gold label 及分布 |
| `test_offline.py` | 离线检查：提示词构造、各评分器在全部新题上可运行 |

原始回答与评分：`runs/expand1000/`（初筛 + 补齐，`responses.jsonl` 含原始回答、token 和状态，`scores.jsonl` 含连续分数、花费和截断标记），复测单独保存在 `runs/expand1000_retest/`。

## 复现

```bash
python data/expansion_1000/expand.py sample      # 重新生成 all.jsonl，结果与提交版本一致
python data/expansion_1000/test_offline.py
setsid nohup data/expansion_1000/run_pipeline.sh > runs/expand1000_pipeline.log 2>&1 < /dev/null &
```
