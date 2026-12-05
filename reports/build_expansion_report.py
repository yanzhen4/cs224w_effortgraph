"""Build reports/data_expansion_report.md from the expansion run (data/expansion_1000, runs/expand1000*).

    python reports/build_expansion_report.py
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'baseline'))
from run import EFFORTS, MODELS  # noqa: E402
from score import cost  # noqa: E402

OUT = ROOT / 'data/expansion_1000'
RUNS = ROOT / 'runs'
REPORT = ROOT / 'reports/data_expansion_report.md'
RUN, RETEST_RUN = 'expand1000', 'expand1000_retest'
DATASETS = [('livebench', 'LiveBench'), ('supergpqa', 'SuperGPQA'), ('mmlu_pro', 'MMLU-Pro')]
CONFIGS = [(m, e) for m in MODELS for e in EFFORTS]
SCREEN = [('gpt-5-nano', 'low'), ('gpt-5', 'high')]
SHORT = {'gpt-5-nano': 'nano', 'gpt-5-mini': 'mini', 'gpt-5': 'gpt-5'}
SETTING_NAMES = {'quality': '质量优先 (1, 0)', 'balanced': '均衡 (0.5, 0.5)', 'cost': '省钱优先 (0.2, 0.8)'}


def read_jsonl(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


def cfg(c):
    return f'{SHORT[c[0]]} {c[1]}'


def money(x):
    return f'${x:,.2f}' if x >= 1 else f'${x:.4f}'


def table(header, rows, align=None):
    align = align or ['---'] + ['---:'] * (len(header) - 1)
    lines = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(align) + ' |']
    lines += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return '\n'.join(lines)


def pct(n, d):
    return f'{n} ({100 * n / d:.1f}%)' if d else '0'


def failures(run):
    """Calls that failed at least once in a pass, and how many of them never got an answer."""
    answered = {(r['sample_id'], r['model'], r['effort']) for r in read_jsonl(RUNS / run / 'responses.jsonl')}
    failed = {(f['sample_id'], f['model'], f['effort']) for p in sorted((RUNS / run).glob('failures*.jsonl'))
              for f in read_jsonl(p)}
    return len(failed), len(failed - answered)


def main():
    rows = {r['sample_id']: r for r in read_jsonl(OUT / 'all.jsonl')}
    manifest = json.loads((OUT / 'manifest.json').read_text())
    completion = json.loads((OUT / 'completion.json').read_text())
    labels = json.loads((OUT / 'labels.json').read_text())
    flags = {f['sample_id']: f for f in read_jsonl(OUT / 'question_flags.jsonl')}
    main_scores = read_jsonl(RUNS / RUN / 'scores.jsonl')
    retest_scores = read_jsonl(RUNS / RETEST_RUN / 'scores.jsonl')
    by_key = {(s['sample_id'], s['model'], s['effort']): s for s in main_scores}

    full9 = [i for i, f in flags.items() if f['full9']]
    test9 = [i for i in full9 if flags[i]['pool'] == 'test']
    train9 = [i for i in full9 if flags[i]['pool'] == 'train']
    diff_pool = [i for i, f in flags.items() if f.get('difference_pool')]
    screen_calls = [s for s in main_scores if (s['model'], s['effort']) in SCREEN]
    completion_calls = [s for s in main_scores if (s['model'], s['effort']) not in SCREEN]
    amps = {run: read_jsonl(RUNS / run / 'amps_equiv_calls.jsonl') for run in (RUN, RETEST_RUN)}
    amps_cost = sum(cost('gpt-5-mini', c['usage']) for calls in amps.values() for c in calls)
    total = sum(s['cost_usd'] for s in main_scores + retest_scores) + amps_cost
    c = completion['counts']
    # Screen-gap questions that the first rule (gain >= 0.5) had already selected or drawn as controls.
    first_gap_kept = sum(rows[i]['pool'] == 'train' and by_key[i, *SCREEN[1]]['score'] - by_key[i, *SCREEN[0]]['score']
                         >= 0.5 for i in completion['train_screen_gap'])
    first_gap_kept += c['control_drawn'] - c['train_control']
    jobs = {(j['sample_id'], j['model'], j['effort']) for j in read_jsonl(OUT / 'retest_jobs.jsonl')}
    unused_retests = sum((s['sample_id'], s['model'], s['effort']) not in jobs for s in retest_scores)
    out = []
    w = out.append

    w('# EffortGraph 数据扩充：新增 1,000 题的评测结果\n')
    w(f"新增 {len(rows):,} 道题先用 nano low 和 gpt-5 high 初筛，再对 {len(full9)} 道题补齐九个配置，"
      f"对差异训练池里的题复测关键配置对。共 {len(main_scores) + len(retest_scores):,} 次作答调用"
      f"（另有 {sum(map(len, amps.values()))} 次 AMPS 等价判断），按标价合计 {money(total)}。\n")

    w('## 要点\n')
    gap_train = len(completion['train_screen_gap'])
    stable = sum(flags[i].get('difference_stable', False) for i in diff_pool)
    w(f"- **初筛差异题**：800 道训练候选里 {pct(gap_train, 800)} 是 nano low 答错、gpt-5 high 答对；"
      f"200 道参考测试题里 {pct(sum(flags[i]['screen_gap'] for i in rows if rows[i]['pool'] == 'test'), 200)}。")
    w(f"- **完整九配置**：{len(full9)} 道（参考测试 {len(test9)}，训练候选 {len(train9)}：初筛差异 {gap_train}、"
      f"对照 {c['train_control']}、首版规则多补 {c['train_round1_gap']} 道）。"
      f"其余 {c['screen_only']} 道训练候选只有初筛的两个配置。")
    w(f"- **差异训练池**：{len(diff_pool)} 道训练候选在九配置中出现换更大模型或提高 effort 后从答错变答对；"
      f"复测后至少一个关键配置对仍是答错变答对的 {pct(stable, len(diff_pool))}。")
    w(f"- **总费用**：初筛 {money(sum(s['cost_usd'] for s in screen_calls))}，补齐 "
      f"{money(sum(s['cost_usd'] for s in completion_calls))}，复测 {money(sum(s['cost_usd'] for s in retest_scores))}，"
      f"AMPS 等价判断 {money(amps_cost)}。\n")

    w('## 定义\n')
    w('- 得分在 0 到 1 之间。**答对**：得分 ≥ 0.5（选择题即答对；LiveBench 部分给分的任务至少拿一半）。'
      '**nano low 可解**：nano low 答对。')
    w('- **初筛差异**：nano low 答错、gpt-5 high 答对。')
    w('- **模型升级有效**：同一 effort 下，较小模型答错、更大的模型答对。**effort 升级有效**：同一模型下，'
      '较低 effort 答错、更高 effort 答对。')
    w('- **关键配置对**：符合条件的配置对里，取目标配置最便宜的一对（按 800 题旧实验里每题平均花费排序），'
      '再取离目标最近、仍然答错的源配置。')
    w('- **差异训练池**：有完整九配置、且模型或 effort 升级有效的训练候选。对每道题的关键配置对（模型、effort 各一对，'
      '重复的配置只测一次）各复测一次；复测仍是源配置答错、目标配置答对记为**稳定**。复测结果单独保存，不参与 gold label。')
    w('- **Gold label**：沿用现有收益 r = α·p − β·c，p、log c 做 min-max 归一化，参数只用有完整九配置的训练候选的'
      '首次作答计算；平局取更便宜的回答。\n')

    w('## 抽样\n')
    k = manifest['counts']
    w(f"候选来自 1,800 题合并集：去掉已评测的 800 题（按 ID）后剩 {k['after_id_dedup']:,} 道，再去掉内容重复的 "
      f"{k['after_id_dedup'] - k['after_content_dedup']} 道（题干字符 8-gram Jaccard ≥ 0.9，选择题跨 MMLU-Pro / "
      f"SuperGPQA 比较），剩 {k['after_content_dedup']:,} 道。三个数据集各取约三分之一，数据集内按各题组可选题数分配，"
      f"组内按来源 / 难度 / 子任务分层轮转取题。200 道参考测试题在任何调用之前固定，每组按比例在分层顺序中等距选取。\n")
    group_rows = []
    for g in sorted(manifest['groups']):
        ids = [i for i in rows if rows[i]['task_group'] == g]
        info = manifest['groups'][g]
        group_rows.append([g, info['pool_after_dedup'], info['selected'], info['test'],
                           sum(flags[i]['screen_gap'] for i in ids if flags[i]['pool'] == 'train'),
                           sum(flags[i]['full9'] for i in ids), sum(bool(flags[i].get('model_upgrade')) for i in ids),
                           sum(bool(flags[i].get('effort_upgrade')) for i in ids),
                           sum(bool(flags[i].get('difference_pool')) for i in ids),
                           sum(bool(flags[i].get('difference_stable')) for i in ids)])
    totals = ['**合计**'] + [sum(r[j] for r in group_rows) for j in range(1, 10)]
    w(table(['题组', '去重后可选', '抽取', '参考测试', '训练初筛差异', '完整九配置', '模型升级有效', 'effort 升级有效',
             '差异训练池', '复测稳定'], group_rows + [totals]))
    w('\n“模型升级有效”“effort 升级有效”只在有完整九配置的题上判断（含参考测试题）；差异训练池和复测只含训练候选。\n')

    w('## 实际评测题数\n')
    trunc = sum(s['truncated'] for s in main_scores + retest_scores)
    fail_main, lost_main = failures(RUN)
    fail_re, lost_re = failures(RETEST_RUN)
    w(table(['阶段', '题数', '调用', '截断（未完成）', '花费'], [
        ['初筛：nano low + gpt-5 high', len(rows), len(screen_calls), sum(s['truncated'] for s in screen_calls),
         money(sum(s['cost_usd'] for s in screen_calls))],
        ['补齐其余 7 个配置', len(full9), len(completion_calls), sum(s['truncated'] for s in completion_calls),
         money(sum(s['cost_usd'] for s in completion_calls))],
        ['复测关键配置对', len({s['sample_id'] for s in retest_scores}), len(retest_scores),
         sum(s['truncated'] for s in retest_scores), money(sum(s['cost_usd'] for s in retest_scores))],
        ['AMPS 等价判断（gpt-5-mini）', '—', sum(map(len, amps.values())), '—', money(amps_cost)],
        ['**合计**', '', len(main_scores) + len(retest_scores) + sum(map(len, amps.values())), trunc, money(total)]],
        ['---', '---:', '---:', '---:', '---:']))
    w(f"\n- 完整九配置的组成：参考测试 {c['test']}，训练初筛差异 {gap_train}，训练对照 {c['train_control']}"
      f"（从其余训练候选中按题组、再按初筛结果分层抽取），以及首版规则多补的 {c['train_round1_gap']} 道。"
      f"首版选题规则是 gpt-5 high 比 nano low 高 ≥ 0.5 分，与“nano low 答错、gpt-5 high 答对”只在 LiveBench "
      f"部分给分的题上不同：按首版规则漏掉的 {c['train_screen_gap'] - first_gap_kept} 道已补齐；"
      f"nano low 恰好 0.5 分的 {c['train_round1_gap']} 道按现定义不算差异，结果保留。"
      f"对照题沿用首版抽取的 {c['control_drawn']} 道，其中 {c['control_drawn'] - c['train_control']} 道按现定义"
      f"属于初筛差异，计入差异题。")
    if unused_retests:
        left = len({s['sample_id'] for s in retest_scores} - set(diff_pool))
        w(f"- 复测共 {len(retest_scores)} 次调用、{len({s['sample_id'] for s in retest_scores})} 道题，其中 "
          f"{unused_retests} 次是首版规则下的关键配置对，现定义下不再使用（含 {left} 道现已不在差异训练池的题；"
          f"结果仍保留在复测目录中）。")
    w(f"- 调用失败后在后续轮次重试：主实验 {fail_main} 次调用曾失败，最终仍缺 {lost_main} 次；复测 {fail_re} 次曾失败，"
      f"最终仍缺 {lost_re} 次。截断的回答保留，按官方规则计分（通常为 0）。\n")

    w('## 初筛结果（全部 1,000 题）\n')
    srows = []
    for d, dn in DATASETS + [(None, '全部')]:
        ids = [i for i in rows if d is None or rows[i]['dataset'] == d]
        lo = [by_key[i, *SCREEN[0]]['score'] for i in ids]
        hi = [by_key[i, *SCREEN[1]]['score'] for i in ids]
        cells = collections.Counter((a >= 0.5, b >= 0.5) for a, b in zip(lo, hi))
        srows.append([dn, len(ids), f'{sum(lo) / len(ids):.3f}', f'{sum(hi) / len(ids):.3f}',
                      pct(cells[False, True], len(ids)), cells[True, True], cells[False, False],
                      cells[True, False]])
    w(table(['数据集', '题数', 'nano low 得分', 'gpt-5 high 得分', '初筛差异', '两者都对', '两者都错', '只有 nano low 对'],
            srows))
    w('')

    w('## 九配置表现\n')
    w('参考测试题是随机分层样本，下表反映新题的总体情况；训练候选中补齐的题偏向差异题，单列。\n')
    for title, ids in [(f'参考测试题（{len(test9)} 道）', test9), (f'训练候选中有完整九配置的题（{len(train9)} 道）', train9)]:
        w(f'### {title}\n')
        prow = []
        for m, e in CONFIGS:
            vals = [by_key[i, m, e] for i in ids]
            per = []
            for d, _ in DATASETS:
                dv = [v['score'] for v in vals if v['dataset'] == d]
                per.append(f'{sum(dv) / len(dv):.3f}' if dv else '—')
            prow.append([cfg((m, e))] + per + [f"**{sum(v['score'] for v in vals) / len(vals):.3f}**",
                                               money(sum(v['cost_usd'] for v in vals) / len(vals))])
        counts = collections.Counter(rows[i]['dataset'] for i in ids)
        w(table(['配置'] + [f'{dn}（{counts[d]}）' for d, dn in DATASETS] + ['全部', '每题花费'], prow))
        w('')

    w('## Gold label 分布\n')
    w(f"归一化参数：得分 {labels['normalizer']['score_min']:.2f} 到 {labels['normalizer']['score_max']:.2f}，"
      f"log 花费 {labels['normalizer']['log_cost_min']:.3f} 到 {labels['normalizer']['log_cost_max']:.3f}"
      f"（{len(train9)} 道训练候选）。\n")
    for pool, ids in [('train', train9), ('test', test9)]:
        w(f"### {'训练候选' if pool == 'train' else '参考测试'}（{len(ids)} 道）\n")
        lrows = []
        for k_, conf in enumerate(CONFIGS):
            lrows.append([cfg(conf)] + [pct(labels['label_counts'][pool][s][k_], len(ids)) for s in SETTING_NAMES])
        w(table(['配置'] + list(SETTING_NAMES.values()), lrows))
        w('')

    w('## 复测\n')
    rrows = []
    for axis, an in [('model', '模型升级'), ('effort', 'effort 升级')]:
        pairs = [flags[i][f'{axis}_pair'] for i in diff_pool if flags[i].get(f'{axis}_pair')]
        if not pairs:
            continue
        top = collections.Counter(f"{p['source']} → {p['target']}" for p in pairs).most_common(3)
        rrows.append([an, len(pairs), pct(sum(p['retest']['stable'] for p in pairs), len(pairs)),
                      '；'.join(f'{k_}（{n}）' for k_, n in top).replace('gpt-5-nano', 'nano').replace('gpt-5-mini', 'mini')])
    w(table(['关键配置对', '题数', '复测仍答错变答对', '最常见的配置对'], rrows, ['---', '---:', '---:', '---']))
    w('\n复测只答一次，单次作答的随机性仍在；“不稳定”的题保留在数据里，是否纳入训练由训练方决定。\n')

    w('## 文件\n')
    w('- `data/expansion_1000/all.jsonl`：1,000 道新题（`pool` = train / test），`manifest.json` 记录来源、去重和抽样，'
      '`expand.py` 可复现各阶段。')
    w('- `data/expansion_1000/completion.json`：补齐九配置的题及原因；`question_flags.jsonl`：每题的初筛结果、九配置得分、'
      '各项标记、关键配置对与复测结果；`labels.json`：归一化参数和三个设置的 gold label。')
    w('- `runs/expand1000/`：原始回答、评分（含连续分数、token、花费、截断状态）；`runs/expand1000_retest/`：复测，单独保存。')
    REPORT.write_text('\n'.join(out) + '\n')
    print(f'wrote {REPORT}')


if __name__ == '__main__':
    main()
