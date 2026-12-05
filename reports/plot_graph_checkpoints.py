"""Plot saved checkpoint validation rewards and the three-objective composite."""
import argparse
import io
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT.parent / '.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'runs/router/graph_mlp_full380_seed0/checkpoint_evaluation.json')
    parser.add_argument('--svg', type=Path, help='Save an SVG without updating the existing report or figures.')
    args = parser.parse_args()
    source = args.source
    payload = json.loads(source.read_text())
    out = ROOT / 'reports/figures'
    out.mkdir(exist_ok=True)
    colors = {16: '#0072B2', 32: '#D55E00', 64: '#009E73', 128: '#CC79A7'}
    panels = [('quality', 'Quality-first', r'$\alpha=1,\ \beta=0$'),
              ('balanced', 'Balanced', r'$\alpha=0.5,\ \beta=0.5$'),
              ('cost', 'Cost-first', r'$\alpha=0.2,\ \beta=0.8$'),
              ('composite', 'Composite', 'Equal mean of three rewards')]
    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 14, 'axes.labelsize': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (setting, title, subtitle) in zip(axes.flat, panels):
        for width, color in colors.items():
            if setting == 'composite':
                points = payload['composite_curves'][str(width)]
                xx = [p['epoch'] for p in points]
                yy = [p['composite'] for p in points]
            else:
                points = sorted((r for r in payload['records'] if r['width'] == width and r['setting'] == setting), key=lambda r: r['epoch'])
                xx = [p['epoch'] for p in points]
                yy = [p['reward'] for p in points]
            if xx:
                ax.plot(xx, yy, color=color, linewidth=2, marker='o', markersize=4, label=f'Width {width}')
                best = max(range(len(yy)), key=lambda i: yy[i])
                ax.scatter([xx[best]], [yy[best]], s=130, marker='*', color=color, edgecolors='white', linewidth=.6, zorder=5)
        best_fixed = max(payload['fixed'], key=lambda k: payload['fixed'][k][setting])
        reference = payload['fixed'][best_fixed][setting]
        ax.axhline(reference, color='#555555', linestyle='--', linewidth=1.3)
        ax.text(.98, reference, f'{best_fixed}: {reference:.4f}', transform=ax.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=9, color='#444444', bbox={'facecolor':'white','edgecolor':'none','alpha':.8,'pad':1})
        ax.set_title(title + '\n' + subtitle, loc='left', pad=12)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Composite reward' if setting == 'composite' else 'Validation reward')
        ax.set_xticks(range(100, 1001, 100))
        ax.set_xlim(70, 1030)
        ax.tick_params(axis='x', labelsize=9)
        ax.grid(alpha=.2)
        ax.margins(y=.16)
    completed = {w: sum(r['width'] == w for r in payload['records']) for w in colors}
    handles = [Line2D([0], [0], color=c, linewidth=2, marker='o', markersize=4,
                     label=f'Width {w}' + (' (pending)' if not completed[w] else '')) for w, c in colors.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .935), ncol=4, frameon=False)
    fig.suptitle('GNN + MLP head: validation reward vs. training epoch', fontsize=18, fontweight='bold', y=.99)
    fig.text(.5, .955, '380 training / 100 validation questions | seed 0 | saved checkpoints every 100 epochs', ha='center', color='#555555')
    fig.text(.06, .035, 'Stars: best available checkpoint per curve. Dashed lines: best fixed configuration for that metric.', fontsize=10)
    if args.svg:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        svg = io.StringIO()
        with matplotlib.rc_context({'svg.fonttype': 'none', 'svg.hashsalt': 'effortgraph'}):
            fig.savefig(svg, format='svg', metadata={'Date': None})
        args.svg.write_text('\n'.join(line.rstrip() for line in svg.getvalue().splitlines()) + '\n')
        print(args.svg)
        return
    fig.text(.06, .014, 'Partial curves show completed checkpoints only; composite requires all three settings at the same epoch.', fontsize=10, color='#555555')
    fig.tight_layout(rect=(0, .055, 1, .90), h_pad=2, w_pad=2)
    fig.savefig(out / 'graph_mlp_checkpoint_curves.png', dpi=180)
    fig.savefig(out / 'graph_mlp_checkpoint_curves.pdf')
    lines = ['# GNN＋MLP 头：每 100 epochs 验证', '',
             '380 训练 / 100 验证，seed=0。综合分为同一 epoch 下三个 setting reward 的等权平均。',
             f'本次评估 {payload["checkpoint_count"]} 个已保存 checkpoint；未完成部分留空。', '',
             '![验证曲线](figures/graph_mlp_checkpoint_curves.png)', '',
             '| 宽度 | 质量优先最佳 epoch / reward | 均衡最佳 epoch / reward | 省钱最佳 epoch / reward | 同 epoch 最佳综合分 |',
             '|---|---|---|---|---|']
    for w in colors:
        best = payload['best_per_setting'][str(w)]
        cells = [f'{best[s]["epoch"]} / {best[s]["reward"]:.4f}' if s in best else '待完成' for s in ('quality','balanced','cost')]
        curve = payload['composite_curves'][str(w)]
        if curve:
            item = max(curve, key=lambda r: r['composite'])
            cells.append(f'{item["epoch"]} / {item["composite"]:.4f}')
        else:
            cells.append('待完成')
        lines.append('| ' + str(w) + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '可复现评估：`python router/evaluate_graph_checkpoints.py`；绘图：`python reports/plot_graph_checkpoints.py`。',
              '原始评估记录：`runs/router/graph_mlp_full380_seed0/checkpoint_evaluation.json`。', '']
    (ROOT / 'reports/graph_checkpoint_curves.md').write_text('\n'.join(lines))
    print(out / 'graph_mlp_checkpoint_curves.png')


if __name__ == '__main__':
    main()
