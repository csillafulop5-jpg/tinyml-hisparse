"""Plot saved focused-sweep results and embed PNGs in REPORT.md; no simulation.

Install matplotlib, then run: python scripts/plot_focused.py
Run again after regenerating the focused Markdown summary.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STYLES = {
    'lru-hisparse': ('LRU-HiSparse', '#555555', 'o', '-'),
    'belady': ('Bélády (offline)', '#009E73', 's', '--'),
    'lru-2': ('LRU-2', '#0072B2', '^', '-'),
    'attention-recency': ('Attention-recency', '#D55E00', 'D', '-'),
}
HEADINGS = {
    'capacity': 'Cache capacity: K=2048, three 100k prompts',
    'topk': 'Selection budget: three 100k prompts',
    'context': 'Context length: index 0, K=2048, ratio=2',
}


def panel(ax, rows, xkey, gain=False, divisor=1):
    for policy, (label, color, marker, linestyle) in STYLES.items():
        if gain and policy in ('lru-hisparse', 'belady'):
            continue
        points = sorted((float(r[xkey]) / divisor,
                         float(r['improvement_pp']) if gain else 100 * float(r['miss_rate']))
                        for r in rows if r['policy'] == policy)
        x, y = zip(*points)
        assert len(set(x)) == len(x), 'Duplicate points: filter comparison conditions first'
        ax.plot(x, y, label=label, color=color, marker=marker, linestyle=linestyle, linewidth=2)
    ax.grid(alpha=.22)
    ax.spines[['top', 'right']].set_visible(False)
    if gain:
        ax.axhline(0, color='#555555', linewidth=1, linestyle=':')
        ax.set_ylabel('Reduction vs LRU (percentage points)')
        ax.set_title('Improvement over LRU — higher is better')
    else:
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Mean miss rate (%)')
        ax.set_title('Cache misses — lower is better')
    ax.set_xticks(sorted({float(r[xkey]) / divisor for r in rows}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path('results/focused_summary'))
    args = parser.parse_args()
    out = args.directory
    with (out / 'summary.csv').open(encoding='utf-8', newline='') as f:
        records = list(csv.DictReader(f))
    report = out / 'REPORT.md'
    text = report.read_text(encoding='utf-8')
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'figure.titlesize': 14,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    for experiment in ('capacity', 'topk', 'context'):
        rows = [r for r in records if r['experiment'] == experiment]
        if experiment == 'topk':
            fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained', sharey='row')
            for col, ratio in enumerate((1, 2, 4)):
                subset = [r for r in rows if float(r['ratio']) == ratio]
                for row in (0, 1):
                    ax = axes[row, col]
                    panel(ax, subset, 'topk', gain=bool(row))
                    ax.set_xlabel('Selected tokens per step (K)')
                    ax.set_title(f'{ratio}×K capacity — ' + ('improvement vs LRU' if row else 'miss rate'))
                    if col:
                        ax.set_ylabel('')
            axes[0, 0].legend(fontsize=9)
            axes[1, 0].legend(fontsize=9)
            fig.suptitle('Selection budget: three 100k-context prompts, 1,000 steps\n'
                         'At a fixed ratio, absolute cache capacity grows with K')
        else:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
            xkey = 'ratio' if experiment == 'capacity' else 'context'
            for ax, gain in zip(axes, (False, True)):
                panel(ax, rows, xkey, gain=gain, divisor=1000 if experiment == 'context' else 1)
                ax.set_xlabel('Cache capacity / K' if experiment == 'capacity' else 'Prompt context (thousands of tokens)')
                ax.legend(fontsize=9)
            fig.suptitle(('Cache capacity: K=2048, three 100k-context prompts' if experiment == 'capacity'
                          else 'Context length: translation example 0 only, K=2048, capacity=4096')
                         + '\nFull 1,000-step traces; cold start included')
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(out / f'{experiment}.{extension}', dpi=180)
        plt.close(fig)
        image = f'![{HEADINGS[experiment]}]({experiment}.png)'
        heading = '## ' + HEADINGS[experiment]
        if image not in text:
            if heading not in text:
                raise ValueError(f'Missing report section: {heading}')
            text = text.replace(heading, heading + '\n\n' + image + '\n\n'
                + f'[PDF]({experiment}.pdf) · [SVG]({experiment}.svg)\n\n'
                + 'Lines connect measured settings. Positive reduction means fewer misses than LRU; '
                + 'negative means worse. These are descriptive averages, without confidence intervals.')
    report.write_text(text, encoding='utf-8')
    print(f'Plots embedded in {report}')


if __name__ == '__main__':
    main()
