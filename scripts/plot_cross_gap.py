"""Replot audited cross-domain K gap values with paper-sized typography."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summarize_integrated_capacity import DOMAINS, RATIOS, PLOT_POLICIES, PLOT_COLORS, PLOT_LABELS


def main():
    out = Path(__file__).resolve().parents[1] / 'results/k_capacity_summary'
    with (out/'cross_domain.csv').open() as f:
        rows = list(csv.DictReader(f))
    with plt.rc_context({'font.size':18, 'axes.labelsize':21, 'xtick.labelsize':18,
                         'ytick.labelsize':18, 'pdf.fonttype':42}):
        for titled in [True, False]:
            fig, axes = plt.subplots(1,4,figsize=(18,6.25),sharey=True)
            for ax, k in zip(axes,[512,1024,2048,4096]):
                for policy in PLOT_POLICIES:
                    if policy in ('lru-hisparse','belady'):
                        continue
                    points = sorted((float(r['ratio']),float(r['gap_closed_pct'])) for r in rows
                                    if int(r['k'])==k and r['policy']==policy and r['gap_closed_pct']!='')
                    ax.plot(*zip(*points),marker='o',markersize=6,linewidth=2,
                            color=PLOT_COLORS[policy],label=PLOT_LABELS[policy])
                ax.axhline(0,color='#888888',linewidth=.8)
                ax.set_title(f'K={k}',fontsize=23,fontweight='bold')
                ax.set_xticks(RATIOS)
                ax.grid(alpha=.2)
            axes[0].set_ylabel('Gap closed toward Belady (%)')
            fig.supxlabel('Cache capacity / K',fontsize=22,y=.16)
            if titled:
                fig.suptitle('Gap closed versus cache capacity — K=2048',fontsize=26,fontweight='bold')
            fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',
                       ncol=3,fontsize=18,frameon=False)
            fig.tight_layout(rect=[0,.23,1,.91 if titled else 1])
            stem = 'cross_gap_closed_pct' if titled else 'cross_gap_closed_pct_no_title'
            for extension in ['png','pdf']:
                fig.savefig(out/f'{stem}.{extension}',dpi=220,bbox_inches='tight')
            plt.close(fig)


if __name__=='__main__':
    main()
