"""Summarize actual bin statistics; leave the original plot's paths untouched."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'results' / 'scheme2_weighted_bubbles'
OUTPUT = ROOT / 'summary'
DIMENSIONS = [('spatial', 'Spatial closeness'),
              ('ontology', 'Ontological similarity'),
              ('morphology', 'Morphological similarity')]
MODES = [('all', 'All', '#246B9E'),
         ('nonzero', 'Connected', '#D47732'),
         ('strong', 'Strongly connected', '#419379')]


def main():
    OUTPUT.mkdir(exist_ok=True)
    reference = pd.read_csv(SOURCE / 'weighted_fit_summary.csv')
    records = []
    for dimension, _ in DIMENSIONS:
        for mode, _, _ in MODES:
            table = pd.read_csv(SOURCE / f'{dimension}_{mode}_summary.csv')
            valid = table.loc[np.isfinite(table.spearman_rho)]
            x = valid.midpoint.to_numpy()
            y = valid.spearman_rho.to_numpy()
            w = valid.n_directed_connections.to_numpy(dtype=float)
            dx = x - np.average(x, weights=w)
            dy = y - np.average(y, weights=w)
            r = np.sum(w * dx * dy) / np.sqrt(np.sum(w * dx**2) * np.sum(w * dy**2))
            expected = reference.loc[(reference.dimension == dimension) & (reference['mode'] == mode)].iloc[0]
            assert np.isclose(r, expected.weighted_correlation)
            assert np.isclose(r**2, expected.r_squared)
            records.append(dict(dimension=dimension, mode=mode, weighted_correlation=r,
                                n_valid_bins=len(valid),
                                n_directed_connections=int(table.n_directed_connections.sum())))
    data = pd.DataFrame(records)
    data.to_csv(OUTPUT / 'weighted_correlation_summary.csv', index=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 23,
                         'axes.labelsize': 26, 'axes.unicode_minus': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, ax = plt.subplots(figsize=(27, 8.1))
    for i in [0, 2]:
        ax.axhspan(i-.43, i+.43, color='#F3F5F7', zorder=0)
    ax.axvline(0, color='#7A838B', lw=1.8, ls='--', zorder=1)
    for j, (mode, label, color) in enumerate(MODES):
        ys = np.arange(3) + (j-1)*.23
        values = [data.loc[(data.dimension == dimension) & (data['mode'] == mode), 'weighted_correlation'].iloc[0]
                  for dimension, _ in DIMENSIONS]
        ax.scatter(values, ys, s=340, color=color, edgecolors='white', linewidths=1.2,
                   label=label, zorder=3)
        for x, y in zip(values, ys):
            # Keep near-boundary labels inside the common [-1, 1] axis.
            left = x > .85 or x < 0
            ax.annotate(f'{x:+.3f}', (x, y), xytext=(-16 if left else 16, 0),
                        textcoords='offset points', ha='right' if left else 'left',
                        va='center', fontsize=22, color=color, weight='bold')
    ax.set_yticks(range(3), [label for _, label in DIMENSIONS])
    ax.set_ylim(2.55, -.55)
    ax.set_xlim(-1, 1)
    ax.set_xticks(np.linspace(-1, 1, 9))
    ax.set_xlabel('Weighted correlation coefficient (r)', labelpad=12)
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#A5ADB5')
    ax.tick_params(axis='y', length=0, pad=14)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.03), ncol=3,
              frameon=False, handletextpad=.5, columnspacing=1.7)
    fig.suptitle('Summary of binned connectivity–transcriptome trends',
                 fontsize=32, y=.98)
    fig.text(.5, .035,
             'r relates bin midpoint to within-bin Spearman ρ, weighted by the number of directed connections.\n'
             'Points are descriptive estimates; uncertainty intervals are not shown.',
             ha='center', va='bottom', fontsize=17, color='#56616B', linespacing=1.6)
    fig.subplots_adjust(left=.24, right=.97, top=.78, bottom=.25)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(OUTPUT / f'weighted_correlation_summary.{extension}', dpi=300, bbox_inches='tight')
    fig.savefig(OUTPUT / 'weighted_correlation_summary_preview.png', dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(data.to_string(index=False))
    print(f'Saved figures to {OUTPUT}')


if __name__ == '__main__':
    main()
