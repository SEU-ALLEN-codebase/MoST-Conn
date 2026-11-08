"""Coupling baseline versus modulation; preserve the original path configuration.
Baseline = count-weighted mean of defined within-bin Spearman correlations.
Delta rho = count-weighted linear slope times the configured dimension range.
These descriptive estimates are not pooled correlations or significance tests.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'results' / 'scheme2_weighted_bubbles'
OUTPUT = ROOT / 'summary'
DIMENSIONS = [('spatial', 'Spatial closeness'),
              ('ontology', 'Ontological similarity'),
              ('morphology', 'Morphological similarity')]
MODES = [('all', 'All', '#246B9E'),
         ('nonzero', 'Connected', '#419379'),
         ('strong', 'Strongly connected', '#D47732')]
MARKERS = {'spatial': 'o', 'ontology': 's', 'morphology': '^'}


def main():
    OUTPUT.mkdir(exist_ok=True)
    reference = pd.read_csv(SOURCE / 'weighted_fit_summary.csv')
    records = []
    for dimension, _ in DIMENSIONS:
        for mode, _, _ in MODES:
            table = pd.read_csv(SOURCE / f'{dimension}_{mode}_summary.csv')
            valid = table.loc[np.isfinite(table.spearman_rho) & (table.n_directed_connections > 0)]
            x = valid.midpoint.to_numpy()
            y = valid.spearman_rho.to_numpy()
            w = valid.n_directed_connections.to_numpy(dtype=float)
            if len(valid) < 2:
                raise ValueError(f'Insufficient defined bins: {dimension}/{mode}')
            baseline = np.average(y, weights=w)
            dx = x - np.average(x, weights=w)
            dy = y - baseline
            denominator = np.sqrt(np.sum(w * dx**2) * np.sum(w * dy**2))
            r = np.sum(w * dx * dy) / denominator if denominator > 0 else np.nan
            slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(w))
            expected = reference.loc[(reference.dimension == dimension) & (reference['mode'] == mode)].iloc[0]
            assert np.isclose(r, expected.weighted_correlation, equal_nan=True)
            assert np.isclose(r**2, expected.r_squared, equal_nan=True)
            assert np.isclose(slope, expected.slope)
            domain_min, domain_max = float(table.lower.min()), float(table.upper.max())
            records.append(dict(dimension=dimension, mode=mode,
                weighted_mean_rho=baseline, delta_rho=slope*(domain_max-domain_min),
                weighted_slope=slope, weighted_intercept=intercept, weighted_correlation=r,
                domain_min=domain_min, domain_max=domain_max,
                n_valid_bins=len(valid), n_directed_used=int(w.sum()),
                n_directed_connections=int(table.n_directed_connections.sum())))
    data = pd.DataFrame(records)
    data.to_csv(OUTPUT / 'weighted_correlation_summary.csv', index=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 19.5,
                         'axes.labelsize': 25.5, 'axes.unicode_minus': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, ax = plt.subplots(figsize=(16.5, 11.5))
    xmin=min(-.12,float(data.weighted_mean_rho.min())-.08)
    xmax=max(.40,float(data.weighted_mean_rho.max())+.08)
    ymin=min(-.18,float(data.delta_rho.min())-.10)
    ymax=max(.55,float(data.delta_rho.max())+.10)
    ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax))
    from matplotlib.patches import Rectangle
    for left,bottom,width,height,color in [
            (0,0,xmax,ymax,'#F6F9F4'), (xmin,0,-xmin,ymax,'#F4F7FA'),
            (0,ymin,xmax,-ymin,'#F9F6F0'), (xmin,ymin,-xmin,-ymin,'#F5F3F7')]:
        ax.add_patch(Rectangle((left,bottom),width,height,fc=color,ec='none',zorder=0))
    ax.axvline(0,color='#8D959D',lw=1.3,ls='--',zorder=1)
    ax.axhline(0,color='#8D959D',lw=1.3,ls='--',zorder=1)
    # Offsets separate the nearby strong spatial/morphological estimates.
    offsets={('spatial','all'):(12,8), ('ontology','all'):(12,8),
             ('morphology','all'):(12,-14), ('spatial','nonzero'):(12,6),
             ('ontology','nonzero'):(-12,-19), ('morphology','nonzero'):(-12,12),
             ('spatial','strong'):(13,-19), ('ontology','strong'):(12,8),
             ('morphology','strong'):(12,22)}
    short={'spatial':'Spatial','ontology':'Ontological','morphology':'Morphological'}
    for row in data.itertuples():
        color=next(c for m,_,c in MODES if m==row.mode)
        ax.scatter(row.weighted_mean_rho,row.delta_rho,s=360,marker=MARKERS[row.dimension],
                   color=color,ec='white',lw=1.2,zorder=4)
        ox,oy=offsets[(row.dimension,row.mode)]
        ax.annotate(short[row.dimension],(row.weighted_mean_rho,row.delta_rho),
                    xytext=(ox*1.5,oy*1.5),textcoords='offset points',
                    ha='left' if ox>=0 else 'right',va='center',color=color,fontsize=18,
                    arrowprops=dict(arrowstyle='-',color=color,lw=.7),zorder=5)
    ax.set_xlabel('Bin-size-weighted mean Spearman’s ρ',labelpad=14)
    ax.set_ylabel('Span in fitted Spearman’s ρ (Δρ)',labelpad=14)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(False)
    handles=[Line2D([],[],ls='none',marker='o',markersize=10*np.sqrt(2),color=c,label=label)
             for _,label,c in MODES]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.86),ncol=3,frameon=False)
    fig.suptitle('Summary of multidimensional modulation on\nconnectivity–transcriptome coupling',
                 fontsize=34.5,y=.98,linespacing=1.35)
    fig.text(.5,.025,
             'Baseline: mean of bin Spearman ρ weighted by directed pair count. Δρ = weighted slope × full dimension range.\n'
             'Ranges: spatial / ontological 0–1; morphological −1–1. Defined bins only; no extrapolated observations.\n'
             'Points are descriptive estimates; uncertainty intervals and significance tests are not shown.',
             ha='center',va='bottom',fontsize=15,color='#56616B',linespacing=1.6)
    fig.subplots_adjust(left=.13,right=.96,top=.77,bottom=.23)
    for extension in ['png','pdf','svg']:
        fig.savefig(OUTPUT/f'weighted_correlation_summary.{extension}',dpi=300,bbox_inches='tight')
    fig.savefig(OUTPUT/'weighted_correlation_summary_preview.png',dpi=120,bbox_inches='tight')
    plt.close(fig)
    print(data.to_string(index=False))
    print(f'Saved figures to {OUTPUT}')


if __name__ == '__main__':
    main()
