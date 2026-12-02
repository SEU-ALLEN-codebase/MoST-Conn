"""Binned mean(ln(C)) for nonzero connections in four dimensions, with linear fits weighted by
positive-pair counts. Error bars are +/- 1 delete-one-region jackknife SE; also output PDF. Run
directly; requires numpy, pandas, matplotlib. Exclude diagonals, retain both directions, and log
C > 0 before averaging. Use ten bins over [0, 1] for gene, spatial and ontology; rescale
morphology by (x+1)/2 first. Bins are left-closed/right-open except the last endpoint. Empty
bins are NaN, excluded from fits and points but retained in CSVs. Scale areas by log(n) of
positive-pair counts; show all dimensions with vertical errors and dashed weighted fits.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb, to_hex
from matplotlib.ticker import PercentFormatter


def read_matrix(path, n):
    frame = pd.read_csv(path, index_col=0)
    if frame.shape != (n, n) or not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f'Invalid shape or duplicate region names: {path}')
    if set(frame.index) != set(frame.columns):
        raise ValueError(f'Row/column region names differ: {path}')
    frame = frame.loc[frame.index, frame.index].astype(float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f'Nonfinite matrix entries: {path}')
    return frame


def summarize(connection, similarity, edges):
    labels = similarity.index
    if not set(labels).issubset(connection.index):
        raise ValueError('Similarity regions missing from connectivity')
    c = connection.loc[labels, labels].to_numpy()
    mask = ~np.eye(len(labels), dtype=bool)
    c, x = c[mask], similarity.to_numpy()[mask]
    if np.any(c < 0):
        raise ValueError('Negative connectivity cannot be transformed using real ln(C)')
    if np.any(x < edges[0] - 1e-12) or np.any(x > edges[-1] + 1e-12):
        raise ValueError('Similarity outside bin range')
    ids = np.minimum(np.searchsorted(edges, np.clip(x, edges[0], edges[-1]), side='right') - 1,
                     len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        selected = (ids == i) & (c > 0)
        y = np.log(c[selected])
        n = len(y)
        rows.append(dict(lower=edges[i], upper=edges[i+1], midpoint=(edges[i]+edges[i+1])/2,
                         n_total_pairs=int((ids == i).sum()), n_nonzero_pairs=n,
                         mean_lnC=float(y.mean()) if n else np.nan,
                         sd_lnC=float(y.std(ddof=1)) if n > 1 else np.nan,
                         grouping_sd=float(x[selected].std(ddof=1)) if n > 1 else np.nan))
    table = pd.DataFrame(rows)
    assert table.n_nonzero_pairs.sum() == np.count_nonzero(c)
    assert table.n_total_pairs.sum() == len(c)
    return table


def fit_bins(table):
    valid = table.loc[table.mean_lnC.notna()]
    result = dict(n_valid_bins=len(valid), slope=np.nan, intercept=np.nan, r_squared=np.nan)
    if len(valid) >= 2:
        x, y = valid.midpoint.to_numpy(), valid.mean_lnC.to_numpy()
        weights = valid.n_nonzero_pairs.to_numpy(dtype=float)
        # polyfit multiplies residuals by w; sqrt(n) yields sum(n * residual**2).
        slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(weights))
        total = np.sum(weights * (y-np.average(y, weights=weights))**2)
        result.update(slope=slope, intercept=intercept,
                      r_squared=1-np.sum(weights * (y-(slope*x+intercept))**2)/total if total > 0 else np.nan)
    return result


PALETTE = {'gene': ('#C99A16', '#EBCB66', '#A37C12'),
           'spatial': ('#549D80', '#A4D3BD', '#39785F'),
           'ontology': ('#8881C5', '#C2BDEB', '#655D9E'),
           'morphology': ('#609CD0', '#B0D1EF', '#4179A8')}


def jackknife(connection, grouping, metric, edges):
    n = len(grouping)
    i, j = np.where(~np.eye(n, dtype=bool))
    c = connection.loc[grouping.index, grouping.index].to_numpy()[i,j]
    x = grouping.to_numpy()[i,j]
    bins = np.minimum(np.searchsorted(edges, np.clip(x, edges[0], edges[-1]), side='right')-1, 9)
    if metric == 'mean_lnC':
        positive = c>0
        i,j,c,bins = i[positive],j[positive],np.log(c[positive]),bins[positive]
        values = c
    else:
        values = 100*(c!=0).astype(float)
    deleted = []
    for node in range(n):
        keep = (i!=node)&(j!=node)
        denominator = np.bincount(bins[keep], minlength=10)
        numerator = np.bincount(bins[keep], weights=values[keep], minlength=10)
        deleted.append(np.divide(numerator, denominator, out=np.full(10,np.nan), where=denominator>0))
    deleted = np.array(deleted)
    valid = np.isfinite(deleted).all(axis=0)
    se = np.full(10,np.nan)
    se[valid] = np.sqrt((n-1)/n*np.sum((deleted[:,valid]-deleted[:,valid].mean(axis=0))**2,axis=0))
    return se, deleted


def plot(panels, metric, errorbars, limits, destination):
    strength = metric=='mean_lnC'
    count_column = 'n_nonzero_pairs' if strength else 'n_total_pairs'
    counts = np.concatenate([t.loc[t[count_column]>0,count_column].to_numpy(float) for _,_,t,_ in panels])
    log_min, log_max = np.log(counts).min(),np.log(counts).max()
    style = {'font.family':'DejaVu Sans','font.size':18,'axes.labelsize':21,'axes.titlesize':24,
             'xtick.labelsize':16.5 * 1.3,'ytick.labelsize':16.5 * 1.3,'legend.fontsize':16.5,
             'pdf.fonttype':42,'svg.fonttype':'none'}
    with plt.rc_context(style):
        fig,ax = plt.subplots(figsize=(17.5,10))
        handles = []
        for key,label,table,fit in panels:
            color,light,textcolor = PALETTE[key]
            fitcolor = to_hex(.70*np.array(to_rgb(light))+.30*np.array(to_rgb(color)))
            valid = table.loc[table[metric].notna()]
            sizes = 35+165*(np.log(valid[count_column].to_numpy(float))-log_min)/(log_max-log_min)
            if errorbars:
                has_se = valid.loc[valid.jackknife_se.notna()]
                ax.errorbar(has_se.midpoint,has_se[metric],yerr=has_se.jackknife_se,
                            fmt='none',ecolor=color,elinewidth=1.7,capsize=4,capthick=1.5,alpha=.85,zorder=2)
            ax.scatter(valid.midpoint,valid[metric],s=sizes,color=color,
                       edgecolors='white',linewidths=.6,zorder=3)
            xx = np.array([valid.midpoint.min(),valid.midpoint.max()])
            ax.plot(xx,fit['slope']*xx+fit['intercept'],color=fitcolor,lw=4.3,ls='--',zorder=1)
            handles.append(Line2D([],[],color=color,marker='o',linestyle='none',markersize=8,label=label))
        ax.set(xlim=(0,1),ylim=limits,xlabel='Similarity / spatial closeness (bin midpoint)',
               ylabel='Mean ln(C), C > 0' if strength else 'Nonzero connectivity (%)',
               title='Mean log connectivity across four dimensions' if strength else 'Nonzero connectivity across four dimensions')
        ax.set_xticks(np.linspace(0,1,11))
        if strength:
            ax.set_yticks(np.arange(np.ceil(limits[0]/1.5)*1.5,limits[1]+1e-9,1.5))
        else:
            ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.spines[['top','right']].set_visible(False)
        for side in ('bottom', 'left'):
            ax.spines[side].set_linewidth(ax.spines[side].get_linewidth() * 2)
            ax.spines[side].set_color('black')
        ax.grid(False)
        legend=ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(1.02,.43),borderaxespad=0,frameon=False)
        ax.add_artist(legend)
        ax.legend(handles=[Line2D([],[],color='#888888',lw=4.3,ls='--',label='Weighted linear fit')],
                  loc='upper left',bbox_to_anchor=(1.02,.99),borderaxespad=0,frameon=False,fontsize=15,handlelength=2.8)
        for idx,(key,_,_,fit) in enumerate(panels):
            ax.text(1.03,.91-idx*.06,f"Weighted $R^2$ = {fit['r_squared']:.3f}",transform=ax.transAxes,
                    va='top',fontsize=15,color=PALETTE[key][2])
        definition = 'n = region pairs with C > 0 per bin' if strength else 'n = all region pairs per bin'
        ax.text(1.03,.58,'Marker area: scaled log(n)\n'+definition,transform=ax.transAxes,va='top',fontsize=15,linespacing=1.6)
        if errorbars:
            ax.text(1.03,.16,'Error bars: +/- 1 SE\nDelete-one-region jackknife',transform=ax.transAxes,
                    va='top',fontsize=14,linespacing=1.6)
        fig.subplots_adjust(left=.10,right=.69,bottom=.13,top=.90)
        fig.savefig(destination, dpi=600)
        fig.savefig(destination.with_name(destination.stem + '_preview.png'), dpi=120)
        fig.savefig(destination.with_suffix('.pdf'))
        plt.close(fig)


def draw_plot(panels, destination):
    metric = 'mean_lnC'
    names = {'gene': 'Transcriptomic', 'spatial': 'Spatial',
             'ontology': 'Ontological', 'morphology': 'Morphological'}
    compact = [(key, names[key], table, fit) for key, _, table, fit, _ in panels]
    extent = []
    for _, _, table, fit in compact:
        valid = table.loc[table[metric].notna()]
        extent.extend(valid.errorbar_lower)
        extent.extend(valid.errorbar_upper)
        extent.extend(fit['slope'] * np.array([valid.midpoint.min(), valid.midpoint.max()]) + fit['intercept'])
    lower = -10.5 if metric == 'mean_lnC' else 40.
    pad = (max(extent) - min(extent)) * .07
    limits = (min(lower, min(extent)-pad), max(extent)+pad)
    if min(t.errorbar_lower.min() for _, _, t, _ in compact) >= lower:
        limits = (lower, limits[1])
    plot(compact, metric, True, limits, destination)


def main():
    data = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA')
    output = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/multidimensional') / 'binned_mean_lnC_linear'
    specs = [
        ('gene', 'Transcriptomic similarity', 185, 0, 'genetic/brain_region_correlation_1_185x185.csv'),
        ('spatial', 'Spatial closeness', 185, 0,
         'spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv'),
        ('ontology', 'Ontological similarity', 185, 0,
         'topological/topological_similarity_185x185_normalized_diagonalmax.csv'),
        ('morphology', 'Morphological similarity', 109, 0,
         'morphology/region_pearson_corr_zscore_109x109.csv'),
    ]
    connection = read_matrix(data / 'connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv', 185)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'mathtext.default': 'it', 'font.size': 38, 'axes.titlesize': 55, 'axes.labelsize': 51,
                         'xtick.labelsize': 38, 'ytick.labelsize': 38, 'legend.fontsize': 42})
    fits = []
    panels = []
    for key, label, n, lower, filename in specs:
        edges = np.linspace(lower, 1, 11)
        grouping = read_matrix(data / filename, n)
        if key == 'morphology':
            grouping = (grouping + 1.0) / 2.0
        table = summarize(connection, grouping, edges)
        se, _ = jackknife(connection, grouping, 'mean_lnC', edges)
        table['jackknife_se'] = se
        table['errorbar_lower'] = table['mean_lnC'] - se
        table['errorbar_upper'] = table['mean_lnC'] + se
        fit = fit_bins(table)
        table.to_csv(output / f'{key}_mean_lnC_bins.csv', index=False, encoding='utf-8-sig')
        panels.append((key, label, table, fit, edges))
        fits.append(dict(dimension=key, **fit))
        print(f'{key}: N={table.n_nonzero_pairs.sum()}, R2={fit["r_squared"]:.6f}')
    pd.DataFrame(fits).to_csv(output / 'linear_fit_summary.csv', index=False, encoding='utf-8-sig')
    draw_plot(panels, output / 'four_dimensions_mean_lnC_weighted_linear.png')
    print(f'Output: {output}')


if __name__ == '__main__':
    main()
