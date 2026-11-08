"""四个维度分箱内非零连接的 mean(ln(C)) 与按每箱正连接脑区对数加权的线性拟合。

直接运行。依赖 numpy、pandas、matplotlib。
排除对角线，保留两个方向。先对每个 C>0 取自然对数，再计算箱内平均。
基因、空间、ontology 在[0,1]分10箱，形态学先按 (x+1)/2 归一化到[0,1]再分10箱。
区间左闭右开，最后一箱包含右端点。空箱记为NaN且不参与拟合。
空箱不绘制散点，CSV保留完整统计。
散点面积按 C>0 脑区对数的 log(n) 统一缩放；四维度在同一坐标轴中绘制折线散点及虚线加权拟合。
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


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
        # polyfit 对残差乘 w，sqrt(n) 对应目标函数 sum(n * residual**2)。
        slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(weights))
        total = np.sum(weights * (y-np.average(y, weights=weights))**2)
        result.update(slope=slope, intercept=intercept,
                      r_squared=1-np.sum(weights * (y-(slope*x+intercept))**2)/total if total > 0 else np.nan)
    return result


def draw_plot(panels, destination):
    # 保留原始分箱坐标、weighted 拟合及全局 log(n) 散点面积编码。
    palette = {
        'gene': ('Transcriptomic', '#C99A16', '#EBCB66'),
        'spatial': ('Spatial', '#549D80', '#A4D3BD'),
        'ontology': ('Ontological', '#8881C5', '#C2BDEB'),
        'morphology': ('Morphological', '#609CD0', '#B0D1EF'),
    }
    counts = np.concatenate([
        table.loc[table.n_nonzero_pairs > 0, 'n_nonzero_pairs'].to_numpy(dtype=float)
        for _, _, table, _, _ in panels])
    log_min, log_max = np.log(counts).min(), np.log(counts).max()
    style = {'font.family': 'DejaVu Sans', 'font.size': 18,
             'axes.labelsize': 21, 'axes.titlesize': 24,
             'xtick.labelsize': 16.5, 'ytick.labelsize': 16.5,
             'legend.fontsize': 16.5}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(17.5, 10))
        fit_handles = []
        for key, label, table, fit, edges in panels:
            name, color, fit_color = palette[key]
            table = table.sort_values('midpoint')
            valid = table.loc[table.mean_lnC.notna()]
            log_n = np.log(valid.n_nonzero_pairs.to_numpy(dtype=float))
            sizes = (35 + 165 * (log_n-log_min)/(log_max-log_min)
                     if log_max > log_min else np.full(len(valid), 117.5))
            # NaN 保留在折线序列中，避免跨越空箱连接。
            ax.plot(table.midpoint, table.mean_lnC, color=color, lw=2, zorder=2)
            ax.scatter(valid.midpoint, valid.mean_lnC, s=sizes, color=color,
                       edgecolors='white', linewidths=.6, zorder=3)
            from matplotlib.lines import Line2D
            fit_handles.append(Line2D([], [], color=color, marker='o', lw=2,
                                      markersize=7, label=name))
            if len(valid) and np.isfinite(fit['slope']):
                x = np.array([valid.midpoint.min(), valid.midpoint.max()])
                ax.plot(x, fit['slope']*x+fit['intercept'], color=fit_color,
                        lw=3.5, linestyle='--', zorder=1)
        ax.set(xlim=(min(p[4][0] for p in panels), max(p[4][-1] for p in panels)),
               xlabel='Similarity / spatial closeness (bin midpoint)',
               ylabel='Mean ln(C), C > 0', title='Mean log connectivity across four dimensions')
        ax.set_xticks(np.linspace(0, 1, 11))
        ax.margins(y=.12)
        ax.set_ylim(bottom=-10.5)
        ax.set_yticks(np.arange(-10.5, ax.get_ylim()[1] + 1e-9, 1.5))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(False)
        ax.set_axisbelow(True)
        dimension_legend = ax.legend(handles=fit_handles, loc='upper left',
                  bbox_to_anchor=(1.02, .43), borderaxespad=0, frameon=False)
        ax.add_artist(dimension_legend)
        ax.legend(handles=[Line2D([], [], color='#888888', lw=3.5,
                                  linestyle='--', label='Weighted linear fit')],
                  loc='upper left', bbox_to_anchor=(1.02, .99),
                  borderaxespad=0, frameon=False, fontsize=15, handlelength=2.8)
        text_colors = {'gene': '#A37C12', 'spatial': '#39785F',
                       'ontology': '#655D9E', 'morphology': '#4179A8'}
        for i, (key, _, _, fit, _) in enumerate(panels):
            ax.text(1.03, .91 - i*.06,
                    f"Weighted $R^2$ = {fit['r_squared']:.4f}",
                    transform=ax.transAxes, va='top', fontsize=15,
                    color=text_colors[key])
        ax.text(1.03, .58, 'Marker area: scaled log(n)\nn = region pairs with C > 0 per bin',
                transform=ax.transAxes, va='top', fontsize=15, linespacing=1.6)
        fig.subplots_adjust(left=.10, right=.69, bottom=.13, top=.90)
        fig.savefig(destination.with_name(destination.stem + '_preview.png'), dpi=120)
        fig.savefig(destination, dpi=600)
        plt.close(fig)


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
