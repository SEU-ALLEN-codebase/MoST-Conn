"""四个维度分箱内非零连接的 mean(ln(C)) 与按每箱正连接脑区对数加权的线性拟合。

直接运行。依赖 numpy、pandas、matplotlib。
排除对角线，保留两个方向。先对每个 C>0 取自然对数，再计算箱内平均。
基因、空间、ontology 在[0,1]分10箱，形态学在[-1,1]分10箱。
区间左闭右开，最后一箱包含右端点。空箱记为NaN且不参与拟合。
基因和ontology隐藏左侧两个空箱，但CSV保留完整统计。
散点面积按全部脑区对数的 log(n) 统一缩放；四维度横向合图，共用纵轴刻度。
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
    # n 为区间内全部脑区对数（包括连接为零者），四图共用 log(n) 尺度。
    # 将 log(n) 的全局范围映射到 60–1200 pt²，放大散点面积差异。
    counts = np.concatenate([table.loc[table.n_total_pairs > 0, 'n_total_pairs'].to_numpy(dtype=float)
                             for _, _, table, _, _ in panels])
    log_min, log_max = np.log(counts).min(), np.log(counts).max()
    # 共同刻度覆盖所有分箱均值和拟合线，额外空间用于标注。
    all_values = []
    for _, _, table, fit, _ in panels:
        valid = table.loc[table.mean_lnC.notna()]
        all_values.extend(valid.mean_lnC.to_numpy())
        if len(valid) and np.isfinite(fit['slope']):
            all_values.extend(fit['slope'] * np.array([valid.midpoint.min(), valid.midpoint.max()]) + fit['intercept'])
    if all_values:
        lo, hi = min(all_values), max(all_values)
        padding = max((hi-lo)*.06, .15)
        y_limits = (lo-padding, hi+padding)
        y_ticks = MaxNLocator(nbins=6).tick_values(*y_limits)
        y_ticks = y_ticks[(y_ticks >= y_limits[0]) & (y_ticks <= y_limits[1])]
    else:
        y_ticks = np.linspace(-1, 1, 5)
        y_limits = (-1., 1.)
    fig, axes = plt.subplots(1, 4, figsize=(72.8, 15), sharey=True)
    for ax, (key, label, table, fit, edges) in zip(axes.flat, panels):
        if key in ('gene', 'ontology'):
            if table.iloc[:2].n_total_pairs.sum() != 0:
                raise ValueError('Cannot hide the first two bins: they contain data')
            table, edges = table.iloc[2:], edges[2:]
        valid = table.loc[table.mean_lnC.notna()]
        log_n = np.log(valid.n_total_pairs.to_numpy(dtype=float))
        sizes = (60 + 1140 * (log_n - log_min) / (log_max - log_min)
                 if log_max > log_min else np.full(len(valid), 630.))
        ax.scatter(valid.midpoint, valid.mean_lnC, s=sizes,
                   linewidths=1.8, edgecolors='#246B9E', color='#246B9E',
                   label='Mean ln C per bin', zorder=3)
        predicted = np.array([])
        if np.isfinite(fit['slope']):
            x = np.array([valid.midpoint.min(), valid.midpoint.max()])
            predicted = fit['slope'] * x + fit['intercept']
            ax.plot(x, predicted, color='#C75A23', lw=3.5,
                    label='Weighted linear fit')
        annotations = []
        for row in table.itertuples():
            if np.isfinite(row.mean_lnC):
                annotations.append(ax.annotate(
                    f'$n$={row.n_total_pairs:,}',
                    (row.midpoint, row.mean_lnC), xytext=(0, 18),
                    textcoords='offset points', ha='center', fontsize=31))
            else:
                ax.text(row.midpoint, .025, f'$n$={row.n_total_pairs:,} (no positive C)', transform=ax.get_xaxis_transform(),
                        ha='center', fontsize=31, color='#68737D')
        ax.set(xlim=(edges[0], edges[-1]), ylim=y_limits)
        ax.set_yticks(y_ticks)
        ax.tick_params(axis='y', labelleft=True)
        ax.set_xlabel(label, labelpad=20)
        ax.set_xticks(edges)
        ax.spines[['left', 'bottom']].set_linewidth(2.5)
        ax.tick_params(axis='both', width=2.2, length=8, pad=9)
        ax.spines[['top', 'right']].set_visible(False)
        r2 = fit['r_squared']
        fit_text = f'Weighted $R^2$ = {r2:.4f}' if np.isfinite(r2) else 'Weighted $R^2$: undefined'
        fit_label = ax.text(.5, .97, fit_text, transform=ax.transAxes,
                            ha='center', va='top', color='#C75A23', fontsize=44)
        ax._count_annotations = annotations
        ax._fit_annotation = fit_label
    fig.suptitle('Mean log connectivity strength across four dimensions', y=.985, fontsize=62)
    fig.supylabel('ln ( Connectivity strength )', x=.030, fontsize=51)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    # markerscale=2 使图例标记的线性尺寸加倍（面积为四倍）。
    legend = fig.legend(handles, labels, loc='upper center',
                        bbox_to_anchor=(.5, .92), ncol=2, frameon=False,
                        markerscale=2, handlelength=2.8)
    for line in legend.get_lines():
        line.set_linewidth(7)
    fig.subplots_adjust(left=.055, right=.99, bottom=.15, top=.79,
                        wspace=.23)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes.flat:
        occupied = [ax._fit_annotation.get_window_extent(renderer).expanded(1.04, 1.15)]
        for annotation in ax._count_annotations:
            for offset in list(range(26, 260, 6)) + list(range(-36, -260, -6)):
                annotation.set_position((0, offset))
                box = annotation.get_window_extent(renderer)
                dx = max(ax.bbox.x0 - box.x0, 0) - max(box.x1 - ax.bbox.x1, 0)
                annotation.set_position((dx * 72 / fig.dpi, offset))
                box = annotation.get_window_extent(renderer).expanded(1.04, 1.15)
                if box.y0 >= ax.bbox.y0 and box.y1 <= ax.bbox.y1 and not any(box.overlaps(other) for other in occupied):
                    occupied.append(box)
                    break
            else:
                raise RuntimeError('Unable to place count labels without overlap')
    fig.savefig(destination.with_name(destination.stem + '_preview.png'), dpi=80)
    fig.savefig(destination, dpi=600)
    plt.close(fig)


def main():
    data = Path(r'C:\Users\20463\Desktop\test')
    output = Path(__file__).resolve().parent / 'binned_mean_lnC_linear'
    specs = [
        ('gene', 'Transcriptomic similarity', 185, 0, 'brain_region_correlation_1_185x185.csv'),
        ('spatial', 'Spatial closeness', 185, 0,
         'spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv'),
        ('ontology', 'Ontological similarity', 185, 0,
         'topological_similarity_185x185_normalized_diagonalmax.csv'),
        ('morphology', 'Morphological similarity', 109, -1,
         'region_pearson_corr_zscore_109x109.csv'),
    ]
    connection = read_matrix(data / 'connectivity_bilateral_sum_filtered_1_185x185.csv', 185)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'mathtext.default': 'it', 'font.size': 38, 'axes.titlesize': 55, 'axes.labelsize': 51,
                         'xtick.labelsize': 38, 'ytick.labelsize': 38, 'legend.fontsize': 42})
    fits = []
    panels = []
    for key, label, n, lower, filename in specs:
        edges = np.linspace(lower, 1, 11)
        table = summarize(connection, read_matrix(data / filename, n), edges)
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
