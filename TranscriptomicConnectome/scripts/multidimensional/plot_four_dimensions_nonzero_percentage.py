"""基因、空间、ontology及形态学四个维度分箱内非零连接的百分比及按每个分箱样本量 n 加权的线性拟合。

依赖：numpy、pandas、matplotlib。直接运行即可，路径在 main() 中配置。
排除对角线，保留两个方向：A→B 和 B→A 分别作为一条脑区对记录。
百分比 = 区间内 connection != 0 的记录数 / 区间内全部记录数 * 100。
空间与拓扑维度使用185个脑区；形态学使用按名称提取的109脑区子矩阵。
十个等宽分箱左闭右开，最后一箱包含右端点；空箱不参与拟合。
输出一张四维度600 DPI PNG和一张预览PNG、四个分箱统计CSV及一个拟合参数CSV。
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def read_matrix(path, expected_n):
    frame = pd.read_csv(path, index_col=0)
    if frame.shape != (expected_n, expected_n):
        raise ValueError(f'{path}: expected {expected_n} x {expected_n}, got {frame.shape}')
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f'{path}: duplicate region names')
    if set(frame.index) != set(frame.columns):
        raise ValueError(f'{path}: row and column region names differ')
    frame = frame.loc[frame.index, frame.index].astype(float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f'{path}: matrix contains NaN or infinite values')
    return frame


def summarize(connection, grouping, edges):
    labels = grouping.index
    missing = labels.difference(connection.index)
    if len(missing):
        raise ValueError(f'Regions missing from connectivity: {missing.tolist()}')
    mask = ~np.eye(len(labels), dtype=bool)
    strengths = connection.loc[labels, labels].to_numpy()[mask]
    values = grouping.loc[labels, labels].to_numpy()[mask]
    if np.any(values < edges[0] - 1e-12) or np.any(values > edges[-1] + 1e-12):
        raise ValueError('Grouping values lie outside the configured bin range')
    values = np.clip(values, edges[0], edges[-1])
    n_bins = len(edges) - 1
    ids = np.minimum(np.searchsorted(edges, values, side='right') - 1, n_bins - 1)
    rows = []
    for i in range(n_bins):
        selected = ids == i
        total = int(selected.sum())
        nonzero = int(np.count_nonzero(strengths[selected]))
        rows.append(dict(
            lower=edges[i], upper=edges[i + 1],
            midpoint=(edges[i] + edges[i + 1]) / 2,
            n_total_pairs=total, n_nonzero_pairs=nonzero, n_zero_pairs=total - nonzero,
            nonzero_percentage=100 * nonzero / total if total else np.nan,
            grouping_sd=float(values[selected].std(ddof=1)) if total > 1 else np.nan,
            status='defined' if total else 'empty bin',
        ))
    table = pd.DataFrame(rows)
    assert table.n_total_pairs.sum() == len(labels) * (len(labels) - 1)
    assert table.n_nonzero_pairs.sum() == np.count_nonzero(strengths)
    return table


def fit_bins(table):
    valid = table.loc[table.nonzero_percentage.notna()]
    fit = dict(n_valid_bins=len(valid), slope=np.nan, intercept=np.nan, r_squared=np.nan)
    if len(valid) >= 2:
        x = valid.midpoint.to_numpy()
        y = valid.nonzero_percentage.to_numpy()
        weights = valid.n_total_pairs.to_numpy(dtype=float)
        # polyfit 的 w 乘于残差，故 sqrt(n) 对应最小化 sum(n * residual**2)。
        slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(weights))
        residual = np.sum(weights * (y - (slope * x + intercept)) ** 2)
        total = np.sum(weights * (y - np.average(y, weights=weights)) ** 2)
        fit.update(slope=slope, intercept=intercept,
                   r_squared=1 - residual / total if total > 0 else np.nan)
    return fit


def draw_plot(panels, destination):
    # n 为区间内全部脑区对数（包括连接为零者），四图共用 log(n) 尺度。
    # 将 log(n) 的全局范围映射到 60–1200 pt²，放大散点面积差异。
    counts = np.concatenate([table.loc[table.n_total_pairs > 0, 'n_total_pairs'].to_numpy(dtype=float)
                             for _, _, table, _, _ in panels])
    log_min, log_max = np.log(counts).min(), np.log(counts).max()
    fig, axes = plt.subplots(1, 4, figsize=(72.8, 15), sharey=True)
    for ax, (key, label, table, fit, edges) in zip(axes.flat, panels):
        if key in ('gene', 'topological'):
            if table.iloc[:2].n_total_pairs.sum() != 0:
                raise ValueError('Cannot hide the first two bins: they contain data')
            table, edges = table.iloc[2:], edges[2:]
        valid = table.loc[table.nonzero_percentage.notna()]
        log_n = np.log(valid.n_total_pairs.to_numpy(dtype=float))
        sizes = (60 + 1140 * (log_n - log_min) / (log_max - log_min)
                 if log_max > log_min else np.full(len(valid), 630.))
        ax.scatter(valid.midpoint, valid.nonzero_percentage, s=sizes,
                   linewidths=1.8, edgecolors='#246B9E', color='#246B9E',
                   label='Nonzero connectivity per bin', zorder=3)
        predicted = np.array([])
        if np.isfinite(fit['slope']):
            x = np.array([valid.midpoint.min(), valid.midpoint.max()])
            predicted = fit['slope'] * x + fit['intercept']
            ax.plot(x, predicted, color='#C75A23', lw=3.5,
                    label='Weighted linear fit')
        annotations = []
        for row in table.itertuples():
            if row.n_total_pairs:
                annotations.append(ax.annotate(
                    f'{row.n_nonzero_pairs:,}/{row.n_total_pairs:,}',
                    (row.midpoint, row.nonzero_percentage), xytext=(0, 18),
                    textcoords='offset points', ha='center', fontsize=28))
            else:
                ax.text(row.midpoint, .025, 'n=0', transform=ax.get_xaxis_transform(),
                        ha='center', fontsize=28, color='#68737D')
        ax.set(xlim=(edges[0], edges[-1]), ylim=(40., 75.))
        ax.set_yticks(np.arange(40., 76., 5.))
        ax.tick_params(axis='y', labelleft=True)
        ax.set_xlabel(label, labelpad=20)
        ax.set_xticks(edges)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        ax.spines[['left', 'bottom']].set_linewidth(2.5)
        ax.tick_params(axis='both', width=2.2, length=8, pad=9)
        ax.spines[['top', 'right']].set_visible(False)
        r2 = fit['r_squared']
        fit_text = f'Weighted $R^2$ = {r2:.4f}' if np.isfinite(r2) else 'Weighted $R^2$: undefined'
        fit_label = ax.text(.5, .97, fit_text, transform=ax.transAxes,
                            ha='center', va='top', color='#C75A23', fontsize=40)
        ax._count_annotations = annotations
        ax._fit_annotation = fit_label
    fig.suptitle('Nonzero connectivity across four dimensions', y=.985, fontsize=56)
    fig.supylabel('Nonzero connectivity (%)', x=.012, fontsize=46)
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
    # 修改此目录即可切换输入位置；输出默认保存在本脚本旁边。
    data_dir = Path(r'C:\Users\20463\Desktop\test')
    output = Path(__file__).resolve().parent / 'four_dimensions_percentage_600dpi'
    connection_path = data_dir / 'connectivity_bilateral_sum_filtered_1_185x185.csv'
    specs = [
        ('gene', 'Transcriptomic similarity', 185, 0,
         'brain_region_correlation_1_185x185.csv'),
        ('spatial', 'Spatial closeness', 185, 0,
         'spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv'),
        ('topological', 'Ontological similarity', 185, 0,
         'topological_similarity_185x185_normalized_diagonalmax.csv'),
        ('morphology', 'Morphological similarity', 109, -1,
         'region_pearson_corr_zscore_109x109.csv'),
    ]
    connection = read_matrix(connection_path, 185)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 34, 'axes.titlesize': 50, 'axes.labelsize': 46,
                         'xtick.labelsize': 34, 'ytick.labelsize': 34, 'legend.fontsize': 38})
    records = []
    panels = []
    for key, label, n, lower, filename in specs:
        grouping = read_matrix(data_dir / filename, n)
        edges = np.linspace(lower, 1, 11)
        table = summarize(connection, grouping, edges)
        fit = fit_bins(table)
        table.to_csv(output / f'{key}_nonzero_percentage_summary.csv',
                     index=False, encoding='utf-8-sig')
        panels.append((key, label, table, fit, edges))
        records.append(dict(dimension=key, n_regions=n, **fit))
        print(f'{key}: total={table.n_total_pairs.sum()}, '
              f'nonzero={table.n_nonzero_pairs.sum()}, R^2={fit["r_squared"]:.6f}')
    pd.DataFrame(records).to_csv(output / 'linear_fit_summary.csv',
                                 index=False, encoding='utf-8-sig')
    draw_plot(panels, output / 'four_dimensions_nonzero_percentage_weighted_linear.png')
    print(f'Output: {output}')


if __name__ == '__main__':
    main()
