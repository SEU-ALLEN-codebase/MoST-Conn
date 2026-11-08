"""基因、空间、ontology及形态学四个维度分箱内非零连接的百分比及按每个分箱样本量 n 加权的线性拟合。

依赖：numpy、pandas、matplotlib。直接运行即可，路径在 main() 中配置。
排除对角线，保留两个方向：A→B 和 B→A 分别作为一条脑区对记录。
百分比 = 区间内 connection != 0 的记录数 / 区间内全部记录数 * 100。
空间与拓扑维度使用185个脑区；形态学使用按名称提取的109脑区子矩阵。
形态学先按 (x+1)/2 从[-1,1]归一化到[0,1]。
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
    # 保留原始分箱坐标、weighted 拟合及全局 log(n) 散点面积编码。
    palette = {
        'gene': ('Transcriptomic', '#C99A16', '#EBCB66'),
        'spatial': ('Spatial', '#549D80', '#A4D3BD'),
        'ontology': ('Ontological', '#8881C5', '#C2BDEB'),
        'morphology': ('Morphological', '#609CD0', '#B0D1EF'),
    }
    counts = np.concatenate([
        table.loc[table.n_total_pairs > 0, 'n_total_pairs'].to_numpy(dtype=float)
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
            valid = table.loc[table.nonzero_percentage.notna()]
            log_n = np.log(valid.n_total_pairs.to_numpy(dtype=float))
            sizes = (35 + 165 * (log_n-log_min)/(log_max-log_min)
                     if log_max > log_min else np.full(len(valid), 117.5))
            # NaN 保留在折线序列中，避免跨越空箱连接。
            ax.plot(table.midpoint, table.nonzero_percentage, color=color, lw=2, zorder=2)
            ax.scatter(valid.midpoint, valid.nonzero_percentage, s=sizes, color=color,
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
               ylabel='Nonzero connectivity (%)', title='Nonzero connectivity across four dimensions')
        ax.set_xticks(np.linspace(0, 1, 11))
        ax.margins(y=.12)
        ax.set_ylim(bottom=40.)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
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
        ax.text(1.03, .58, 'Marker area: scaled log(n)\nn = all region pairs per bin',
                transform=ax.transAxes, va='top', fontsize=15, linespacing=1.6)
        fig.subplots_adjust(left=.10, right=.69, bottom=.13, top=.90)
        fig.savefig(destination.with_name(destination.stem + '_preview.png'), dpi=120)
        fig.savefig(destination, dpi=600)
        plt.close(fig)


def main():
    # 修改此目录即可切换输入位置；输出默认保存在本脚本旁边。
    data = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA')
    output = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/multidimensional') / 'four_dimensions_percentage_600dpi'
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
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 34, 'axes.titlesize': 50, 'axes.labelsize': 46,
                         'xtick.labelsize': 34, 'ytick.labelsize': 34, 'legend.fontsize': 38})
    records = []
    panels = []
    for key, label, n, lower, filename in specs:
        grouping = read_matrix(data / filename, n)
        if key == 'morphology':
            grouping = (grouping + 1.0) / 2.0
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
