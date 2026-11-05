#!/usr/bin/env python3
"""各大区内部非零连接百分比与平均基因相似性的散点图。

横轴 = 100 * count(C_ij != 0, i != j) / [n * (n - 1)]。
纵轴 = mean(G_ij, i != j)，包括连接为零的脑区对。
沿用原脚本的有向计数：i→j 和 j→i 分别计数，两个轴均排除对角线。
不足两个脑区的大区不绘制；ALL、Unknown、Other 不参与散点和回归。
直接运行即可生成 PNG、汇总 CSV 和统计 JSON；可在 main() 修改路径。
脚本独立运行，不依赖原绘图脚本。依赖 numpy/pandas/scipy/matplotlib。
"""
import json
import ast
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats

FONT_SIZE = 44
TITLE_SIZE = 54
TICK_SIZE = 42
STRUCTURES = {
    'Cerebral cortex': ('Isocortex', 'OLF', 'HPF', 'CTXsp'),
    'Cerebral nuclei': ('STR', 'PAL'),
    'Interbrain & Midbrain': ('TH', 'HY', 'MB'),
    'Hindbrain & Cerebellum': ('P', 'MY', 'CBX', 'CBN'),
}
STRUCTURE_COLORS = dict(zip(STRUCTURES, ('#477ba4', '#65936a', '#a478aa', '#c28b52')))
REGION_STRUCTURE = {region: name for name, regions in STRUCTURES.items() for region in regions}


def marker_area(pair_count):
    # Area in pt^2: a visible minimum plus a linear count-dependent increment.
    return 300 + 1.2 * np.asarray(pair_count)


def read_matrix(path):
    df = pd.read_csv(path, index_col=0)
    if not df.index.is_unique or not df.columns.is_unique or set(df.index) != set(df.columns):
        raise ValueError(f'矩阵行列必须为相同且唯一的脑区标签: {path}')
    df = df.loc[df.index, df.index].astype(float)
    if df.empty or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f'矩阵为空或存在非有限值: {path}')
    return df

def load_groups(labels, anatomy_config_path, anatomy_tree_path):
    # 只读配置中的字面量和树，不导入无关的影像处理依赖。
    config = ast.parse(anatomy_config_path.read_text(encoding='utf-8-sig'))
    categories = next(ast.literal_eval(node.value) for node in config.body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'BSTRUCTS13' for t in node.targets))
    tree = json.loads(anatomy_tree_path.read_text(encoding='utf-8-sig'))
    anatomy = {item['acronym']: item for item in tree}
    groups = {name: [] for name in categories.values()}
    for region in labels:
        path = anatomy.get(region, {}).get('structure_id_path', [])
        category = next((categories[k] for k in reversed(path) if k in categories), 'Unknown')
        groups.setdefault(category, []).append(region)
    return groups

def correlation_statistics(frame):
    x, y = frame.nonzero_percentage.to_numpy(), frame.mean_correlation.to_numpy()
    result = dict(n=len(frame), pearson_r=None, pearson_p=None,
                  linear_fit=None)
    if len(x) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0:
        pearson = stats.pearsonr(x, y)
        result.update(pearson_r=float(pearson.statistic), pearson_p=float(pearson.pvalue))
    if len(x) >= 2 and np.ptp(x) > 0:
        fit = stats.linregress(x, y)
        result['linear_fit'] = dict(
            method='ordinary least squares; equal weight per structure',
            slope=float(fit.slope), intercept=float(fit.intercept),
            r_squared=float(fit.rvalue ** 2) if np.ptp(y) > 0 else None,
            p_value=float(fit.pvalue) if np.isfinite(fit.pvalue) else None,
            slope_stderr=float(fit.stderr) if np.isfinite(fit.stderr) else None)
    return result


def data_axis(values):
    if values.empty:
        return (0., 1.), np.linspace(0., 1., 6)
    lo, hi = float(values.min()), float(values.max())
    margin = max(hi - lo, .01) * .17
    limits = (lo - margin, hi + margin)
    ticks = MaxNLocator(nbins=7).tick_values(*limits)
    return limits, ticks[(ticks >= limits[0]) & (ticks <= limits[1])]


def draw(ax, frame, result, subtitle, color, xlim, ylim, xticks, yticks):
    x, y = frame.nonzero_percentage.to_numpy(), frame.mean_correlation.to_numpy()
    colors = [STRUCTURE_COLORS[REGION_STRUCTURE[k]] for k in frame.BSTRUCTS13]
    sizes = marker_area(frame.eligible_pair_count.to_numpy())
    ax.scatter(x, y, s=sizes, c=colors, edgecolors='#333333', linewidths=1.3, alpha=.9, zorder=3)
    ax._point_radii = dict(zip(frame.BSTRUCTS13, np.sqrt(sizes)/2 + 3))
    ax._region_labels = list(zip(frame.BSTRUCTS13, x, y))
    if result['pearson_r'] is not None:
        text = f"Pearson = {result['pearson_r']:.4f} (p = {result['pearson_p']:.4f})"
    else:
        text = 'Pearson correlation unavailable'
    fit = result['linear_fit']
    if fit is not None:
        fit_x = np.linspace(x.min(), x.max(), 200)
        ax.plot(fit_x, fit['slope'] * fit_x + fit['intercept'],
                color='#333333', linewidth=3, linestyle='--', zorder=2)
        r_squared = f"{fit['r_squared']:.4f}" if fit['r_squared'] is not None else 'N/A'
        text += (f"\nLinear fit: y = {fit['slope']:.5f}x {fit['intercept']:+.4f}"
                 f";  R² = {r_squared}")
    from matplotlib.lines import Line2D
    color_handles = [Line2D([], [], marker='o', linestyle='', markersize=21,
                           markerfacecolor=c, markeredgecolor='#333333', label=name)
                     for name, c in STRUCTURE_COLORS.items()]
    color_legend = ax.legend(handles=color_handles, title='Major structures',
                            loc='upper left', bbox_to_anchor=(1.02, 1.0),
                            fontsize=38, title_fontsize=40, frameon=False, labelspacing=.8)
    ax.add_artist(color_legend)
    count_examples = (10, 100, 500, 1000)
    size_handles = [ax.scatter([], [], s=float(marker_area(n)), color='#999999',
                              edgecolors='#333333', label=f'{n:,}') for n in count_examples]
    size_legend = ax.legend(handles=size_handles, title='Intra-structure pairs',
                           loc='upper left', bbox_to_anchor=(1.02, .52),
                           fontsize=38, title_fontsize=40, frameon=False, labelspacing=1.0)
    ax.add_artist(size_legend)
    ax.text(.98, .03, text, transform=ax.transAxes, ha='right', va='bottom', fontsize=FONT_SIZE)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set(xlim=xlim, ylim=ylim,
           xlabel='Nonzero connectivity (%)', ylabel='Transcriptomic similarity',
           title='Intra-structure connectivity  density vs transcriptomic similarity')
    ax.set_title(ax.get_title(), y=1.07, pad=20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(3)
    ax.spines['left'].set_bounds(ylim[0], 1.)
    ax.spines['bottom'].set_bounds(xlim[0], 100.)
    ax.tick_params(axis='both', width=2.5, length=9, pad=10)
    ax.grid(False)
    ax.set_axisbelow(True)


def place_labels(fig, axes):
    """按最终渲染的文字边界避让标签、散点、统计框和图例，不缩小字号。"""
    from matplotlib.transforms import Bbox
    from matplotlib.font_manager import FontProperties
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    font = FontProperties(family='DejaVu Sans', size=FONT_SIZE)
    scale = fig.dpi / 72
    for ax in axes:
        obstacles = [t.get_window_extent(renderer).padded(5 * scale) for t in ax.texts]
        if ax.get_legend() is not None:
            obstacles.append(ax.get_legend().get_window_extent(renderer).padded(5 * scale))
        points = [(name, ax.transData.transform((x, y)), (x, y))
                  for name, x, y in ax._region_labels]
        point_boxes = [Bbox.from_bounds(pt[0]-ax._point_radii[name]*scale,
                                       pt[1]-ax._point_radii[name]*scale,
                                       2*ax._point_radii[name]*scale, 2*ax._point_radii[name]*scale)
                       for name, pt, _ in points]
        labels = []
        boundary = ax.get_window_extent(renderer)
        # 长标签优先，短标签更容易找到空位。
        for name, point, original in sorted(points, key=lambda item: -len(item[0])):
            width, height, descent = renderer.get_text_width_height_descent(name, font, ismath=False)
            height = max(height + descent, FONT_SIZE * scale)
            selected = None
            for radius in range(0, 241, 8):
                for angle in (0, 45, -45, 90, -90, 135, -135, 180):
                    theta = np.deg2rad(angle)
                    dx, dy = np.cos(theta), np.sin(theta)
                    cx = point[0] + dx * (width / 2 + (10 + radius) * scale)
                    cy = point[1] + dy * (height / 2 + (10 + radius) * scale)
                    box = Bbox.from_bounds(cx-width/2-4*scale, cy-height/2-4*scale,
                                           width+8*scale, height+8*scale)
                    if (box.x0 < boundary.x0 or box.x1 > boundary.x1
                            or box.y0 < boundary.y0 or box.y1 > boundary.y1):
                        continue
                    if any(box.overlaps(other) for other in obstacles + point_boxes):
                        continue
                    selected = (cx, cy, box)
                    break
                if selected is not None:
                    break
            if selected is None:
                raise RuntimeError(f'无法为 {name} 安排无重叠标签，请增大画布。')
            cx, cy, box = selected
            location = ax.transData.inverted().transform((cx, cy))
            label = ax.text(*location, name, fontsize=FONT_SIZE, ha='center', va='center', zorder=5)
            ax.annotate('', xy=original, xytext=location,
                        arrowprops=dict(arrowstyle='-', color='#888888', lw=.7,
                                        shrinkA=10, shrinkB=ax._point_radii[name]), zorder=2)
            labels.append(label)
            obstacles.append(box)
        fig.canvas.draw()
        bounds = [label.get_window_extent(fig.canvas.get_renderer()) for label in labels]
        if any(a.overlaps(b) for i, a in enumerate(bounds) for b in bounds[i+1:]):
            raise RuntimeError('渲染后的标签仍有重叠。')


def summarize(conn, corr, groups):
    records = []
    for category, members in groups.items():
        c = conn.loc[members, members].to_numpy()
        g = corr.loc[members, members].to_numpy()
        mask = ~np.eye(len(members), dtype=bool)
        total = int(mask.sum())
        nonzero = int(np.count_nonzero(c[mask]))
        records.append(dict(
            BSTRUCTS13=category, region_count=len(members),
            eligible_pair_count=total, nonzero_pair_count=nonzero,
            nonzero_percentage=100.0 * nonzero / total if total else np.nan,
            mean_correlation=float(g[mask].mean()) if total else np.nan,
            included_in_scatter=total > 0 and category not in ('ALL', 'Unknown', 'Other')))
    return pd.DataFrame(records)


def main():
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    correlation_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv')
    anatomy_config_path = Path('/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py')
    anatomy_tree_path = Path('/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json')
    output_dir = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA')
    conn, corr = read_matrix(connectivity_path), read_matrix(correlation_path)
    if set(conn.index) != set(corr.index):
        raise ValueError('连接与基因矩阵必须包含相同脑区。')
    corr = corr.loc[conn.index, conn.index]
    groups = load_groups(conn.index, anatomy_config_path, anatomy_tree_path)
    summary = summarize(conn, corr, groups)
    frame = summary[summary.included_in_scatter].copy()
    if frame.empty:
        raise ValueError('没有包含至少两个脑区的有效大区。')
    result = correlation_statistics(frame)
    xlim, xticks = data_axis(frame.nonzero_percentage)
    xlim = (max(0., float(frame.nonzero_percentage.min()) - 2.5), min(103., xlim[1]))
    xticks = xticks[(xticks >= max(0., xlim[0])) & (xticks <= min(100., xlim[1]))]
    if xlim[0] <= 100 <= xlim[1]:
        xticks = np.unique(np.append(xticks, 100.))
    ylim, yticks = data_axis(frame.mean_correlation)
    ylim = (ylim[0], 1.)
    yticks = MaxNLocator(nbins=7).tick_values(*ylim)
    yticks = np.unique(np.append(yticks[(yticks >= ylim[0]) & (yticks <= 1.)], 1.))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FONT_SIZE,
                         'axes.titlesize': TITLE_SIZE, 'axes.labelsize': FONT_SIZE,
                         'xtick.labelsize': TICK_SIZE, 'ytick.labelsize': TICK_SIZE})
    fig, ax = plt.subplots(figsize=(36, 16))
    draw(ax, frame, result, 'Gene mean: all internal pairs; directed pairs; diagonal excluded',
         '#479bbd', xlim, ylim, xticks, yticks)
    from matplotlib.ticker import PercentFormatter
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    fig.subplots_adjust(left=.08, right=.70, bottom=.15, top=.83)
    place_labels(fig, [ax])
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / 'nonzero_percentage_vs_gene_similarity.png', dpi=600)
    fig.savefig(output_dir / 'nonzero_percentage_vs_gene_similarity_preview.png', dpi=100)
    fig.savefig(output_dir / 'nonzero_percentage_vs_gene_similarity.pdf')
    plt.close(fig)
    summary.to_csv(output_dir / 'nonzero_percentage_vs_gene_similarity_summary.csv', index=False)
    metadata = dict(connectivity_input=str(connectivity_path), correlation_input=str(correlation_path),
                    anatomy_config=str(anatomy_config_path), anatomy_tree=str(anatomy_tree_path),
                    x_definition='100 * count(C_ij != 0 and i != j) / (n * (n - 1))',
                    y_definition='mean(G_ij for all i != j), including pairs with C_ij = 0',
                    directed_pairs=True, diagonal_excluded=True, statistics=result,
                    marker_size_definition='area in pt^2 = 300 + 1.2 * eligible_pair_count',
                    structure_colors=STRUCTURE_COLORS,
                    excluded=summary.loc[~summary.included_in_scatter, 'BSTRUCTS13'].tolist())
    (output_dir / 'nonzero_percentage_vs_gene_similarity_statistics.json').write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    print(frame.to_string(index=False))
    print(json.dumps(result, indent=2))
    print(f'Output: {output_dir / "nonzero_percentage_vs_gene_similarity.png"}')


if __name__ == '__main__':
    main()
