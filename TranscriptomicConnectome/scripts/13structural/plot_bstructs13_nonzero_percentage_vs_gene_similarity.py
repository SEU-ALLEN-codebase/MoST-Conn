#!/usr/bin/env python3
"""Plot intra-structure nonzero connectivity percentage against mean gene similarity. y = 100 *
count(C_ij != 0, i != j) / [n * (n - 1)]; x = mean(G_ij, i != j), using all intra-structure off-
diagonal pairs. Count reciprocal directions separately. Use the 13 recognized structures;
exclude ALL, Unknown and Other from scatter and correlation analyses. Run directly for PNG,
summary CSV and statistics JSON; configure paths in main(). Standalone dependencies: numpy,
pandas, scipy, matplotlib.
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

FONT_SIZE = 66
REGION_LABEL_SIZE = 54
TITLE_SIZE = 78
TICK_SIZE = 64
STRUCTURES = {
    'Cerebral cortex': ('Isocortex', 'OLF', 'HPF', 'CTXsp'),
    'Cerebral nuclei': ('STR', 'PAL'),
    'Interbrain & Midbrain': ('TH', 'HY', 'MB'),
    'Hindbrain & Cerebellum': ('P', 'MY', 'CBX', 'CBN'),
}
STRUCTURE_COLORS = dict(zip(STRUCTURES, ('#477ba4', '#65936a', '#a478aa', '#c28b52')))
REGION_STRUCTURE = {region: name for name, regions in STRUCTURES.items() for region in regions}


def marker_area(pair_count, max_count):
    # Compress area differences by 5%, anchored at the largest plotted point.
    return 300 + 1.2 * (0.95 * np.asarray(pair_count) + 0.05 * max_count)


def read_matrix(path):
    df = pd.read_csv(path, index_col=0)
    if not df.index.is_unique or not df.columns.is_unique or set(df.index) != set(df.columns):
        raise ValueError(f'矩阵行列必须为相同且唯一的脑区标签: {path}')
    df = df.loc[df.index, df.index].astype(float)
    if df.empty or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f'矩阵为空或存在非有限值: {path}')
    return df

def load_groups(labels, anatomy_config_path, anatomy_tree_path):
    # Read only configuration literals and the tree, avoiding unrelated imaging dependencies.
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
    result = dict(n=len(frame), pearson_r=None, pearson_p=None)
    if len(x) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0:
        pearson = stats.pearsonr(x, y)
        result.update(pearson_r=float(pearson.statistic), pearson_p=float(pearson.pvalue))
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
    max_count = frame.eligible_pair_count.max()
    sizes = marker_area(frame.eligible_pair_count.to_numpy(), max_count)
    ax.scatter(x, y, s=sizes, c=colors, edgecolors='#333333', linewidths=1.3, alpha=.9, zorder=3)
    ax._point_radii = dict(zip(frame.BSTRUCTS13, np.sqrt(sizes)/2 + 3))
    ax._region_labels = list(zip(frame.BSTRUCTS13, x, y))
    if result['pearson_r'] is not None:
        text = f"$r$ = {result['pearson_r']:.3f}"
    else:
        text = 'Pearson correlation unavailable'
    # Keep the regression line; show only Pearson r in the statistical annotation.
    if len(x) >= 2 and np.ptp(x) > 0:
        fit = stats.linregress(x, y)
        fit_x = np.linspace(x.min(), x.max(), 200)
        ax.plot(fit_x, fit.slope * fit_x + fit.intercept,
                color='#333333', linewidth=3, linestyle='--', zorder=2)
    from matplotlib.lines import Line2D
    color_handles = [Line2D([], [], marker='o', linestyle='', markersize=30 * 1.5,
                           markerfacecolor=c, markeredgecolor='#333333', label=name)
                     for name, c in STRUCTURE_COLORS.items()]
    color_legend = ax.legend(handles=color_handles, title='Major structures',
                            loc='upper left', bbox_to_anchor=(1.02, 1.0),
                            fontsize=58, title_fontsize=62, frameon=False, labelspacing=.8)
    ax.add_artist(color_legend)
    count_examples = (10, 100, 500, 1000)
    size_handles = [ax.scatter([], [], s=float(marker_area(n, max_count)) * 1.5**2, color='#999999',
                              edgecolors='#333333', label=f'{n:,}') for n in count_examples]
    size_legend = ax.legend(handles=size_handles, title='Intra-structure pairs',
                           loc='upper left', bbox_to_anchor=(1.02, .47),
                           fontsize=58, title_fontsize=62, frameon=False, labelspacing=1.0)
    ax.add_artist(size_legend)
    ax.text(.98, .03, text, transform=ax.transAxes, ha='right', va='bottom', fontsize=FONT_SIZE)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set(xlim=xlim, ylim=ylim,
           xlabel='Nonzero connectivity (%)', ylabel='Transcriptomic similarity',
           title='Intra-structure connectivity  density vs transcriptomic similarity')
    ax.set_title(ax.get_title(), x=.65, y=1.07, pad=20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(3 * 1.75)
    ax.spines['left'].set_bounds(ylim[0], 1.)
    ax.spines['bottom'].set_bounds(xlim[0], 100.)
    ax.tick_params(axis='both', width=2.5, length=9, pad=10)
    ax.grid(False)
    ax.set_axisbelow(True)


def place_labels(fig, axes):
    """Place labels using rendered text bounds, avoiding points, statistics and the legend without
    reducing font sizes.
    """
    from matplotlib.transforms import Bbox
    from matplotlib.font_manager import FontProperties
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    font = FontProperties(family='DejaVu Sans', size=REGION_LABEL_SIZE)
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
        # Place long labels first, then find free positions for shorter labels.
        for name, point, original in sorted(points, key=lambda item: -len(item[0])):
            width, height, descent = renderer.get_text_width_height_descent(name, font, ismath=False)
            height = max(height + descent, REGION_LABEL_SIZE * scale)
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
            label = ax.text(*location, name, fontsize=REGION_LABEL_SIZE, ha='center', va='center', zorder=5)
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
    fig, ax = plt.subplots(figsize=(40, 20))
    draw(ax, frame, result, 'Gene mean: all internal pairs; directed pairs; diagonal excluded',
         '#479bbd', xlim, ylim, xticks, yticks)
    from matplotlib.ticker import PercentFormatter
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    fig.subplots_adjust(left=.10, right=.66, bottom=.15, top=.83)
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
                    marker_size_definition='area in pt^2 = 300 + 1.2 * (0.95 * eligible_pair_count + 0.05 * maximum plotted eligible_pair_count); legend diameter scaled by 1.5',
                    structure_colors=STRUCTURE_COLORS,
                    excluded=summary.loc[~summary.included_in_scatter, 'BSTRUCTS13'].tolist())
    (output_dir / 'nonzero_percentage_vs_gene_similarity_statistics.json').write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    print(frame.to_string(index=False))
    print(json.dumps(result, indent=2))
    print(f'Output: {output_dir / "nonzero_percentage_vs_gene_similarity.png"}')


if __name__ == '__main__':
    main()
