#!/usr/bin/env python3
"""Plot connected-pair centroids by structure with arrows to strongly connected-pair centroids.
Configure axis ranges and ticks after plotting; exclude diagonal entries from both means. Strong
connections exceed the full-matrix mean + 3SD (ddof=0); count directed entries separately. Read
raw matrices directly without generated summaries or other plotting scripts. Edit absolute
matrix, anatomy and output paths in main().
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
REGION_LABEL_SIZE = 52
TITLE_SIZE = 80
TICK_SIZE = 63

VERSIONS = ('positive', 'strong')
STRUCTURES = {
    'Cerebral cortex': ('Isocortex', 'OLF', 'HPF', 'CTXsp'),
    'Cerebral nuclei': ('STR', 'PAL'),
    'Interbrain & Midbrain': ('TH', 'HY', 'MB'),
    'Hindbrain & Cerebellum': ('P', 'MY', 'CBX', 'CBN'),
}
STRUCTURE_COLORS = dict(zip(STRUCTURES, ('#477ba4', '#65936a', '#a478aa', '#c28b52')))
REGION_STRUCTURE = {region: name for name, regions in STRUCTURES.items() for region in regions}
GENE_REFERENCE = .817


def marker_area(n, max_count):
    # Compress area differences by 5%, anchored at the largest plotted point.
    return 300 + 1.2 * (0.95 * np.asarray(n) + 0.05 * max_count)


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

def collect(conn, values, groups, gene=False):
    threshold = float(conn.to_numpy().mean() + 3 * conn.to_numpy().std(ddof=0))
    distributions = {v: {} for v in VERSIONS}
    records = []
    # ALL summarizes all off-diagonal entries, including inter-structure connections.
    for category, members in list(groups.items()) + [('ALL', conn.index.tolist())]:
        c = conn.loc[members, members].to_numpy()
        y = values.loc[members, members].to_numpy()
        eligible = ~np.eye(len(members), dtype=bool)
        masks = {'positive': eligible & (c > 0),
                 'strong': eligible & (c > threshold)}
        for version, mask in masks.items():
            data = y[mask]
            if category != 'ALL':
                distributions[version][category] = data
            records.append(dict(version=version, BSTRUCTS13=category, region_count=len(members),
                                eligible_pair_count=int(eligible.sum()), pair_count=len(data),
                                diagonal_pair_count=int(np.diag(mask).sum()),
                                mean=float(data.mean()) if len(data) else np.nan,
                                mean_log=float(np.log(data).mean()) if not gene and len(data) and np.all(data > 0) else np.nan,
                                std=float(data.std()) if len(data) else np.nan,
                                median=float(np.median(data)) if len(data) else np.nan,
                                minimum=float(data.min()) if len(data) else np.nan,
                                maximum=float(data.max()) if len(data) else np.nan))
    return distributions, pd.DataFrame(records), threshold


def correlation_statistics(frame):
    x, y = frame.mean_ln_connectivity.to_numpy(), frame.mean_correlation.to_numpy()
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


def draw(ax, connected, strong, result, threshold):
    from matplotlib.lines import Line2D
    from matplotlib.colors import to_rgb
    raw_threshold = threshold
    threshold = float(np.log(raw_threshold))
    all_x = np.r_[connected.mean_ln_connectivity, strong.mean_ln_connectivity, threshold]
    all_y = np.r_[connected.mean_correlation, strong.mean_correlation, GENE_REFERENCE]
    span = max(float(np.ptp(all_x)), .01)
    xlim = (all_x.min()-.10*span, all_x.max()+.16*span)
    ylim = (min(all_y.min()-.12, .76), 1.08)
    ax.set_facecolor('white')
    ax.axvline(threshold, color='#e76f51', ls='--', lw=4.5, zorder=1)
    ax.axhline(GENE_REFERENCE, color='#333333', ls='--', lw=4.5, zorder=1)
    labels = []
    radii = {}
    for row in connected.itertuples():
        color = STRUCTURE_COLORS[REGION_STRUCTURE[row.BSTRUCTS13]]
        area = float(marker_area(row.eligible_pair_count_connectivity, connected.eligible_pair_count_connectivity.max()))
        ax.scatter(row.mean_ln_connectivity, row.mean_correlation, s=area,
                   facecolor=color, edgecolor='#333333', linewidth=1.5, zorder=5)
        labels.append((row.BSTRUCTS13, row.mean_ln_connectivity, row.mean_correlation))
        radii[row.BSTRUCTS13] = np.sqrt(area)/2 + 3
        target = strong[strong.BSTRUCTS13 == row.BSTRUCTS13]
        if target.empty:
            continue
        end = target.iloc[0]
        # Color by the change in transcriptomic similarity (vertical direction).
        delta = end.mean_correlation - row.mean_correlation
        arrow_color = '#d6604d' if delta > 0 else '#4393c3' if delta < 0 else '#888888'
        ax.annotate('', xy=(end.mean_ln_connectivity, end.mean_correlation),
                    xytext=(row.mean_ln_connectivity, row.mean_correlation),
                    arrowprops=dict(arrowstyle='-|>', color=arrow_color, lw=4.5, alpha=.45,
                                    mutation_scale=25, shrinkA=np.sqrt(area)/2+1, shrinkB=15),
                    zorder=2)
        ax.scatter(end.mean_ln_connectivity, end.mean_correlation, s=600,
                   facecolor='white', edgecolor=tuple(v*.65 for v in to_rgb(color)), linewidth=4.2, zorder=4)
    ax._strong_endpoints = list(zip(strong.mean_ln_connectivity, strong.mean_correlation))
    ax._region_labels = labels
    ax._point_radii = radii
    ax.set(xlim=xlim, ylim=ylim, xlabel='Mean ln(connectivity strength)',
           ylabel='Mean transcriptomic similarity')
    ax.set_title('Connected pairs: shifts to\nstrongly connected centroids', pad=125)
    text = (f"$r$ = {result['pearson_r']:.3f}"
            if result['pearson_r'] is not None else 'Pearson unavailable')
    ax.text(0, 1.025, text, transform=ax.transAxes, fontsize=FONT_SIZE, va='bottom')
    # ax.text(.99, 1.025, f"Connectivity threshold = {threshold:.3f}",
    #         transform=ax.transAxes, fontsize=44, ha='right', va='bottom')
    # ax.text(.012, GENE_REFERENCE, 'Transcriptomic threshold = 0.817',
    #         transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=44,
    #         bbox=dict(facecolor='white', edgecolor='none', alpha=.8))
    for left, top, text in (
        (True, True, 'High similarity | Low strength'),
        (False, True, 'High similarity |\nHigh strength'),
        (True, False, 'Low similarity | Low strength'),
        (False, False, 'Low similarity |\nHigh strength')):
        xpos = (xlim[0]+threshold)/2 if left else (threshold+xlim[1])/2
        ypos = ylim[1]-.008 if top else ylim[0]+.008
        ax.text(xpos, ypos, text, ha='center', va='top' if top else 'bottom',
                fontsize=55, color='#555555', zorder=1)
    state_handles = [Line2D([], [], marker='o', linestyle='', color='#555555', markersize=18 * 1.5,
                            label='Connected centroid'),
                     Line2D([], [], marker='o', linestyle='', markeredgecolor='#333333', markeredgewidth=3,
                            markerfacecolor='white', markersize=25 * 1.5, label='Strong centroid')]
    ax.legend(handles=state_handles, loc='upper left', bbox_to_anchor=(.005, .29),
              fontsize=49, frameon=False, labelspacing=.25)
    ax.text(.02, .14, 'Arrows: Connected → Strong',
            transform=ax.transAxes, fontsize=44, va='top')
    ax.spines[['top', 'right']].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(3 * 1.75)
    ax.tick_params(axis='both', width=2.5, length=9, pad=10)
    ax.grid(False)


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
        obstacles = [t.get_window_extent(renderer).padded(5 * scale) for t in ax.texts if t.get_text()]
        if ax.get_legend() is not None:
            obstacles.append(ax.get_legend().get_window_extent(renderer).padded(5 * scale))
        points = [(name, ax.transData.transform((x, y)), (x, y))
                  for name, x, y in ax._region_labels]
        point_boxes = [Bbox.from_bounds(pt[0]-ax._point_radii[name]*scale, pt[1]-ax._point_radii[name]*scale,
                                       2*ax._point_radii[name]*scale, 2*ax._point_radii[name]*scale)
                       for name, pt, _ in points]
        for xy in ax._strong_endpoints:
            pt = ax.transData.transform(xy)
            point_boxes.append(Bbox.from_bounds(pt[0]-16*scale, pt[1]-16*scale, 32*scale, 32*scale))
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


def main():
    # Edit absolute paths directly; no root-directory variable or command-line arguments.
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    correlation_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv')
    anatomy_config_path = Path('/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py')
    anatomy_tree_path = Path('/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json')
    output_dir = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/13')
    conn = read_matrix(connectivity_path)
    corr = read_matrix(correlation_path)
    if set(conn.index) != set(corr.index):
        raise ValueError('连接与基因矩阵必须包含相同脑区。')
    corr = corr.loc[conn.index, conn.index]
    groups = load_groups(conn.index, anatomy_config_path, anatomy_tree_path)
    _, cs, threshold = collect(conn, conn, groups)
    _, gs, gene_threshold = collect(conn, corr, groups, gene=True)
    assert threshold == gene_threshold
    merged = cs.merge(gs, on=['version', 'BSTRUCTS13', 'region_count'],
                      suffixes=('_connectivity', '_correlation'), validate='one_to_one')
    merged = merged[~merged.BSTRUCTS13.isin(['ALL', 'Unknown', 'Other'])].copy()
    merged['included_in_scatter'] = np.isfinite(merged.mean_connectivity) & np.isfinite(merged.mean_correlation)
    merged['mean_ln_connectivity'] = merged.mean_log_connectivity
    frames = {v: merged[(merged.version == v) & merged.included_in_scatter].copy() for v in VERSIONS}
    valid = merged[merged.included_in_scatter]
    if valid.empty:
        raise ValueError('没有同时具备连接均值和基因均值的大区。')
    connected, strong = frames['positive'], frames['strong']
    result = correlation_statistics(connected)
    output = output_dir
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'savefig.facecolor': 'white', 'savefig.transparent': False, 'font.family': 'DejaVu Sans', 'font.size': FONT_SIZE,
                         'axes.titlesize': TITLE_SIZE, 'axes.labelsize': FONT_SIZE,
                         'xtick.labelsize': TICK_SIZE, 'ytick.labelsize': TICK_SIZE})
    fig, ax = plt.subplots(figsize=(32, 22))
    draw(ax, connected, strong, result, threshold)
    fig.subplots_adjust(left=.115, right=.97, bottom=.12, top=.78)
    place_labels(fig, [ax])
    for suffix, dpi in (('.png', 600), ('_preview.png', 100), ('.pdf', 100)):
        fig.savefig(output / ('connectivity_vs_correlation_connected_shifts' + suffix), dpi=dpi)
    plt.close(fig)
    merged.to_csv(output / 'connectivity_vs_correlation_summary.csv', index=False)
    metadata = dict(connectivity_input=str(connectivity_path), correlation_input=str(correlation_path),
                    connectivity_diagonal_included=False, gene_diagonal_excluded=True,
                    strong_threshold=threshold, threshold_definition='Full connectivity mean + 3 SD, ddof=0',
                    plotted_threshold=float(np.log(threshold)),
                    x_definition='Arithmetic mean of ln(C) within each pair group; masks applied to raw C',
                    gene_reference=GENE_REFERENCE, directed_pairs=True, statistics=result,
                    marker_area='300 + 1.2 * (0.95 * eligible pair count + 0.05 * maximum plotted eligible pair count), pt^2',
                    structure_colors=STRUCTURE_COLORS,
                    centroid_definition='Arithmetic mean of ln(C) and arithmetic mean of gene correlation on the same raw-connectivity pair mask',
                    strong_endpoint='Fixed-size hollow marker; not a separate scatter analysis',
                    missing_strong=connected.loc[~connected.BSTRUCTS13.isin(strong.BSTRUCTS13), 'BSTRUCTS13'].tolist())
    (output / 'connectivity_vs_correlation_statistics.json').write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(metadata, indent=2, allow_nan=False))
    print(f'Output: {output.resolve()}')


if __name__ == '__main__':
    main()

