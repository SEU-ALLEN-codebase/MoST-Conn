"""Standalone connectivity-category plot; configure paths and plotting in main(). Requires numpy,
pandas, scipy, matplotlib, seaborn. Match the main heatmap: DEV_ORDER anatomy order and within-
structure average-linkage clustering based on gene correlation. Calculate thresholds over all
raw entries; hide diagonals in the plot and exclude them from counts and percentages. Categorize
raw off-diagonal values without normalization or nonlinear transformation.
"""

import ast
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Use DejaVu Sans italic only for the count-symbol math text.
plt.rcParams.update({"mathtext.fontset": "dejavusans"})
from matplotlib.colors import BoundaryNorm, ListedColormap
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.optimize import minimize
from matplotlib.transforms import ScaledTranslation

ANATOMY_COLORS = {'CBN': '#f0f080', 'CBX': '#f0f080', 'CTXsp': '#8ada87', 'HPF': '#7ed04b', 'HY': '#e64438', 'Isocortex': '#70ff71', 'MB': '#ff64ff', 'MY': '#ff9bcd', 'OLF': '#9ad2bd', 'P': '#ff9b88', 'PAL': '#8599cc', 'STR': '#98d6f9', 'TH': '#ff7080'}


DEV_ORDER = [
    'Isocortex', 'OLF', 'HPF', 'CTXsp', 'STR', 'PAL', 'TH',
    'HY', 'MB', 'P', 'MY', 'CBX', 'CBN',
]


def read_matrix(path):
    matrix = pd.read_csv(path, index_col=0)
    if matrix.empty or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"矩阵必须为非空方阵: {path}")
    if not matrix.index.is_unique or not matrix.columns.is_unique:
        raise ValueError(f"脑区标签不能重复: {path}")
    if set(matrix.index) != set(matrix.columns):
        raise ValueError(f"行列脑区标签必须一致: {path}")
    matrix = matrix.astype(float)
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError(f"矩阵包含 NaN/Inf；请先处理缺失或无效数据: {path}")
    return matrix


def load_anatomy(tree_path, config_path):
    """Read reference grouping data only, avoiding unnecessary imaging dependencies."""
    tree = json.loads(Path(tree_path).read_text(encoding="utf-8"))
    anatomy = {region['acronym']: region for region in tree}
    config = ast.parse(Path(config_path).read_text(encoding="utf-8-sig"))
    for node in config.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'BSTRUCTS13'
            for target in node.targets
        ):
            return anatomy, ast.literal_eval(node.value)
    raise ValueError("配置文件中未找到 BSTRUCTS13 字典")


def compute_ordered_regions(correlation, anatomy, structures):
    groups = defaultdict(list)
    for region in correlation.index:
        id_path = anatomy.get(region, {}).get('structure_id_path', [])
        category = next((structures[pid] for pid in id_path if pid in structures), 'Other')
        groups[category].append(region)
    categories = [category for category in DEV_ORDER if category in groups]
    categories += [category for category in groups if category not in DEV_ORDER]
    ordered_regions, ordered_categories = [], []
    for category in categories:
        regions = groups[category]
        if len(regions) > 1:
            distance = 1 - correlation.loc[regions, regions].to_numpy()
            distance = (distance + distance.T) / 2
            np.fill_diagonal(distance, 0)
            indices = leaves_list(linkage(squareform(distance), method='average'))
            regions = [regions[i] for i in indices]
        ordered_regions.extend(regions)
        ordered_categories.extend([category] * len(regions))
    return ordered_regions, ordered_categories


def classify_values(values, mean, sd):
    """0: zero; 1: (0, mean]; 2: (mean, mean+3SD]; 3: above mean+3SD."""
    codes = np.zeros(values.shape, dtype=np.uint8)
    codes[(values > 0) & (values <= mean)] = 1
    codes[(values > mean) & (values <= mean + 3 * sd)] = 2
    codes[values > mean + 3 * sd] = 3
    return codes


def plot_distribution(connectivity, regions, categories, output_path,
                      figsize=(22, 16), label_fontsize=32, dpi=150,
                      title='Region Connectivity Strength Distribution', show=False,
                      group_line_gap=0.65, group_line_width=4,
                      group_line_offset=6, group_label_pad=14):
    if set(connectivity.index) != set(regions) or len(regions) != len(connectivity):
        raise ValueError("连接矩阵与相关系数矩阵必须包含完全相同的脑区")
    values = connectivity.to_numpy(dtype=float)
    if (values < 0).any():
        raise ValueError("连接强度包含负值；当前四档规则仅适用于非负连接强度")
    # Preserve the original threshold algorithm using the complete raw matrix.
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=0))
    ordered = connectivity.loc[regions, regions]
    codes = classify_values(ordered.to_numpy(), mean, sd)
    diagonal_mask = np.eye(len(regions), dtype=bool)
    total = int((~diagonal_mask).sum())
    if total == 0:
        raise ValueError("排除对角线后没有可统计的连接；至少需要两个脑区")
    counts = np.bincount(codes[~diagonal_mask], minlength=4)

    labels = [''] * len(categories)
    for category, group in itertools.groupby(enumerate(categories), key=lambda item: item[1]):
        indices = [i for i, _ in group]
        labels[(indices[0] + indices[-1]) // 2] = category

    cmap = ListedColormap(['#FFFFFF', '#CCE1E5', '#F49B00', '#D63E17'])
    cmap.set_bad("white")
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(codes, mask=diagonal_mask, ax=ax, cmap=cmap, norm=norm,
                annot=False, square=True, linewidths=0.5, linecolor='white',
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'shrink': 0.50, 'pad': 0.03, 'ticks': [0, 1, 2, 3]})
    ax.tick_params(axis='x', labelrotation=90, labelsize=label_fontsize)
    ax.tick_params(axis='y', labelrotation=0, labelsize=label_fontsize)
    # Leave a small gap between spans; keep even single-region spans visible.
    group_bounds = []
    if categories:
        x_transform = ax.get_xaxis_transform() + ScaledTranslation(
            0, -group_line_offset / 72, ax.figure.dpi_scale_trans)
        y_transform = ax.get_yaxis_transform() + ScaledTranslation(
            -group_line_offset / 72, 0, ax.figure.dpi_scale_trans)
        centers, labels = [], []
        for cat, group in itertools.groupby(enumerate(categories), key=lambda x: x[1]):
            indices = [i for i, _ in group]
            start, stop = indices[0], indices[-1] + 1
            group_bounds.append((start, stop))
            centers.append((start + stop) / 2)
            labels.append(cat)
            color = ANATOMY_COLORS.get(cat, '#808080')
            inset = min(group_line_gap / 2, (stop - start) / 4)
            ax.plot([start + inset, stop - inset], [0, 0], color=color, linewidth=group_line_width,
                    transform=x_transform, clip_on=False, solid_capstyle='butt')
            ax.plot([0, 0], [start + inset, stop - inset], color=color, linewidth=group_line_width,
                    transform=y_transform, clip_on=False, solid_capstyle='butt')
        ax.set_xticks(centers, labels=labels, rotation=90, fontsize=label_fontsize)
        ax.set_yticks(centers, labels=labels, rotation=0, fontsize=label_fontsize)
        ax.tick_params(axis='both', length=0, pad=group_label_pad)
    ax.set_xlabel('Brain Region', fontsize=38, labelpad=18)
    ax.set_ylabel('Brain Region', fontsize=38, labelpad=18)

    ax.set_title(title, fontsize=40,
                 y=1 + 2.5 / len(regions), pad=0, va='bottom')
    colorbar = ax.collections[0].colorbar
    interval_labels = ['Not connected', 'Marginal', 'Salient', 'Strong']
    colorbar.ax.set_title('Connectivity category', fontsize=30, pad=24, loc='left')
    colorbar.set_ticklabels([
        f'{label}\n$\\mathit{{n}}$ = {count:,} ({count / total:.2%})'
        for label, count in zip(interval_labels, counts)
    ])
    colorbar.ax.tick_params(labelsize=30)
    colorbar.outline.set_visible(True)
    colorbar.outline.set_linewidth(0.5)
    fig.tight_layout()
    fig.canvas.draw()
    if group_bounds:
        # Measure actual text after layout, then move labels only as far as needed.
        # Each label center stays inside its own anatomical group's extent.
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        for axis, ticks, extent, setter in [
            ('x', ax.get_xticklabels(), ax.bbox.width, ax.set_xticks),
            ('y', ax.get_yticklabels(), ax.bbox.height, ax.set_yticks),
        ]:
            boxes = [tick.get_window_extent(renderer) for tick in ticks]
            sizes = np.array([b.width if axis == 'x' else b.height for b in boxes])
            gap_pixels = 6 * ax.figure.dpi / 72
            separation = ((sizes[:-1] + sizes[1:]) / 2 + gap_pixels) * len(regions) / extent
            original = np.array(centers)
            result = minimize(lambda p: np.sum((p - original) ** 2), original,
                              bounds=group_bounds,
                              constraints={'type': 'ineq', 'fun': lambda p: np.diff(p) - separation},
                              method='SLSQP', options={'ftol': 1e-10, 'maxiter': 500})
            if not result.success:
                raise ValueError('Labels cannot fit: increase figsize or reduce label_fontsize.')
            setter(result.x, labels=labels, rotation=90 if axis == 'x' else 0,
                   fontsize=label_fontsize)
    # Match the reference: title point size is about 4.9% of heatmap width in points.
    ax.title.set_fontsize(ax.get_window_extent().width / fig.dpi * 72 * 0.049)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
    plt.close(fig)
    print(f'N (excluding diagonal) = {total}; mean = {mean:.12g}; SD = {sd:.12g}; mean+3SD = {mean + 3 * sd:.12g}')
    for color, count in zip(interval_labels, counts):
        print(f'{color}: {count} ({count / total:.2%})')
    print(f'Saved: {output}')
    return mean, counts


def main():
    # Path configuration.
    connectivity_matrix_path = '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv'
    correlation_matrix_path = '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv'
    anatomy_tree_path = '/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json'
    anatomy_config_path = '/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py'
    output_path = '/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/connectivity/connectivity_distribution_185x185.png'

    figsize = (22, 16)
    label_fontsize = 32
    dpi = 300
    show = False  # True: show the image window after saving.

    connectivity = read_matrix(connectivity_matrix_path)
    correlation = read_matrix(correlation_matrix_path)
    anatomy, structures = load_anatomy(anatomy_tree_path, anatomy_config_path)
    regions, categories = compute_ordered_regions(correlation, anatomy, structures)
    plot_distribution(connectivity, regions, categories, output_path,
                      figsize=figsize, label_fontsize=label_fontsize, dpi=dpi, show=show)


if __name__ == '__main__':
    main()
