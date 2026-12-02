# Standalone optimized correlation-matrix heatmap script.
import os
import sys
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, FuncNorm
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from collections import defaultdict
import itertools
from matplotlib.transforms import ScaledTranslation

# Colors sampled from the supplied region legend images.
ANATOMY_COLORS = {'CBN': '#f0f080', 'CBX': '#f0f080', 'CTXsp': '#8ada87', 'HPF': '#7ed04b', 'HY': '#e64438', 'Isocortex': '#70ff71', 'MB': '#ff64ff', 'MY': '#ff9bcd', 'OLF': '#9ad2bd', 'P': '#ff9b88', 'PAL': '#8599cc', 'STR': '#98d6f9', 'TH': '#ff7080'}

DEV_ORDER = [
    'Isocortex', 'OLF', 'HPF', 'CTXsp', 'STR', 'PAL', 'TH', 'HY', 'MB', 'P', 'MY', 'CBX', 'CBN'
]

# Four major structures.
MAJOR_GROUPS = [
    ('Cerebral cortex', ['Isocortex', 'OLF', 'HPF', 'CTXsp']),
    ('Cerebral nuclei', ['STR', 'PAL']),
    ('Interbrain & Midbrain', ['TH', 'HY', 'MB']),
    ('Hindbrain & Cerebellum', ['P', 'MY', 'CBX', 'CBN']),
]

CAT_TO_MAJOR = {}
for major_name, cat_list in MAJOR_GROUPS:
    for cat in cat_list:
        CAT_TO_MAJOR[cat] = major_name



# Add pylib-main to the path to import anatomy.
PYLIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..','..', 'pylib-main')
sys.path.insert(0, PYLIB_DIR)

from anatomy.anatomy_core import parse_ana_tree
from anatomy.anatomy_config import BSTRUCTS13

def normalize_to_01(matrix, inverse=False):
    """Min-max normalize to [0, 1]. Parameters: matrix (pd.DataFrame), original matrix; inverse
    (bool), reverse scaling so larger originals become smaller values. For distances, greater
    distance means lower similarity: (vmax - x) / (vmax - vmin).
    """
    values = matrix.values.astype(float)
    vmin = np.min(values)
    vmax = np.max(values)
    if vmax - vmin == 0:
        return pd.DataFrame(np.zeros_like(values), index=matrix.index, columns=matrix.columns)
    if inverse:
        result = (vmax - values) / (vmax - vmin)
    else:
        result = (values - vmin) / (vmax - vmin)
    return pd.DataFrame(result, index=matrix.index, columns=matrix.columns)

def apply_transformation(corr_matrix, method='fisher_z', power=2, threshold=0.3):
    """Apply nonlinear transformations to emphasize high correlations and suppress low
    correlations. Parameters: corr_matrix (pd.DataFrame), original matrix; method: fisher_z uses
    z = 0.5 * log((1+r)/(1-r)), power raises absolute values to a power, threshold sets values
    below the cutoff to zero, none applies no transformation; power, exponent for power;
    threshold, cutoff for threshold. Returns the transformed DataFrame.
    """
    if method == 'none':
        return corr_matrix

    result = corr_matrix.copy()

    if method == 'fisher_z':
        # Fisher z-transform maps [-1, 1] to (-infinity, infinity).
        result = 0.5 * np.log((1 + corr_matrix) / (1 - corr_matrix))
        # Clip out-of-range values, including r = 1.
        result = np.clip(result, -10, 10)

    elif method == 'power':
        # Raise absolute values to the specified power and preserve signs.
        sign = np.sign(corr_matrix)
        result = sign * (np.abs(corr_matrix) ** power)

    elif method == 'threshold':
        # Set values below the threshold to zero.
        result[np.abs(corr_matrix) < threshold] = 0

    elif method == 'combine':
        # Combined method: threshold first, then apply the power transformation.
        sign = np.sign(corr_matrix)
        abs_vals = np.abs(corr_matrix)
        abs_vals[abs_vals < threshold] = 0
        result = sign * (abs_vals ** power)

    else:
        raise ValueError(f"Unknown method: {method}")

    return result


def get_anatomy_category(acronym, ana_dict, struct_dict):
    """Find the BSTRUCTS13 category for a region acronym."""
    if acronym not in ana_dict:
        return 'Other'
    id_path = ana_dict[acronym]['structure_id_path']
    for pid in id_path:
        if pid in struct_dict:
            return struct_dict[pid]
    return 'Other'


def compute_ordered_regions(corr_matrix_path, ana_dict, struct_dict):
    """Load a matrix, group by BSTRUCTS13, and reorder within each structure by hierarchical
    clustering. Parameters: corr_matrix_path, correlation CSV path; ana_dict, anatomical-name
    dictionary; struct_dict, BSTRUCTS13 ID-to-name mapping. Returns sorted_regions, ordered
    acronyms, and sorted_cats, corresponding categories.
    """
    corr_matrix = pd.read_csv(corr_matrix_path, index_col=0)
    region_ids = corr_matrix.index.tolist()

    # Get each region's BSTRUCTS13 category.
    categories = [get_anatomy_category(rid, ana_dict, struct_dict) for rid in region_ids]

    # Group by category.
    cat_to_regions = defaultdict(list)
    for cat, rid in zip(categories, region_ids):
        cat_to_regions[cat].append(rid)

    # Order major categories developmentally.
    sorted_cats_keys = [cat for cat in DEV_ORDER if cat in cat_to_regions]

    # Append categories absent from DEV_ORDER.
    sorted_cats_keys += [cat for cat in cat_to_regions if cat not in DEV_ORDER]

    sorted_regions = []
    sorted_cats = []

    for cat in sorted_cats_keys:
        regions_in_cat = cat_to_regions[cat]
        if len(regions_in_cat) <= 1:
            sorted_regions.extend(regions_in_cat)
            sorted_cats.extend([cat] * len(regions_in_cat))
        else:
            # Extract the within-category submatrix.
            sub_matrix = corr_matrix.loc[regions_in_cat, regions_in_cat]
            # Convert to distances: 1 - correlation.
            distance_matrix = 1 - sub_matrix.values
            distance_matrix = (distance_matrix + distance_matrix.T) / 2
            np.fill_diagonal(distance_matrix, 0)
            # Convert to a condensed distance matrix.
            condensed = squareform(distance_matrix)
            # Hierarchical clustering with average linkage.
            Z = linkage(condensed, method='average')
            # Get leaf order.
            reordered_idx = leaves_list(Z)
            reordered = [regions_in_cat[i] for i in reordered_idx]
            sorted_regions.extend(reordered)
            sorted_cats.extend([cat] * len(reordered))

    return sorted_regions, sorted_cats


def _spread_label_centers(centers, separation):
    """Least-squares ordered placement with guaranteed minimum spacing (PAVA)."""
    original = np.asarray(centers, dtype=float)
    offsets = np.r_[0.0, np.cumsum(separation)]
    blocks = []
    for i, value in enumerate(original - offsets):
        blocks.append([i, i + 1, float(value), 1])
        while len(blocks) >= 2 and blocks[-2][2] > blocks[-1][2]:
            right, left = blocks.pop(), blocks.pop()
            count = left[3] + right[3]
            mean = (left[2] * left[3] + right[2] * right[3]) / count
            blocks.append([left[0], right[1], mean, count])
    fitted = np.empty_like(original)
    for start, stop, mean, _ in blocks:
        fitted[start:stop] = mean
    return fitted + offsets


def _finish_anatomy_layout(ax, centers, labels, major_bounds,
                           label_fontsize, axis_label_fontsize,
                           group_line_offset, group_label_pad, group_line_width):
    """Move annotations only; freeze the heatmap geometry after original layout."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    n_regions = abs(np.diff(ax.get_xlim())[0])
    limits = ax.get_xlim(), ax.get_ylim()

    def shifted(axis, points):
        base = ax.get_xaxis_transform() if axis == 'x' else ax.get_yaxis_transform()
        dx, dy = (0, -points / 72) if axis == 'x' else (-points / 72, 0)
        return base + ScaledTranslation(dx, dy, fig.dpi_scale_trans)

    def point(axis, position):
        return (position, 0) if axis == 'x' else (0, position)

    def leader(axis, original, moved, inner, outer):
        if abs(original - moved) < 1e-6:
            return
        ax.annotate('', xy=point(axis, original), xycoords=shifted(axis, inner),
                    xytext=point(axis, moved), textcoords=shifted(axis, outer),
                    arrowprops=dict(arrowstyle='-', color='0.5', lw=0.7,
                                    shrinkA=0, shrinkB=0), annotation_clip=False)

    for axis in ('x', 'y'):
        ticks = ax.get_xticklabels() if axis == 'x' else ax.get_yticklabels()
        boxes = [t.get_window_extent(renderer) for t in ticks]
        sizes = np.array([b.width if axis == 'x' else b.height for b in boxes])
        extent = ax.bbox.width if axis == 'x' else ax.bbox.height
        separation = ((sizes[:-1] + sizes[1:]) / 2 + 6 * fig.dpi / 72) * n_regions / extent
        positions = _spread_label_centers(centers, separation)
        setter = ax.set_xticks if axis == 'x' else ax.set_yticks
        setter(centers, labels=labels, rotation=90 if axis == 'x' else 0,
               fontsize=label_fontsize)
        moved_ticks = ax.get_xticklabels() if axis == 'x' else ax.get_yticklabels()
        for tick, original, moved in zip(moved_ticks, centers, positions):
            delta_inches = (moved - original) * extent / n_regions / fig.dpi
            dx, dy = (delta_inches, 0) if axis == 'x' else (0, -delta_inches)
            tick.set_transform(tick.get_transform() + ScaledTranslation(
                dx, dy, fig.dpi_scale_trans))
            tick.set_clip_on(False)
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        for original, moved in zip(centers, positions):
            leader(axis, original, moved, group_line_offset + group_line_width / 2,
                   max(group_line_offset + group_line_width / 2, group_label_pad - 2))

    fig.canvas.draw()
    # Include both sets of tick labels to keep the lower-left corner clear.
    tick_boxes = [t.get_window_extent(renderer)
                  for t in ax.get_xticklabels() + ax.get_yticklabels()]
    to_pt = 72 / fig.dpi
    boxes = tick_boxes
    # Place axis titles beyond all annotation bands without resizing the axes.
    bottom = (ax.bbox.y0 - min(b.y0 for b in boxes)) * to_pt + 18
    left = (ax.bbox.x0 - min(b.x0 for b in boxes)) * to_pt + 18
    ax.xaxis.set_label_coords(n_regions / 2, 0, transform=shifted('x', bottom))
    ax.xaxis.label.set_verticalalignment('top')
    ax.yaxis.set_label_coords(0, n_regions / 2, transform=shifted('y', left))
    ax.yaxis.label.set_rotation(90)
    ax.yaxis.label.set_rotation_mode('default')
    ax.yaxis.label.set_horizontalalignment('right')
    ax.yaxis.label.set_verticalalignment('center')


def _maximize_fixed_layout_fonts(ax, cbar):
    """Enlarge text in place using rendered bounds; never rerun layout or wrap."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Freeze the colorbar label too: Axis.draw normally moves it as ticks grow.
    label = cbar.ax.yaxis.label
    anchor = label.get_transform().transform(label.get_position())
    cbar.ax.yaxis.set_label_coords(*fig.transFigure.inverted().transform(anchor),
                                  transform=fig.transFigure)
    groups = [ax.get_xticklabels() + ax.get_yticklabels(),
              [ax.title], [ax.xaxis.label, ax.yaxis.label],
              cbar.ax.get_yticklabels(), [label]]
    groups = [[t for t in group if t.get_visible() and t.get_text()] for group in groups]
    texts = [t for group in groups for t in group]
    for t in texts:
        t.set_wrap(False)
    initial = [[t.get_fontsize() for t in group] for group in groups]
    axes_positions = [a.get_position().frozen() for a in fig.axes]
    gap = 2 * fig.dpi / 72
    obstacles = [ax.bbox, cbar.ax.bbox]
    # Reserve the existing colored category bars, including their stroke widths.
    for line in ax.lines:
        box = line.get_window_extent(renderer)
        obstacles.append(box.padded(line.get_linewidth() * fig.dpi / 144))

    def valid():
        boxes = [t.get_window_extent(renderer) for t in texts]
        for i, box in enumerate(boxes):
            if any(box.padded(gap / 2).overlaps(other.padded(gap / 2))
                   for other in boxes[i + 1:]):
                return False
            if any(box.overlaps(other) for other in obstacles):
                return False
        # Keep single-line titles within the spans of their original panels.
        if ax.title.get_window_extent(renderer).width > ax.bbox.width:
            return False
        if ax.xaxis.label.get_window_extent(renderer).width > ax.bbox.width:
            return False
        if ax.yaxis.label.get_window_extent(renderer).height > ax.bbox.height:
            return False
        if label.get_window_extent(renderer).height > ax.bbox.height:
            return False
        return True

    # Nonlinear colorbars may already overlap at the low end.
    while not valid() and groups[3][0].get_fontsize() > 6:
        for t in groups[3]:
            t.set_fontsize(t.get_fontsize() - 0.5)
    if not valid():
        raise ValueError('Original layout cannot be fitted without moving text.')
    # Coordinate-wise maxima with common sizes within each semantic group.
    for group in groups:
        if not group:
            continue
        low, high = group[0].get_fontsize(), 200.0
        while high - low > 0.05:
            trial = (low + high) / 2
            for t in group:
                t.set_fontsize(trial)
            if valid():
                low = trial
            else:
                high = trial
        for t in group:
            t.set_fontsize(int(low * 10) / 10)
    fig.canvas.draw()
    assert valid(), 'Final text bounds overlap'
    assert all(np.allclose(a.get_position().bounds, old.bounds)
               for a, old in zip(fig.axes, axes_positions)), 'Axes geometry changed'
    report = {name: dict(before=before, after=[t.get_fontsize() for t in group])
              for name, before, group in zip(
                  ['anatomy', 'title', 'axis_titles', 'colorbar_ticks', 'colorbar_title'],
                  initial, groups)}
    print('Fixed-layout font sizes:', report)
    return report


def plot_correlation_heatmap(corr_matrix_path, output_path,
                              transform_method='combine', power=3, threshold=0.2,
                              figsize=(16, 14), cmap='RdBu_r', title='Brain Region Connectivity',
                              label_interval=None, label_fontsize=None,
                              sort_by_anatomy=True, show_anatomy_labels=True,
                              sorted_regions=None, sorted_cats=None,
                              normalize=False, inverse_normalize=False, set_diagonal_max=False,
                              use_power_norm=False, power_norm_gamma=3, vmin=0, vmax=1, custom_norm=None,
                              title_fontsize=48, cbar_fontsize=40,
                              cbar_shrink=0.50, title_gap_cells=1.5,
                              axis_label_fontsize=39, group_line_width=4,
                              group_line_offset=6, group_label_pad=14,
                              cbar_label='Connectivity strength', group_line_gap=0.65):
    """Generate an anatomically ordered heatmap with one label per structure. use_power_norm
    enables PowerNorm colors; default False preserves existing plotting behavior. Use the
    existing [0, 1] color range for nonnegative data. This operates after preprocessing and does
    not replace transform_method. For color-only mapping also set transform_method='none'.
    Colorbar values reflect any preprocessing. power_norm_gamma must be finite and positive;
    values above 1 attenuate low-to-middle values; default 3.
    """
    # Font sizes are final point sizes, no longer implicitly multiplied by three.
    if label_fontsize is None:
        label_fontsize = 30
    # Read the matrix.
    corr_matrix = pd.read_csv(corr_matrix_path, index_col=0)
    print(f"加载的相关系数矩阵形状: {corr_matrix.shape}")

    # Anatomical ordering.
    if sort_by_anatomy:
        if sorted_regions is not None and sorted_cats is not None:
            # Use the predefined anatomical order.
            corr_matrix = corr_matrix.loc[sorted_regions, sorted_regions]
            print(f"使用预计算的排序结果，脑区顺序: {sorted_regions[:5]} ... (共 {len(sorted_regions)} 个)")
        else:
            region_ids = corr_matrix.index.tolist()  # Acronym.
            ana_dict = parse_ana_tree(keyname='name')
            categories = [get_anatomy_category(rid, ana_dict, BSTRUCTS13) for rid in region_ids]
            
            # Sort by category and acronym.
            sorted_pairs = sorted(zip(categories, region_ids), key=lambda x: (x[0], x[1]))
            sorted_regions = [rid for _, rid in sorted_pairs]
            sorted_cats = [cat for cat, _ in sorted_pairs]
            
            corr_matrix = corr_matrix.loc[sorted_regions, sorted_regions]
            print(f"按解剖类别排序后，脑区顺序: {sorted_regions[:5]} ... (共 {len(sorted_regions)} 个)")

        # Print region counts per category.
        cat_to_ids = {}
        for cat, rid in zip(sorted_cats, sorted_regions):
            cat_to_ids.setdefault(cat, []).append(rid)
        print("\n=== BSTRUCTS13 类别包含的脑区 ID ===")
        for cat, ids in cat_to_ids.items():
            print(f"{cat}: {ids}")
        print("====================================\n")

        if show_anatomy_labels:
            # Place each category label at the center of its region block.
            display_labels = [''] * len(sorted_cats)
            # Find category start and end indices.
            for cat, group in itertools.groupby(enumerate(sorted_cats), key=lambda x: x[1]):
                indices = [i for i, _ in group]
                start = indices[0]
                end = indices[-1]
                mid = (start + end) // 2   # Midpoint, rounded down.
                display_labels[mid] = cat
            # Use every tick position to position category labels correctly.
            label_interval = 1
            # Adjust font size to total region count for readability; overlap remains possible because categories are usually far fewer than regions.
            if label_fontsize is None:
                n = len(sorted_cats)
                if n > 150:
                    label_fontsize = 14
                elif n > 100:
                    label_fontsize = 10
                elif n > 50:
                    label_fontsize = 12
                else:
                    label_fontsize = 14
            print(f"使用解剖类别标签，每个大区显示一次，字体大小: {label_fontsize}")

       
        # if show_anatomy_labels:
        # Show every region acronym as an axis label.
        #     display_labels = sorted_regions[:]
        #     label_interval = 1
        #     if label_fontsize is None:
        #         n = len(sorted_cats)
        #         if n > 150:
        #             label_fontsize = 6
        #         elif n > 100:
        #             label_fontsize = 8
        #         elif n > 50:
        #             label_fontsize = 10
        #         else:
        #             label_fontsize = 11
        # print(f"Showing all {len(sorted_regions)} region acronyms; font size: {label_fontsize}")
        else:
            # Without category names, show original acronyms at intervals.
            display_labels = [
                region if i % (label_interval or 1) == 0 else ''
                for i, region in enumerate(sorted_regions)
            ]
            if label_interval is None:
                label_interval = 1 if len(sorted_regions) <= 50 else 5
            # Calculate font size automatically.
            if label_fontsize is None:
                if label_interval >= 10:
                    label_fontsize = 12
                elif label_interval >= 5:
                    label_fontsize = 10
                elif len(sorted_regions) > 50:
                    label_fontsize = 8
                else:
                    label_fontsize = 11
    else:
        # Retain original order and labels without sorting.
        sorted_cats = None
        region_labels = corr_matrix.index.tolist()
        # Show labels at intervals.
        if label_interval is None:
            label_interval = 1 if len(region_labels) <= 50 else 5
        display_labels = [
            label if i % label_interval == 0 else ''
            for i, label in enumerate(region_labels)
        ]
        if label_fontsize is None:
            if label_interval >= 10:
                label_fontsize = 12
            elif label_interval >= 5:
                label_fontsize = 10
            elif len(region_labels) > 50:
                label_fontsize = 8
            else:
                label_fontsize = 11


    # Normalize to [0, 1].
    if normalize:
        if inverse_normalize:
            print("执行反向 Min-Max 归一化（原数值越大，归一化后越小）")
        else:
            print("执行 Min-Max 归一化，将数据映射到 [0, 1]")
        corr_matrix = normalize_to_01(corr_matrix, inverse=inverse_normalize)

    # Apply transformation.
    if transform_method != 'none':
        plot_data = apply_transformation(corr_matrix, method=transform_method,
                                         power=power, threshold=threshold)
    else:
        plot_data = corr_matrix

    # Set the diagonal to the maximum, 1.0.
    if set_diagonal_max:
        print("将对角线数值设为 1.0（最大值）")
        np.fill_diagonal(plot_data.values, 1.0)

    n_regions = len(plot_data.index)


    # Plotting.
    color_norm_kwargs = {}
    if custom_norm is not None:
        color_norm_kwargs['norm'] = custom_norm
    elif use_power_norm:
        if not np.isfinite(power_norm_gamma) or power_norm_gamma <= 0:
            raise ValueError("power_norm_gamma must be a finite positive number")
        color_norm_kwargs['norm'] = PowerNorm(gamma=power_norm_gamma, vmin=0, vmax=1)

    plt.figure(figsize=figsize)
    ax = sns.heatmap(plot_data, cmap=cmap, center=0,
                     annot=False, square=True, linewidths=0.5, vmin=vmin, vmax=vmax,
                     xticklabels=display_labels, yticklabels=display_labels, cbar_kws={'shrink': cbar_shrink},
                     **color_norm_kwargs)

    plt.xticks(rotation=90, fontsize=label_fontsize)
    plt.yticks(rotation=0, fontsize=label_fontsize)
    # Leave a small gap between spans; keep even single-region spans visible.
    group_bounds = []
    if sort_by_anatomy and show_anatomy_labels and sorted_cats is not None:
        x_transform = ax.get_xaxis_transform() + ScaledTranslation(
            0, -group_line_offset / 72, ax.figure.dpi_scale_trans)
        y_transform = ax.get_yaxis_transform() + ScaledTranslation(
            -group_line_offset / 72, 0, ax.figure.dpi_scale_trans)
        centers, labels = [], []
        for cat, group in itertools.groupby(enumerate(sorted_cats), key=lambda x: x[1]):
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
    ax.set_xlabel('Brain region', fontsize=axis_label_fontsize, labelpad=18)
    ax.set_ylabel('Brain region', fontsize=axis_label_fontsize, labelpad=18)

    _before_major = set(ax.get_children())
    major_bounds = []
    # Add four major-structure labels at the bottom.
    if sort_by_anatomy and sorted_cats is not None:
        # First determine major-group boundaries.
        major_bounds = []
        for major_name, cat_list in MAJOR_GROUPS:
            indices = [i for i, cat in enumerate(sorted_cats) if cat in cat_list]
            if len(indices) == 0:
                continue
            start = min(indices)
            stop = max(indices) + 1   # Python intervals exclude the right endpoint.
            major_bounds.append((major_name, start, stop))

        # Define a lower coordinate transform below the original x-axis.
        major_line_offset = group_line_offset + 28   # Adjust upward or downward as needed.
        major_text_offset = group_line_offset + 42

        major_x_transform = ax.get_xaxis_transform() + ScaledTranslation(
            0, -major_line_offset / 72, ax.figure.dpi_scale_trans
        )
        major_text_transform = ax.get_xaxis_transform() + ScaledTranslation(
            0, -major_text_offset / 72, ax.figure.dpi_scale_trans
        )

        # Draw major-group lines and labels.
        for major_name, start, stop in major_bounds:
            center = (start + stop) / 2
            ax.plot(
                [start, stop], [0, 0],
                color='black', linewidth=4,
                transform=major_x_transform,
                clip_on=False, solid_capstyle='butt'
            )
            ax.text(
                center, 0, major_name,
                transform=major_text_transform,
                ha='center', va='top',
                fontsize=axis_label_fontsize,
                clip_on=False
            )


    # Add BSTRUCTS13 names outside the axes.
    # if sort_by_anatomy and sorted_cats is not None:
    #     x_ticks = ax.get_xticks()
    #     y_ticks = ax.get_yticks()
    # X-axis: add category names at the top.
    #     for cat, group in itertools.groupby(enumerate(sorted_cats), key=lambda x: x[1]):
    #         indices = [i for i, _ in group]
    #         mid = (indices[0] + indices[-1]) // 2
    #         ax.text(x_ticks[mid], 1.02, cat, transform=ax.get_xaxis_transform(),
    #                 ha='center', va='bottom', fontsize=label_fontsize + 2,
    #                 fontweight='bold', clip_on=False)
    # Y-axis: add category names on the right.
    #     for cat, group in itertools.groupby(enumerate(sorted_cats), key=lambda x: x[1]):
    #         indices = [i for i, _ in group]
    #         mid = (indices[0] + indices[-1]) // 2
    #         ax.text(1.02, y_ticks[mid], cat, transform=ax.get_yaxis_transform(),
    #                 ha='left', va='center', fontsize=label_fontsize + 2,
    #                 fontweight='bold', clip_on=False)

    # Draw blue dividing lines.
    # if sort_by_anatomy and sorted_cats is not None:
    #     boundaries = []
    #     prev = sorted_cats[0]
    #     for i, cat in enumerate(sorted_cats[1:], start=1):
    #         if cat != prev:
    #             boundaries.append(i - 0.5)
    #             prev = cat
    #     for b in boundaries:
    #         ax.axhline(y=b, color='blue', linewidth=2, linestyle='-')
    #         ax.axvline(x=b, color='blue', linewidth=2, linestyle='-')

    plt.title(title, fontsize=title_fontsize,
              y=1 + title_gap_cells / n_regions, pad=0, va='bottom')
    cbar = ax.collections[0].colorbar
    if custom_norm is not None:
        cbar.set_ticks([-1.0, -0.8, -0.6, 0.0, 0.6, 0.8, 1.0])
    elif use_power_norm:
        cbar.set_ticks([0.0, 0.4, 0.6, 0.8, 1.0])
    cbar.ax.tick_params(labelsize=cbar_fontsize)
    cbar.ax.yaxis.set_label_position('right')
    cbar.set_label(cbar_label, fontsize=cbar_fontsize, labelpad=18)
    _legacy_major = [a for a in ax.get_children() if a not in _before_major]
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)
    # Legacy annotations only reserve the original heatmap geometry during layout.
    for artist in _legacy_major:
        artist.remove()
    if group_bounds:
        _finish_anatomy_layout(
            ax, centers, labels, major_bounds, label_fontsize, axis_label_fontsize,
            group_line_offset, group_label_pad, group_line_width)
    _maximize_fixed_layout_fonts(ax, cbar)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"热图已保存至: {output_path}")



# 109 x 109: independent data paths, output paths and font settings.
CONFIG_109 = {
    "size": 109,
    "style": {
        "figsize": (16, 16), "label_fontsize": 34,
        "title_fontsize": 48, "cbar_fontsize": 34,
        "cbar_shrink": 0.50, "title_gap_cells": 1.5,
    },
    "paths": {
        "genetic": "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_109x109.csv",
        "connectivity": "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv",
        "ontological": "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_109x109.csv",
        "spatial": "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_109x109.csv",
        "morphological": "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv",
    },
    "outputs": {
        "genetic": "/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/brain_region_correlation_1_109x109_positioned.png",
        "connectivity": "/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_109x109_positioned.png",
        "ontological": "/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/topological/topological_similarity_109x109_positioned.png",
        "spatial": "/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/spatial/spatial_distance_full_regions_109x109_positioned.png",
        "morphological": "/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/morphological/morphological_similarity_109x109_positioned.png",
    },
}

# 185 x 185: independent data paths, output paths and font settings.
CONFIG_185 = {
    "size": 185,
    "style": {
        "figsize": (16, 16), "label_fontsize": 30,
        "title_fontsize": 40, "cbar_fontsize": 30,
        "cbar_shrink": 0.50, "title_gap_cells": 1.5,
    },
    "paths": {
        "genetic": "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv",
        "connectivity": "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv",
        "ontological": "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_185x185.csv",
        "spatial": "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv",
    },
    "outputs": {
        "genetic": "/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/brain_region_correlation_1_185x185_positioned.png",
        "connectivity": "/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185_positioned.png",
        "ontological": "/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/topological/topological_similarity_185x185_positioned.png",
        "spatial": "/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185_positioned.png",
    },
}

def generate_version(config):
    """Compute ordering separately for each version; share it only within that version."""
    paths = config['paths']
    size = config['size']
    # Check all inputs before plotting to avoid mixing 109- and 185-region sets.
    reference = pd.read_csv(paths['genetic'], index_col=0)
    for key, path in paths.items():
        frame = pd.read_csv(path, index_col=0)
        if (frame.shape != (size, size) or not frame.index.is_unique
                or not frame.columns.is_unique or set(frame.index) != set(reference.index)
                or set(frame.columns) != set(reference.index)):
            raise ValueError(f'{key}: expected {size}x{size} with matching unique region labels: {path}')
    ana_dict = parse_ana_tree(keyname='name')
    regions, cats = compute_ordered_regions(paths['genetic'], ana_dict, BSTRUCTS13)
    plots = [
        ('genetic', 'Transcriptomic similarity', dict(use_power_norm=True, cbar_label='Transcriptomic similarity')),
        ('connectivity', 'Allen mesoscale connectome', {}),
        ('ontological', 'Ontological similarity', dict(normalize=True, set_diagonal_max=True, cbar_label='Ontological similarity')),
        ('spatial', 'Spatial closeness', dict(use_power_norm=True, normalize=True,
                                                  inverse_normalize=True, set_diagonal_max=True, cbar_label='Spatial closeness')),
    ]
    if size == 109:
        morphology_gamma = 3
        morphology_norm = FuncNorm(
            (lambda x: np.sign(x) * np.abs(x) ** morphology_gamma,
             lambda x: np.sign(x) * np.abs(x) ** (1 / morphology_gamma)),
            vmin=-1, vmax=1)
        plots.append(('morphological', 'Morphological similarity',
                      dict(vmin=-1, vmax=1, set_diagonal_max=True, custom_norm=morphology_norm, cbar_label='Morphological similarity')))
    for key, title, options in plots:
        output_path = config['outputs'][key]
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        plot_correlation_heatmap(paths[key], output_path, sorted_regions=regions,
                                 sorted_cats=cats, transform_method='none', title=title,
                                 **config['style'], **options)


def generate_109():
    generate_version(CONFIG_109)


def generate_185():
    generate_version(CONFIG_185)


def main(versions):
    versions = tuple(versions)
    if not versions or any(version not in ('109', '185') for version in versions):
        raise ValueError("versions must contain '109', '185', or both")
    for version in dict.fromkeys(versions):
        if version == '109':
            generate_109()
        else:
            generate_185()


if __name__ == '__main__':
    # ('109',): five 109-region plots; ('185',): four 185-region plots; ('109', '185'): all nine.
    VERSIONS_TO_GENERATE = ('109', '185')
    main(VERSIONS_TO_GENERATE)
