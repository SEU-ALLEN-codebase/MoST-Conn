"""Compute a 5 x 5 Spearman matrix from five label-aligned 109 x 109 CSVs. Output all valid off-
diagonal entries and nonzero-connectivity valid off-diagonal entries separately. Retain both
triangles; use a common valid mask for all ten comparisons in each version. Average-rank raw
values without logging, then correlate ranks. Additional z-standardization is unnecessary and
does not change correlations. Output axes are dimensions, self-correlations are 1, and input
directionality is preserved.
"""
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

FILES = [
    'Zhuang-ABCA/genetic/brain_region_correlation_1_109x109.csv',
    'Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv',
    'Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv',
    'Zhuang-ABCA/spatial/spatial_closeness_full_regions_109x109_inverse_normalized_diagonalmax.csv',
    'Zhuang-ABCA/topological/topological_similarity_109x109_normalized_diagonalmax.csv',
]


def read_matrix(path, size=109):
    """Read and validate labels; record original nonnumeric, missing and infinite positions."""
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.reader(handle))
    if len(rows) != size + 1 or any(len(row) != size + 1 for row in rows):
        raise ValueError(f'{path.name}: 应包含 {size}×{size} 数值及行列标签')
    columns = rows[0][1:]
    labels = [row[0] for row in rows[1:]]
    for axis in (columns, labels):
        if len(set(axis)) != size or any(not label.strip() for label in axis):
            raise ValueError(f'{path.name}: 存在空白或重复的脑区标签')
    if set(columns) != set(labels):
        raise ValueError(f'{path.name}: 行列脑区集合不一致')
    values = np.full((size, size), np.nan)
    invalid = []
    for i, row in enumerate(rows[1:]):
        for j, raw in enumerate(row[1:]):
            try:
                value = float(raw)
            except ValueError:
                value = np.nan
            values[i, j] = value
            if not np.isfinite(value):
                invalid.append([path.name, i + 1, j + 1, labels[i], columns[j], raw,
                                'diagonal' if labels[i] == columns[j] else 'off_diagonal'])
    return labels, columns, values, invalid


def calculate_spearman(data, nonzero_connectivity=False):
    """Return the 5 x 5 Spearman matrix and common mask; constant dimensions have undefined
    correlations.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 3 or data.shape[0] != 5 or data.shape[1] != data.shape[2]:
        raise ValueError('输入形状必须为 (5, n, n)')
    mask = ~np.eye(data.shape[1], dtype=bool) & np.isfinite(data).all(axis=0)
    if nonzero_connectivity:
        mask &= data[1] != 0
    if mask.sum() < 2:
        raise ValueError('共同有效的非对角线位置不足两个')
    # Flatten the same mask in the same order so each entry represents the same directed connection.
    vectors = rankdata(data[:, mask], axis=1, method='average')
    stds = vectors.std(axis=1, ddof=0)
    bad = np.flatnonzero((stds == 0) | ~np.isfinite(stds))
    if bad.size:
        raise ValueError(f'以下维度的标准差为零或非有限值，无法计算 Spearman（编号从1开始）：{(bad + 1).tolist()}')
    correlation = np.corrcoef(vectors)
    if not np.isfinite(correlation).all():
        raise ValueError('相关计算产生非有限值，请检查原始数值范围')
    return correlation, mask


def _enlarge_plot_fonts(fig, ax, net, cb):
    """Fit larger single-line text without moving axes, nodes or text anchors."""
    from matplotlib.patches import Circle, Rectangle
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend = ax.get_legend()
    text_groups = [
        ('network_nodes', [t for t in net.texts if t.get_fontweight() == 'bold'], 24),
        ('network_values', [t for t in net.texts if t.get_fontweight() != 'bold'], 29),
        ('network_title', [net.title], 30),
        ('legend', legend.get_texts() + [legend.get_title()], 29),
        ('heatmap_labels', ax.get_xticklabels() + ax.get_yticklabels(), 31),
        ('heatmap_values', list(ax.texts), 29),
        ('colorbar_ticks', cb.ax.get_yticklabels(), 24),
        ('colorbar_title', [cb.ax.yaxis.label], 29),
    ]
    for name, group, _ in text_groups:
        if name in ('network_nodes', 'network_title'):
            for t in group:
                t.set_fontsize(24 if name == 'network_nodes' else 30)
        if name in ('network_values', 'legend', 'heatmap_values'):
            for t in group:
                t.set_fontsize(29)
    fig.canvas.draw()
    texts = [t for _, group, _ in text_groups for t in group] + list(fig.texts)
    texts = [t for t in texts if t.get_visible() and t.get_text()]
    for t in texts:
        t.set_wrap(False)
    # Freeze the colorbar label's anchor, normally adjusted by Axis.draw.
    label = cb.ax.yaxis.label
    anchor = label.get_transform().transform(label.get_position())
    cb.ax.yaxis.set_label_coords(*fig.transFigure.inverted().transform(anchor),
                                  transform=fig.transFigure)
    axes = [ax, net, cb.ax]
    positions = [a.get_position().bounds for a in axes]
    node_boxes = [p.get_window_extent(renderer) for p in net.patches if isinstance(p, Circle)]
    cell_boxes = [p.get_window_extent(renderer) for p in ax.patches if isinstance(p, Rectangle)]
    gap = 2 * fig.dpi / 72

    def text_box(t):
        box = t.get_window_extent(renderer)
        if t.get_bbox_patch() is not None:
            box = box.padded(2 * fig.dpi / 72)
        return box

    def valid():
        boxes = [text_box(t) for t in texts]
        polygons = []
        for t, box in zip(texts, boxes):
            angle = t.get_rotation()
            if angle:
                t.set_rotation(0)
                plain = text_box(t)
                t.set_rotation(angle)
                w, h = plain.width + gap, plain.height + gap
                theta = np.deg2rad(angle)
                rotation = np.array([[np.cos(theta), -np.sin(theta)],
                                     [np.sin(theta), np.cos(theta)]])
                points = np.array([[-w/2,-h/2], [w/2,-h/2], [w/2,h/2], [-w/2,h/2]])
                polygons.append(points @ rotation.T + [(box.x0+box.x1)/2, (box.y0+box.y1)/2])
            else:
                b = box.padded(gap / 2)
                polygons.append(np.array([[b.x0,b.y0],[b.x1,b.y0],[b.x1,b.y1],[b.x0,b.y1]]))

        def overlap(a, b):
            for poly in (a, b):
                for edge in np.roll(poly, -1, axis=0) - poly:
                    normal = np.array([-edge[1], edge[0]])
                    pa, pb = a @ normal, b @ normal
                    if pa.max() <= pb.min() or pb.max() <= pa.min():
                        return False
            return True

        for i, (t, box) in enumerate(zip(texts, boxes)):
            if any(box.padded(gap / 2).overlaps(other.padded(gap / 2)) and
                   overlap(polygons[i], polygons[j])
                   for j, other in enumerate(boxes[i + 1:], i + 1)):
                return False
            if t in net.texts or t is net.title:
                if any(box.padded(gap / 2).overlaps(b) for b in node_boxes + cell_boxes):
                    return False
            if t in legend.get_texts() or t is legend.get_title():
                if any(box.padded(gap / 2).overlaps(b) for b in cell_boxes):
                    return False
            if t in ax.texts:
                x, y = t.get_position()
                corners = ax.transData.transform([[x - .46, y - .46], [x + .46, y + .46]])
                if box.width > abs(corners[1, 0] - corners[0, 0]) or box.height > abs(corners[1, 1] - corners[0, 1]):
                    return False
        return True

    if not valid():
        for i, t in enumerate(texts):
            for other in texts[i + 1:]:
                if text_box(t).padded(gap / 2).overlaps(text_box(other).padded(gap / 2)):
                    print('OVERLAP', t.get_text(), other.get_text())
            if t in net.texts or t is net.title:
                for b in node_boxes + cell_boxes:
                    if text_box(t).padded(gap / 2).overlaps(b):
                        print('OBSTACLE', t.get_text(), b.bounds)
        print('TITLE_WIDTH', net.title.get_window_extent(renderer).width, net.bbox.width)
        raise ValueError('Original text overlaps; fixed-position enlargement is not possible.')
    report = {}
    for name, group, maximum in text_groups:
        before = [t.get_fontsize() for t in group]
        low, high = 1.0, maximum / max(before)
        for _ in range(12):
            scale = (low + high) / 2
            for t, size in zip(group, before):
                t.set_fontsize(size * scale)
            fig.canvas.draw()
            if valid():
                low = scale
            else:
                high = scale
        for t, size in zip(group, before):
            t.set_fontsize(size * low)
        report[name] = dict(before=before, after=[round(t.get_fontsize(), 2) for t in group])
    fig.canvas.draw()
    assert valid(), 'Enlarged text overlaps'
    assert all(np.allclose(a.get_position().bounds, p) for a, p in zip(axes, positions))
    print('FONT_CHECK', json.dumps(report))


def plot_spearman_heatmap(correlation, labels, output_path, figsize=(16, 14),
                         cmap='Reds', dpi=300, label_fontsize=28, title_fontsize=30):
    """Strict lower-triangle heatmap plus five-dimensional Spearman network; retain calculations
    and paths. Color range [0.10, 0.80]; widths proportional to absolute rho. Not a partial-
    correlation network.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyArrowPatch

    correlation = np.asarray(correlation, dtype=float)
    if correlation.shape != (5, 5) or not np.isfinite(correlation).all():
        raise ValueError('绘图需要有限的 5×5 相关矩阵')
    display_names = {'genetic': 'Transcriptomic', 'connectivity': 'Connectivity',
                     'morphological': 'Morphological', 'spatial': 'Spatial',
                     'topological': 'Ontological'}
    names = [display_names.get(name, name) for name in labels]
    norm = Normalize(vmin=0.10, vmax=0.80, clip=True)
    cmap = LinearSegmentedColormap.from_list('light_to_dark_red',
                                            plt.get_cmap(cmap)(np.linspace(.18, .95, 256)))
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=figsize)
        fig.subplots_adjust(left=0.20, right=0.91, bottom=0.18, top=0.88)
        masked = np.ma.array(correlation, mask=np.triu(np.ones((5, 5), dtype=bool)))
        mesh = ax.pcolormesh(np.arange(6), np.arange(6), masked,
                             cmap=cmap, norm=norm, edgecolors='none')
        for row in range(5):
            for col in range(row):
                value = correlation[row, col]
                ax.add_patch(plt.Rectangle((col, row), 1, 1, fill=False,
                                          edgecolor='white', linewidth=2))
                ax.text(col + .5, row + .5, f'{value:.3f}', ha='center',
                        va='center', fontsize=26,
                        color='white' if value > .58 else '#172432')
        ax.set(xlim=(0, 5), ylim=(5, 0), aspect='equal')
        ax.set_xticks(np.arange(4) + .5, names[:4], rotation=35, ha='right', fontsize=label_fontsize)
        ax.set_yticks(np.arange(1, 5) + .5, names[1:], fontsize=label_fontsize)
        ax.tick_params(length=0, pad=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.suptitle('Spearman Across Five Dimensions', fontsize=title_fontsize, y=.96)
        fig.text(.55, .91, 'Lower triangle: pairwise correlations | Network: the same correlations',
                 ha='center', fontsize=14, color='#526172')
        cax = ax.inset_axes([.83, .025, .035, .37])
        cb = fig.colorbar(mesh, cax=cax, extend='both' if np.any((correlation[np.tril_indices(5, -1)] < .1) | (correlation[np.tril_indices(5, -1)] > .8)) else 'neither')
        cb.set_ticks([.10, .20, .30, .40, .50, .60, .70, .80])
        cb.ax.tick_params(labelsize=22)
        cb.set_label(r'Spearman $\rho$', fontsize=26, labelpad=16)

        # Fixed reproducible network layout in the masked upper-right area, with Spatial at the center.
        net = ax.inset_axes([.43, .40, .64, .61])
        pos = np.array([[.12, .86], [.12, .12], [.88, .12], [.50, .49], [.88, .86]])
        strongest = max(combinations(range(5), 2), key=lambda ij: abs(correlation[ij]))
        for i, j in combinations(range(5), 2):
            value = correlation[i, j]
            color = '#ac2944' if (i, j) == strongest else '#218b92' if 3 in (i, j) else '#c4ccd3'
            if (i, j) in ((0, 2), (1, 4)):
                net.add_patch(FancyArrowPatch(pos[i], pos[j], arrowstyle='-',
                              connectionstyle='arc3,rad=0.32', color=color,
                              linewidth=10 * abs(value), zorder=1))
                continue
            net.plot(pos[[i, j], 0], pos[[i, j], 1], color=color,
                     lw=10 * abs(value), alpha=.95, zorder=1,
                     linestyle='--' if value < 0 else '-')
            if (i, j) == strongest or 3 in (i, j):
                midpoint = (pos[i] + pos[j]) / 2
                net.text(*midpoint, f'{value:.3f}', fontsize=17, ha='center', va='center',
                         color=color, bbox=dict(facecolor='white', edgecolor='none', pad=2), zorder=4)
        for i, (x, y) in enumerate(pos):
            color = '#218b92' if i == 3 else '#ac2944' if i in strongest else '#526172'
            net.add_patch(Circle((x, y), .045, facecolor=color, edgecolor='white', lw=2, zorder=5))
            dy = -.09 if i in (1, 2) else .09
            label_x, label_y = (x + .065, y) if i == 3 else (x, y + dy)
            net.text(label_x, label_y, names[i], fontsize=24, fontweight='bold',
                     ha='left' if i == 3 else 'center', va='center', color=color, zorder=6)
        net.set(xlim=(-.05, 1.05), ylim=(-.08, 1.05))
        net.axis('off')
        net.set_title('Spearman network', fontsize=30, y=.96, pad=0)
        handles = [Line2D([0], [0], color=color, lw=4, label=label)
                   for color, label in [('#ac2944', 'Strongest pair'),
                                        ('#218b92', 'Spatial links'),
                                        ('#c4ccd3', 'Other links')]]
        ax.legend(handles=handles, loc='center', bbox_to_anchor=(.17, .91),
                   ncol=1, frameon=False, fontsize=16, handlelength=1.5,
                   columnspacing=1.0, title=r'Line width $\propto |\rho|$', title_fontsize=17)
        spatial = np.delete(correlation[3], 3)
        fig.text(.55, -.005,
                 f'{names[strongest[0]]} - {names[strongest[1]]}: rho = {correlation[strongest]:.3f}'
                 f'    |    Spatial links: rho = {spatial.min():.3f} - {spatial.max():.3f}',
                 ha='center', fontsize=15, color='#374657')
        _enlarge_plot_fonts(fig, ax, net, cb)
        output_path = Path(output_path)
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
        fig.savefig(output_path.with_name(output_path.stem + '_preview.png'), dpi=100,
                    bbox_inches='tight', facecolor='white')
        plt.close(fig)


def plot_spearman_heatmap_full_labels(correlation, labels, output_path, figsize=(16, 14),
                         cmap='Reds', dpi=300, label_fontsize=28, title_fontsize=30):
    """Full five-variable lower-triangle heatmap plus original-sized network; retain calculations
    and paths. Color range [0.10, 0.80]; widths proportional to absolute rho. Not a partial-
    correlation network.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyArrowPatch

    correlation = np.asarray(correlation, dtype=float)
    if correlation.shape != (5, 5) or not np.isfinite(correlation).all():
        raise ValueError('绘图需要有限的 5×5 相关矩阵')
    display_names = {'genetic': 'Transcriptomic', 'connectivity': 'Connectivity',
                     'morphological': 'Morphological', 'spatial': 'Spatial',
                     'topological': 'Ontological'}
    names = [display_names.get(name, name) for name in labels]
    norm = Normalize(vmin=0.10, vmax=0.80, clip=True)
    cmap = LinearSegmentedColormap.from_list('light_to_dark_red',
                                            plt.get_cmap(cmap)(np.linspace(.18, .95, 256)))
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=figsize)
        fig.subplots_adjust(left=0.20, right=0.91, bottom=0.18, top=0.88)
        masked = np.ma.array(correlation, mask=np.triu(np.ones((5, 5), dtype=bool)))
        mesh = ax.pcolormesh(np.arange(6), np.arange(6), masked,
                             cmap=cmap, norm=norm, edgecolors='none')
        for row in range(5):
            for col in range(row):
                value = correlation[row, col]
                ax.add_patch(plt.Rectangle((col, row), 1, 1, fill=False,
                                          edgecolor='white', linewidth=2))
                ax.text(col + .5, row + .5, f'{value:.3f}', ha='center',
                        va='center', fontsize=26,
                        color='white' if value > .58 else '#172432')
        ax.set(xlim=(0, 5), ylim=(5, 0), aspect='equal')
        ax.set_xticks(np.arange(4) + .5, names[:4], rotation=35, ha='right', fontsize=label_fontsize)
        ax.set_yticks(np.arange(1, 5) + .5, names[1:], fontsize=label_fontsize)
        ax.tick_params(length=0, pad=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.suptitle('Spearman Across Five Dimensions', fontsize=title_fontsize, y=.96)
        fig.text(.55, .91, 'Lower triangle: pairwise correlations | Network: the same correlations',
                 ha='center', fontsize=14, color='#526172')
        cax = ax.inset_axes([.83, .025, .035, .37])
        cb = fig.colorbar(mesh, cax=cax, extend='both' if np.any((correlation[np.tril_indices(5, -1)] < .1) | (correlation[np.tril_indices(5, -1)] > .8)) else 'neither')
        cb.set_ticks([.10, .20, .30, .40, .50, .60, .70, .80])
        cb.ax.tick_params(labelsize=22)
        cb.set_label(r'Spearman $\rho$', fontsize=26, labelpad=16)

        # Fixed reproducible network layout in the masked upper-right area, with Spatial at the center.
        net = ax.inset_axes([.43, .40, .64, .61])
        pos = np.array([[.12, .86], [.12, .12], [.88, .12], [.50, .49], [.88, .86]])
        strongest = max(combinations(range(5), 2), key=lambda ij: abs(correlation[ij]))
        for i, j in combinations(range(5), 2):
            value = correlation[i, j]
            color = '#ac2944' if (i, j) == strongest else '#218b92' if 3 in (i, j) else '#c4ccd3'
            if (i, j) in ((0, 2), (1, 4)):
                net.add_patch(FancyArrowPatch(pos[i], pos[j], arrowstyle='-',
                              connectionstyle='arc3,rad=0.32', color=color,
                              linewidth=10 * abs(value), zorder=1))
                continue
            net.plot(pos[[i, j], 0], pos[[i, j], 1], color=color,
                     lw=10 * abs(value), alpha=.95, zorder=1,
                     linestyle='--' if value < 0 else '-')
            if (i, j) == strongest or 3 in (i, j):
                midpoint = (pos[i] + pos[j]) / 2
                net.text(*midpoint, f'{value:.3f}', fontsize=17, ha='center', va='center',
                         color=color, bbox=dict(facecolor='white', edgecolor='none', pad=2), zorder=4)
        for i, (x, y) in enumerate(pos):
            color = '#218b92' if i == 3 else '#ac2944' if i in strongest else '#526172'
            net.add_patch(Circle((x, y), .045, facecolor=color, edgecolor='white', lw=2, zorder=5))
            dy = -.09 if i in (1, 2) else .09
            label_x, label_y = (x + .065, y) if i == 3 else (x, y + dy)
            net.text(label_x, label_y, names[i], fontsize=24, fontweight='bold',
                     ha='left' if i == 3 else 'center', va='center', color=color, zorder=6)
        net.set(xlim=(-.05, 1.05), ylim=(-.08, 1.05))
        net.axis('off')
        net.set_title('Spearman network', fontsize=30, y=.96, pad=0)
        handles = [Line2D([0], [0], color=color, lw=4, label=label)
                   for color, label in [('#ac2944', 'Strongest pair'),
                                        ('#218b92', 'Spatial links'),
                                        ('#c4ccd3', 'Other links')]]
        ax.legend(handles=handles, loc='center', bbox_to_anchor=(.17, .91),
                   ncol=1, frameon=False, fontsize=16, handlelength=1.5,
                   columnspacing=1.0, title=r'Line width $\propto |\rho|$', title_fontsize=17)
        spatial = np.delete(correlation[3], 3)
        fig.text(.55, -.005,
                 f'{names[strongest[0]]} - {names[strongest[1]]}: rho = {correlation[strongest]:.3f}'
                 f'    |    Spatial links: rho = {spatial.min():.3f} - {spatial.max():.3f}',
                 ha='center', fontsize=15, color='#374657')
        _enlarge_plot_fonts(fig, ax, net, cb)
        # Fit original fonts first, then translate the network preserving physical size and proportions.
        fig.canvas.draw()
        net_bounds = net.get_position().frozen()
        base = ax.get_position().frozen()
        net.set_axes_locator(None)
        net.set_position([net_bounds.x0 + .25 * base.width, net_bounds.y0,
                          net_bounds.width, net_bounds.height])
        # Full labels and diagonal; move legend and colorbar into empty space.
        xsize = ax.get_xticklabels()[0].get_fontsize()
        ysize = ax.get_yticklabels()[0].get_fontsize()
        ax.set_xticks(np.arange(5) + .5, names, rotation=35, ha='right', fontsize=xsize)
        ax.set_yticks(np.arange(5) + .5, names, fontsize=ysize)
        for i in range(5):
            ax.add_patch(plt.Rectangle((i, i), 1, 1, facecolor='#e8ebee',
                                       edgecolor='white', linewidth=2))
            ax.text(i + .5, i + .5, f'{correlation[i, i]:.3f}', ha='center', va='center',
                    fontsize=ax.texts[0].get_fontsize(), color='#172432')
        ax.get_legend().set_bbox_to_anchor((.39, .91))
        cb.ax.set_axes_locator(None)
        cb.ax.set_position([base.x0 + 1.04 * base.width, base.y0 + .025 * base.height,
                            .035 * base.width, .37 * base.height])
        cb.ax.yaxis.set_label_coords(3.5, .5, transform=cb.ax.transAxes)
        fig.canvas.draw()
        assert np.allclose(net.get_position().bounds[2:], net_bounds.bounds[2:])
        from matplotlib.transforms import Bbox
        renderer = fig.canvas.get_renderer()
        # Explicitly include translated inset axes outside the parent heatmap.
        bounds = Bbox.union([fig.get_tightbbox(renderer),
                             net.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()),
                             cb.ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())]).padded(.12)
        output_path = Path(output_path)
        fig.savefig(output_path, dpi=dpi, bbox_inches=bounds, facecolor='white')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches=bounds, facecolor='white')
        fig.savefig(output_path.with_name(output_path.stem + '_preview.png'), dpi=100,
                    bbox_inches=bounds, facecolor='white')
        plt.close(fig)


def main():
    """Configure paths, read data, and save correlations, validation reports and heatmaps."""
    input_dir = Path('/home/csy/TranscriptomicConnectome/data/matrix')
    output_dir = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/multidimensional')
    # Names correspond to FILES order and label output matrices.
    dimension_names = ['genetic', 'connectivity', 'morphological', 'spatial', 'topological']
    # Match the reference heatmap canvas, colors and resolution.
    heatmap_path = output_dir / 'spearman_5x5_heatmap.png'
    heatmap_figsize = (16, 14)
    heatmap_cmap = 'Reds'
    heatmap_dpi = 300

    loaded = [read_matrix(input_dir / name) for name in FILES]
    labels = loaded[0][0]
    arrays, invalid, reordered = [], [], []
    for name, (rows, columns, values, issues) in zip(FILES, loaded):
        if set(rows) != set(labels):
            raise ValueError(f'{name}: 脑区集合与第一个矩阵不一致')
        arrays.append(values[np.ix_([rows.index(x) for x in labels], [columns.index(x) for x in labels])])
        invalid.extend(issues)
        reordered.append(rows != labels or columns != labels)
    data = np.stack(arrays)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Original positions are one-based excluding label rows/columns; retain a header-only report if no issues occur.
    with (output_dir / 'invalid_positions.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['source_file', 'matrix_row_1based', 'matrix_column_1based', 'row_region', 'column_region', 'original_value', 'position_type'])
        writer.writerows(invalid)
    print(f'输入无效单元格数量：{len(invalid)}；详情见 invalid_positions.csv')
    for nonzero_connectivity, suffix in [(False, ''), (True, '_nonzero_connectivity')]:
        version_heatmap_path = heatmap_path.with_name(heatmap_path.stem + suffix + heatmap_path.suffix)
        print('版本：' + ('连接强度非零' if nonzero_connectivity else '全部非对角线'))
        correlation, mask = calculate_spearman(data, nonzero_connectivity=nonzero_connectivity)
        with (output_dir / f'spearman_5x5{suffix}.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['维度'] + dimension_names)
            for name, row in zip(dimension_names, correlation):
                writer.writerow([name] + [format(value, '.17g') for value in row])
        pairs = [{'dimension_a': dimension_names[a], 'dimension_b': dimension_names[b],
                  'spearman_r': float(correlation[a, b])} for a, b in combinations(range(5), 2)]
        report = {
            'method': '平均秩 Spearman 相关；所有比较使用共同有效的非对角线位置',
            'input_shape': list(data.shape),
            'common_valid_off_diagonal_count': int(mask.sum()),
            'excluded_invalid_off_diagonal_positions': int((~np.eye(data.shape[1], dtype=bool) & ~np.isfinite(data).all(axis=0)).sum()),
            'invalid_source_cell_count_including_diagonal': len(invalid),
            'input_diagonal': '排除',
            'output_diagonal': '各维度与自身的相关系数，为1',
            'directionality': '输入上下三角分别保留；输出因相关系数交换对称性而对称',
            'zeros': ('仅排除 Connectivity 为零的位置；其他维度的零值保留' if nonzero_connectivity else '保留；表示没有连接，不作为缺失值'),
            'nonzero_connectivity_only': nonzero_connectivity,
            'excluded_zero_connectivity_valid_off_diagonal_positions': int((~np.eye(data.shape[1], dtype=bool) & np.isfinite(data).all(axis=0) & (data[1] == 0)).sum()) if nonzero_connectivity else 0,
            'dimensions': [{'name': dimension_names[d], 'file': str((input_dir / name).resolve()),
                            'reordered_by_region_labels': reordered[d],
                            'retained_zero_count': int((data[d][mask] == 0).sum())}
                           for d, name in enumerate(FILES)],
            'pairwise_correlations': pairs,
            'mean_pairwise_spearman': float(np.mean([pair['spearman_r'] for pair in pairs])),
            'mean_note': '十个有符号相关系数的算术平均，不取绝对值，不做 Fisher 变换',
            'inference_note': '仅描述相关性，不计算把共享脑区的连接当作独立样本的常规p值',
        }
        (output_dir / f'report{suffix}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'共同有效位置：{mask.sum()}；排除无效非对角线位置：{report["excluded_invalid_off_diagonal_positions"]}')
        print('维度顺序：' + '、'.join(dimension_names))
        print(np.array2string(correlation, precision=6))
        print(f'十对相关系数的算术平均：{report["mean_pairwise_spearman"]:.6f}')
        print(f'输出目录：{output_dir.resolve()}')
        plot_spearman_heatmap(correlation, dimension_names, version_heatmap_path,
                             figsize=heatmap_figsize, cmap=heatmap_cmap, dpi=heatmap_dpi)
        print(f'热图已保存：{version_heatmap_path.resolve()}')
        full_labels_path = version_heatmap_path.with_name(
            version_heatmap_path.stem + '_full_labels' + version_heatmap_path.suffix)
        plot_spearman_heatmap_full_labels(
            correlation, dimension_names, full_labels_path,
            figsize=heatmap_figsize, cmap=heatmap_cmap, dpi=heatmap_dpi)
        print(f'五变量完整标签热图已保存：{full_labels_path.resolve()}')


if __name__ == '__main__':
    main()
