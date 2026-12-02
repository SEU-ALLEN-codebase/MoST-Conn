"""Plot nonzero log-connectivity violins with strong-connection points and density bars. Keep the
gene script alongside this file to reuse its loading, filtering and plotting functions. Strong
connections satisfy C > mean(C) + 3*std(C, ddof=0), calculated over the full matrix. Count
directed entries separately without merging reciprocal directions.
"""
import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

VERSIONS = ('all', 'positive', 'strong')

# Unified figure font sizes in points.
TITLE_FONT_SIZE = 52
LABEL_FONT_SIZE = 44
TICK_FONT_SIZE = 35
LEGEND_FONT_SIZE = 35
COUNT_FONT_SIZE = 32
STRUCTURE_FONT_SIZE = 38
TOTAL_COUNT_FONT_SIZE = STRUCTURE_FONT_SIZE
ANNOTATION_COUNT_FONT_SIZE = STRUCTURE_FONT_SIZE
RATIO_FONT_SIZE = 29
FIGURE_HEIGHT = 13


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
    # ALL summarizes all off-diagonal entries, including inter-structure connections; exclude it from the violin plot.
    for category, members in list(groups.items()) + [('ALL', conn.index.tolist())]:
        c = conn.loc[members, members].to_numpy()
        y = values.loc[members, members].to_numpy()
        eligible = ~np.eye(len(members), dtype=bool)
        masks = {'all': eligible, 'positive': eligible & (c > 0),
                 'strong': eligible & (c > threshold)}
        for version, mask in masks.items():
            data = y[mask]
            if category != 'ALL':
                distributions[version][category] = data
            records.append(dict(version=version, BSTRUCTS13=category, region_count=len(members),
                                eligible_pair_count=int(eligible.sum()), pair_count=len(data),
                                diagonal_pair_count=int(np.diag(mask).sum()),
                                mean=float(data.mean()) if len(data) else np.nan,
                                std=float(data.std()) if len(data) else np.nan,
                                median=float(np.median(data)) if len(data) else np.nan,
                                minimum=float(data.min()) if len(data) else np.nan,
                                maximum=float(data.max()) if len(data) else np.nan))
    return distributions, pd.DataFrame(records), threshold


ORDER = ('Isocortex', 'OLF', 'HPF', 'CTXsp', 'STR', 'PAL',
         'TH', 'HY', 'MB', 'P', 'MY', 'CBX', 'CBN')
REGION_GAP = 1.32
POSITIONS = np.arange(len(ORDER)) * REGION_GAP
FIGURE_WIDTH = 28 * 1.32

STRUCTURES = ((0, 3, 'Cerebral cortex'), (4, 5, 'Cerebral nuclei'),
              (6, 8, 'Interbrain & Midbrain'), (9, 12, 'Hindbrain & Cerebellum'))
STRUCTURE_COLORS = ('#477ba4', '#65936a', '#a478aa', '#c28b52')


def structure_labels(ax, y=-.16, label_gap=.07):
    for (first, last, label), color in zip(STRUCTURES, STRUCTURE_COLORS):
        ax.plot([POSITIONS[first]-.43, POSITIONS[last]+.43], [y, y], color=color, lw=4,
                transform=ax.get_xaxis_transform(), clip_on=False)
        display_label = label
        ax.text((POSITIONS[first]+POSITIONS[last])/2, y-label_gap, display_label, ha='center', va='top',
                fontsize=STRUCTURE_FONT_SIZE, fontweight='normal', color=color, transform=ax.get_xaxis_transform())


def style_axes(ax):
    ax.set_xlim(POSITIONS[0]-.6, POSITIONS[-1]+.6)
    ax.set_xticks(POSITIONS, ORDER)
    ax.tick_params(axis='both', labelsize=TICK_FONT_SIZE, width=2.4, length=7)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(2.4)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(False, which='both', axis='both')
    ax.set_axisbelow(True)


def save_outputs(conn, values, groups, output_dir, gene=False, png_dpi=600, overview_dpi=300):
    # overview_dpi is retained for compatibility; only one figure is generated.
    unknown = {k: v for k, v in groups.items() if k not in ORDER and len(v)}
    if unknown:
        raise ValueError(f'Unmapped regions outside BSTRUCTS13: {unknown}')
    groups = {k: groups.get(k, []) for k in ORDER}
    if (conn.to_numpy() < 0).any():
        raise ValueError('Connectivity strengths must be nonnegative.')
    output_dir.mkdir(parents=True, exist_ok=True)
    distributions, summary, threshold = collect(conn, values, groups, gene)
    prefix = 'gene_correlation' if gene else 'connectivity'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': TICK_FONT_SIZE, 'font.weight': 'normal', 'axes.labelweight': 'normal', 'axes.titleweight': 'normal', 'mathtext.fontset': 'dejavusans', 'mathtext.default': 'regular'})
    rng = np.random.default_rng(2026)
    if gene:
        from matplotlib.patches import Patch
        fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
        colors = ('#a6cee3', '#59ad80', '#e76f51')
        labels = ('All pairs', 'Connected pairs', 'Strongly connected pairs')
        for version, offset, color in zip(VERSIONS, (-.25, 0, .25), colors):
            for pos, category in zip(POSITIONS, ORDER):
                data = distributions[version][category]
                if not len(data):
                    if version == 'strong':
                        continue
                    ax.text(pos+offset, .025, '0', rotation=90, fontsize=ANNOTATION_COUNT_FONT_SIZE,
                            ha='center', transform=ax.get_xaxis_transform(), color=color)
                    continue
                ax.boxplot([data], positions=[pos+offset], widths=.21,
                           patch_artist=True, manage_ticks=False, showfliers=True,
                           boxprops={'facecolor': color, 'edgecolor': '#444444', 'linewidth': 2.2},
                           medianprops={'color': '#222222', 'linewidth': 2.8},
                           whiskerprops={'color': '#555555', 'linewidth': 2.2}, capprops={'color': '#555555', 'linewidth': 2.2},
                           flierprops={'marker': 'o', 'markersize': 8,
                                       'markerfacecolor': color, 'markeredgecolor': color, 'alpha': .8})
        off_diagonal = values.to_numpy()[~np.eye(len(values), dtype=bool)]
        transcriptomic_threshold = float(off_diagonal.mean() + off_diagonal.std(ddof=0))
        boundary = ax.axhline(transcriptomic_threshold, color='#909090', ls='--', lw=2.8,
                              label=f'Mean + SD = {transcriptomic_threshold:.3f}', zorder=4)
        legend = ax.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(colors, labels)] + [boundary],
                           loc='upper center', bbox_to_anchor=(.5, 1.20), ncol=4,
                           frameon=False, fontsize=LEGEND_FONT_SIZE)
        for line in legend.get_lines():
            line.set_linewidth(2 * boundary.get_linewidth())
        ax.set_ylabel('Transcriptomic similarity', fontsize=LABEL_FONT_SIZE)
        ax.set_title('Intra-structure transcriptomic similarity', fontsize=TITLE_FONT_SIZE, pad=132)
        style_axes(ax)
        structure_labels(ax)
        fig.subplots_adjust(left=3.3/FIGURE_WIDTH, right=1-.33/FIGURE_WIDTH, bottom=.26, top=.74)
        filename = 'gene_correlation_grouped_boxplot.png'
        densities = None
    else:
        from matplotlib.patches import Rectangle
        fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
        grid = fig.add_gridspec(2, 1, height_ratios=(9, 1), hspace=.08)
        ax = fig.add_subplot(grid[0])
        density_ax = fig.add_subplot(grid[1], sharex=ax)
        densities = []
        for pos, category in zip(POSITIONS, ORDER):
            data = distributions['positive'][category]
            log_data = np.log(data)
            if len(data) > 1 and np.ptp(log_data) > 0:
                parts = ax.violinplot([log_data], positions=[pos], widths=.8,
                                      showmeans=True, showmedians=False, showextrema=False, points=300)
                for body in parts['bodies']:
                    body.set(facecolor='#b5d8c6', edgecolor='#719984', linewidth=2.2, alpha=1)
                parts['cmeans'].set(color='#547d66', linewidth=2.8)
            elif len(data):
                ax.hlines(log_data[0], pos-.25, pos+.25, color='#719984', lw=2.8)
            else:
                ax.text(pos, .03, '0', ha='center', fontsize=ANNOTATION_COUNT_FONT_SIZE, transform=ax.get_xaxis_transform())
            strong = distributions['strong'][category]
            ax.text(pos, .90, f'{len(strong)}', color='#e65f3c',
                    ha='center', va='bottom', fontsize=ANNOTATION_COUNT_FONT_SIZE,
                    transform=ax.get_xaxis_transform(), zorder=6)
            ax.scatter(pos+rng.uniform(-.15, .15, len(strong)), np.log(strong),
                       s=144, c='#e65f3c', edgecolors='white', linewidths=.65, zorder=5,
                       label='Strongly connected pairs' if pos == 0 else None)
            n_total = len(distributions['all'][category])
            ax.text(pos, .025, f'{n_total}', color='black',
                    ha='center', va='bottom', fontsize=TOTAL_COUNT_FONT_SIZE,
                    transform=ax.get_xaxis_transform(), zorder=6)
            density = 100*len(data)/n_total if n_total else np.nan
            densities.append(density)
            density_ax.add_patch(Rectangle((pos-.37, .10), .74, .25, color='#e8f0eb', lw=0))
            if n_total:
                density_ax.add_patch(Rectangle((pos-.37, .10), .74*density/100, .25, color='#719984', lw=0))
            density_ax.text(pos, .53, f'{density:.1f}%' if n_total else 'N/A',
                            ha='center', va='center', fontsize=COUNT_FONT_SIZE, fontweight='normal')
        if threshold > 0:
            ax.axhline(np.log(threshold), color='#ad4d36', ls='--', lw=2.4,
                       label=f'ln(raw mean + 3 SD) = {np.log(threshold):.3f}')
        ax.margins(y=.22)  # Reserve clear bands for enlarged n/N annotations.
        ax.set_ylabel('ln(connectivity strength)', fontsize=LABEL_FONT_SIZE)
        ax.yaxis.set_label_coords(-.045, .65)
        ax.set_title('Intra-structure connectivity', fontsize=TITLE_FONT_SIZE, pad=132)
        legend = ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.22), ncol=2,
                           frameon=False, fontsize=LEGEND_FONT_SIZE, markerscale=2)
        # Legend dots have twice the diameter; threshold line has twice the linewidth.
        for line in legend.get_lines():
            line.set_linewidth(4.8)
        style_axes(ax)
        ax.set_xlim(POSITIONS[0]-.8, POSITIONS[-1]+.8)
        ax.tick_params(axis='x', bottom=False, labelbottom=False)
        density_ax.set_ylim(0, 1)
        density_ax.set_yticks([])
        density_ax.set_xticks(POSITIONS, ORDER, fontsize=TICK_FONT_SIZE)
        density_ax.tick_params(axis='x', length=0, pad=8)
        density_ax.spines[:].set_visible(False)
        density_ax.set_ylabel('Connection\nratio (%)', rotation=0, fontsize=RATIO_FONT_SIZE,
                              ha='right', va='center', labelpad=12)
        structure_labels(density_ax, y=-1.02, label_gap=.30)
        fig.subplots_adjust(left=3.3/FIGURE_WIDTH, right=1-.33/FIGURE_WIDTH, bottom=.26, top=.77)
        filename = 'connectivity_ln_violin.png'
    fig.savefig(output_dir / filename, dpi=png_dpi, facecolor='white')
    plt.close(fig)
    for version in VERSIONS:
        summary[summary.version == version].to_csv(output_dir / f'{prefix}_{version}_summary.csv', index=False)
    summary.to_csv(output_dir / f'{prefix}_summary.csv', index=False)
    if densities is not None:
        pd.DataFrame({'BSTRUCTS13': ORDER,
                      'n_connected': [len(distributions['positive'][k]) for k in ORDER],
                      'n_total': [len(distributions['all'][k]) for k in ORDER],
                      'connection_density_percent': densities}).to_csv(
                          output_dir / 'connectivity_density.csv', index=False)
    metadata = dict(connectivity_threshold=threshold,
                    threshold_definition='full raw connectivity mean + 3 SD (ddof=0), including diagonal',
                    plotted_threshold=float(np.log(threshold)) if threshold > 0 and not gene else None,
                    connectivity_diagonal_excluded=True, gene_diagonal_excluded=gene,
                    directed_pairs=True, x_order=list(ORDER),
                    structures={label: list(ORDER[first:last+1]) for first, last, label in STRUCTURES},
                    connectivity_transform='natural log of strictly positive strengths',
                    violin_center_line='Arithmetic mean of ln(C) among positive within-division pairs',
                    density_definition='100 * n(C > 0) / n(all within-structure off-diagonal pairs)',
                    ALL_definition='Entire matrix excluding diagonal, including between-category pairs')
    if gene:
        metadata.update(transcriptomic_threshold=transcriptomic_threshold,
                        transcriptomic_threshold_definition='full transcriptomic matrix off-diagonal mean + SD (ddof=0)',
                        plotted_threshold=transcriptomic_threshold)
    (output_dir / f'{prefix}_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Strong connectivity threshold: {threshold:.10f}\nOutput: {output_dir.resolve()}')
    return summary


def main():
    # Edit absolute paths directly; no command-line arguments or root-directory variable are required.
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    anatomy_config_path = Path('/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py')
    anatomy_tree_path = Path('/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json')
    output_dir = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/connectivity/13')
    png_dpi = 600       # Single panel: 10800 x 5400 pixels.
    overview_dpi = 300  # Three-panel overview: 5400 x 7200 pixels.
    conn = read_matrix(connectivity_path)
    groups = load_groups(conn.index, anatomy_config_path, anatomy_tree_path)
    save_outputs(conn, conn, groups, output_dir, png_dpi=png_dpi, overview_dpi=overview_dpi)



if __name__ == '__main__':
    main()

