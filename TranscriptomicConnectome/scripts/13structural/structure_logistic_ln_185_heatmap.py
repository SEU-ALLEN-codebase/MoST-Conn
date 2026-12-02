#!/usr/bin/env python3
"""Independent script: numpy, pandas, scipy, matplotlib, statsmodels.

Configure all absolute Linux paths directly in main(), then run with python3.
Figures: 600-DPI PNG only. No preview, PDF, SVG, or other result files are written.
Every off-diagonal direction is retained; zero connectivity denotes absence.
Strength analysis uses natural logarithms only for strictly positive connections.
"""

import ast
import warnings
import statsmodels.api as sm
from scipy.special import expit
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from matplotlib.ticker import MaxNLocator

ORDER = ('Isocortex', 'OLF', 'HPF', 'CTXsp', 'STR', 'PAL',
         'TH', 'HY', 'MB', 'P', 'MY', 'CBX', 'CBN')


def read_matrix(path):
    frame = pd.read_csv(path, index_col=0)
    if (frame.empty or not frame.index.is_unique or not frame.columns.is_unique
            or set(frame.index) != set(frame.columns)):
        raise ValueError(f'Expected a nonempty square matrix with unique region labels: {path}')
    frame = frame.loc[frame.index, frame.index].astype(float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f'Nonfinite values in {path}; no silent pair deletion allowed.')
    return frame


def load_mapping(labels, config_path, tree_path, mapping_path=None):
    """Same deepest-ancestor BSTRUCTS13 rule as the existing structural scripts.

    Supply both anatomy paths, or set BOTH to None to use the exported mapping.
    There is no silent fallback when a configured anatomy file is missing.
    """
    if config_path is not None and tree_path is not None:
        config = ast.parse(Path(config_path).read_text(encoding='utf-8-sig'))
        cats = next(ast.literal_eval(n.value) for n in config.body
                    if isinstance(n, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == 'BSTRUCTS13' for t in n.targets))
        anatomy = {r['acronym']: r for r in json.loads(
            Path(tree_path).read_text(encoding='utf-8-sig'))}
        assignments = []
        for region in labels:
            ancestry = anatomy.get(region, {}).get('structure_id_path', [])
            group = next((cats[k] for k in reversed(ancestry) if k in cats), None)
            assignments.append(group)
        mapping = pd.DataFrame({'region': labels, 'structure': assignments})
    elif config_path is None and tree_path is None and mapping_path is not None:
        mapping = pd.read_csv(mapping_path)
        if not mapping.region.is_unique or not set(labels).issubset(set(mapping.region)):
            raise ValueError('Exported mapping must cover every selected region uniquely.')
        mapping = mapping.set_index('region').loc[labels].rename_axis('region').reset_index()
    else:
        raise ValueError('Specify both anatomy files, or an explicit exported mapping.')
    if mapping.structure.isna().any() or not mapping.structure.isin(ORDER).all():
        raise ValueError('Unmapped regions or structures outside BSTRUCTS13.')
    return mapping


def correlation(x, y):
    if len(x) < 2:
        return np.nan, 'fewer_than_2_pairs'
    if np.ptp(x) == 0:
        return np.nan, 'constant_similarity'
    if np.ptp(y) == 0:
        return np.nan, 'constant_outcome'
    value = float(pearsonr(x, y)[0])
    if not np.isclose(value, np.corrcoef(x, y)[0, 1], atol=1e-12):
        raise AssertionError('Independent correlation calculation disagrees.')
    return value, 'ok'


def prepare_pairs(connectivity_path, similarity_paths, config_path, tree_path,
                  mapping_path, expected_regions):
    conn = read_matrix(connectivity_path)
    if len(conn) != expected_regions or (conn.to_numpy() < 0).any():
        raise ValueError(f'Expected {expected_regions} regions and nonnegative connectivity.')
    matrices = {name: read_matrix(path) for name, path in similarity_paths.items()}
    for name, matrix in matrices.items():
        if set(matrix.index) != set(conn.index):
            raise ValueError(f'{name}: brain-region set differs from connectivity.')
        matrices[name] = matrix.loc[conn.index, conn.index]
    mapping = load_mapping(conn.index.tolist(), config_path, tree_path, mapping_path)
    groups = mapping.set_index('region').loc[conn.index, 'structure'].to_numpy()
    labels = conn.index.to_numpy()
    i, j = np.where(~np.eye(len(conn), dtype=bool))
    pairs = pd.DataFrame({'source': labels[i], 'target': labels[j],
                          'source_structure': groups[i], 'target_structure': groups[j],
                          'connectivity': conn.to_numpy()[i, j]})
    pairs['presence'] = (pairs.connectivity > 0).astype(int)
    pairs['within_structure'] = pairs.source_structure == pairs.target_structure
    pairs['ln_strength'] = np.nan
    positive = pairs.connectivity > 0
    pairs.loc[positive, 'ln_strength'] = np.log(pairs.loc[positive, 'connectivity'])
    for name, matrix in matrices.items():
        pairs[name] = matrix.to_numpy()[i, j]
    assert len(pairs) == expected_regions * (expected_regions - 1)
    return pairs, mapping


def fit_logistic(x, y, center, scale):
    """Unpenalized intercept+slope MLE; no naive independent-edge inference."""
    empty = dict(estimate=np.nan, intercept=np.nan, odds_ratio=np.nan)
    if len(y) < 3:
        return dict(**empty, status='insufficient_pairs')
    if np.ptp(y) == 0:
        return dict(**empty, status='constant_outcome')
    if np.ptp(x) == 0 or not np.isfinite(scale) or scale <= 0:
        return dict(**empty, status='constant_similarity')
    # In the intercept + one-predictor model this detects complete/quasi separation.
    absent, present = x[y == 0], x[y == 1]
    if absent.max() <= present.min() or present.max() <= absent.min():
        return dict(**empty, status='complete_or_quasi_separation')
    z = (x - center) / scale
    design = np.column_stack([np.ones(len(z)), z])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            fit = sm.Logit(y, design).fit(method='newton', maxiter=200, tol=1e-10, disp=False)
        params = np.asarray(fit.params)
        probability = expit(design @ params)
        score = design.T @ (y - probability)
        information = design.T @ ((probability * (1-probability))[:, None] * design)
        if (not fit.mle_retvals['converged'] or not np.isfinite(params).all()
                or np.max(np.abs(score)) > 1e-6 * len(y)
                or np.linalg.eigvalsh(information).min() <= 1e-10):
            return dict(**empty, status='unstable_or_nonconverged')
        beta = float(params[1])
        return dict(estimate=beta, intercept=float(params[0]),
                    odds_ratio=float(np.exp(beta)) if beta < 709 else np.inf, status='ok')
    except (Warning, ValueError, np.linalg.LinAlgError, OverflowError) as error:
        return dict(**empty, status='fit_failed_' + type(error).__name__)


def summarize_subset(subset, dimension, scope, n_regions, scaler):
    center, scale = scaler
    model = fit_logistic(subset[dimension].to_numpy(), subset.presence.to_numpy(), center, scale)
    records = [dict(method='logistic', outcome='presence', dimension=dimension,
                    scope=scope, n_regions=n_regions, n_pairs=len(subset),
                    n_connected=int(subset.presence.sum()), similarity_center=center,
                    similarity_scale=scale, **model)]
    selected = subset[subset.presence.eq(1)]
    value, status = correlation(selected[dimension].to_numpy(),
                                selected.ln_strength.to_numpy())
    records.append(dict(method='pearson', outcome='ln_strength', dimension=dimension,
                        scope=scope, n_regions=n_regions, n_pairs=len(selected),
                        n_connected=len(selected), estimate=value, status=status))
    return records


def draw_bars(data, labels, title, note, output_path, limits, separate_overall=False):
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'font.size': 10, 'mathtext.fontset': 'dejavusans',
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(12, 5.6) if separate_overall else (8, 5.2))
    fig.subplots_adjust(left=.09 if separate_overall else .12, right=.98, bottom=.26, top=.81)
    x = np.arange(len(data), dtype=float)
    if separate_overall:
        x[-1] += .9
    values = data.estimate.to_numpy()
    valid = np.isfinite(values)
    color = '#477ba4' if data.outcome.iloc[0] == 'presence' else '#6CA781'
    colors = [color] * len(data)
    if separate_overall and data.outcome.iloc[0] == 'presence':
        colors[-1] = '#52636d'
    bars = ax.bar(x[valid], values[valid], width=.64,
                  color=np.asarray(colors)[valid], edgecolor='none', zorder=3)
    ax.axhline(0, color='.45', lw=.8, zorder=2)
    if separate_overall:
        ax.axvline((x[-2]+x[-1])/2, color='.7', lw=.8, ls='--', zorder=1)
    method_label = {'pearson': 'Pearson r', 'logistic': r'Standardized coefficient $\beta_T$'}[data.method.iloc[0]]
    ax.set(xticks=x, xticklabels=labels, xlim=(x[0]-.65, x[-1]+.65),
           ylim=limits, ylabel=method_label)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(axis='x', length=0, pad=8)
    if separate_overall:
        plt.setp(ax.get_xticklabels(), rotation=35, ha='right', rotation_mode='anchor')
    annotations = []
    for i, row in enumerate(data.itertuples()):
        annotations.append(ax.text(x[i], .025, rf'$n$={row.n_pairs}',
                                   transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=9))
        if np.isfinite(row.estimate):
            positive = row.estimate >= 0
            label = f'{row.estimate:.3f}'
            annotations.append(ax.annotate(label, (x[i], row.estimate),
                                           xytext=(0, 6 if positive else -6), textcoords='offset points',
                                           ha='center', va='bottom' if positive else 'top', fontsize=9))
        else:
            annotations.append(ax.annotate('NA', (x[i], 0), xytext=(0, 6),
                                           textcoords='offset points', ha='center', va='bottom', fontsize=9))
    ax.set_title(title, fontsize=13, pad=22)
    fig.text(.09 if separate_overall else .12, .055, note + '\n'
             'Directed pairs; diagonal excluded. NA: not estimable; see console status.', fontsize=9)
    # PNG-only QA: check annotation geometry at the same resolution as the export.
    fig.set_dpi(600)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [artist.get_window_extent(renderer).expanded(1.01, 1.03) for artist in annotations]
    if any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i+1:]):
        raise RuntimeError('Overlapping numeric annotations; enlarge the figure.')
    if any(b.x0 < ax.bbox.x0 or b.x1 > ax.bbox.x1 or b.y0 < ax.bbox.y0 or b.y1 > ax.bbox.y1 for b in boxes):
        raise RuntimeError('Numeric annotation outside the plot area; expand limits.')
    fig.savefig(output_path, dpi=600, facecolor='white')
    plt.close(fig)


def draw_dual_horizontal_dotplot(logistic_data, pearson_data, output_path):
    """Additional output only: horizontal two-column dot plot.

    This function does not alter any calculation logic or existing outputs.
    """
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'font.size': 14, 'mathtext.fontset': 'dejavusans',
                         'axes.spines.top': False, 'axes.spines.right': False})

    labels = list(logistic_data.scope)
    y = np.arange(len(labels), dtype=float)

    logistic_vals = logistic_data.estimate.to_numpy(dtype=float)
    pearson_vals = pearson_data.estimate.to_numpy(dtype=float)

    log_valid = np.isfinite(logistic_vals)
    pear_valid = np.isfinite(pearson_vals)

    finite_log = logistic_vals[log_valid]
    finite_pear = pearson_vals[pear_valid]

    def padded_limits(values, minimum_halfspan=0.35):
        if len(values) == 0:
            return (-1.0, 1.0)
        low = min(0.0, float(np.min(values)))
        high = max(0.0, float(np.max(values)))
        span = high - low
        pad = max(0.12 * span, minimum_halfspan) if span > 0 else minimum_halfspan
        return low - pad, high + pad

    log_xlim = padded_limits(finite_log, minimum_halfspan=0.45)
    pear_xlim = padded_limits(finite_pear, minimum_halfspan=0.10)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.6), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.12, top=0.86, wspace=0.22)

    panel_specs = [
        (axes[0], logistic_vals, log_valid, '#477ba4',
         r'Connection presence: standardized coefficient $\beta_T$',
         'Univariable Logistic', log_xlim),
        (axes[1], pearson_vals, pear_valid, '#6CA781',
         'ln(connectivity strength): Pearson r',
         'Connected pairs only (C > 0)', pear_xlim),
    ]

    for ax, values, valid, color, xlabel, title, xlim in panel_specs:
        ax.axvline(0, color='.55', lw=1.0, ls='--', zorder=1)
        for yi, value, is_valid in zip(y, values, valid):
            if not is_valid:
                ax.plot([0], [yi], marker='x', markersize=8, mew=1.5, color='.55', zorder=4)
                ax.annotate('NA', (0, yi), xytext=(6, 0), textcoords='offset points',
                            ha='left', va='center', fontsize=12, color='.35')
                continue
            ax.hlines(yi, 0, value, color=color, lw=2.4, zorder=2)
            ax.plot(value, yi, 'o', color=color, markersize=8.5, zorder=3)
            offset = 8 if value >= 0 else -8
            ax.annotate(f'{value:.2f}', (value, yi), xytext=(offset, 0), textcoords='offset points',
                        ha='left' if value >= 0 else 'right', va='center', fontsize=12)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, fontsize=14)
        ax.set_title(title, fontsize=15, pad=12)
        ax.tick_params(axis='both', labelsize=13)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_ylim(-0.7, len(labels) - 0.3)
        ax.axhline(len(labels) - 1.5, color='.75', lw=1.0, ls=':', zorder=1)
        ax.spines['left'].set_color('.6')
        ax.spines['bottom'].set_color('.6')

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=13)
    axes[1].tick_params(axis='y', left=False, labelleft=False)
    axes[0].invert_yaxis()

    fig.suptitle('Transcriptomic similarity: structures and overall', fontsize=17, y=0.96)
    fig.text(0.18, 0.04,
             'Additional summary plot only; original outputs are preserved. '
             'Dashed vertical line marks 0. Dotted horizontal separator isolates Overall (185).',
             fontsize=11)
    fig.savefig(output_path, dpi=600, facecolor='white')
    plt.close(fig)


def draw_dual_heatmap(result, output_path):
    from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.cm import ScalarMappable

    labels = list(ORDER) + ['Overall']
    scopes = list(ORDER) + ['ALL']
    values = [result[result.method.eq(m)].set_index('scope').loc[scopes, 'estimate'].to_numpy(float)
              for m in ('logistic', 'pearson')]
    # Blue negative, white zero, red positive; independent symmetric scales.
    cmap = LinearSegmentedColormap.from_list('blue_white_red',
        ['#053061', '#2166ac', '#67a9cf', '#d1e5f0', '#f7f7f7',
         '#fddbc7', '#ef8a62', '#b2182b', '#67001f'])
    x = np.arange(14, dtype=float)
    x[-1] += .23
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'font.size': 16, 'mathtext.fontset': 'dejavusans'}):
        fig = plt.figure(figsize=(17.5, 5.1), facecolor='white')
        ax = fig.add_axes([.15, .29, .835, .63])
        ax.set_xlim(-.5, x[-1]+.5)
        ax.set_ylim(-.83, 2.0)
        ax.axis('off')
        for i, name in enumerate(labels):
            ax.text(x[i], 1.83, name, ha='center', va='center', fontsize=16)
        norms = []
        for j, (row, name) in enumerate(zip(values, (r'Logistic $\beta$', 'Pearson r'))):
            finite = row[np.isfinite(row)]
            vmax = max(float(np.max(np.abs(finite))) if finite.size else 0., 1e-12)
            norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
            norms.append(norm)
            y = 1.05-j*.67
            ax.text(-.62, y+.29, name, ha='right', va='center', fontsize=19, clip_on=False)
            for xi, v in zip(x, row):
                rgba = cmap(norm(v)) if np.isfinite(v) else (.84,.84,.84,1)
                ax.add_patch(FancyBboxPatch((xi-.47,y), .94,.59,
                    boxstyle='round,pad=0,rounding_size=0.055', facecolor=rgba, edgecolor='none'))
                lum = .2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                ax.text(xi, y+.295, f'{v:.2f}' if np.isfinite(v) else 'NA',
                        ha='center', va='center', fontsize=18,
                        color='white' if lum < .52 else '#25343b')
        groups = [(0,3,'Cerebral cortex','#477ba4'),(4,5,'Cerebral nuclei','#719b70'),
                  (6,8,'Interbrain & Midbrain','#ac86b8'),(9,12,'Hindbrain & Cerebellum','#bc8d58')]
        for a,b,name,color in groups:
            ax.plot([x[a]-.47,x[b]+.47],[.25,.25],color=color,lw=2.8,solid_capstyle='butt')
            ax.text((x[a]+x[b])/2,.07,name,ha='center',va='center',color=color,fontsize=15)
        # Separate numeric scales, same diverging palette, to avoid conflating beta and r.
        for j,(norm,name) in enumerate(zip(norms,(r'Logistic $\beta$', 'Pearson r'))):
            cax = fig.add_axes([.29+j*.40,.145,.23,.037])
            cb = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',
                              ticks=[norm.vmin,0,norm.vmax])
            cb.outline.set_visible(False)
            cb.ax.set_xticklabels([f'{norm.vmin:.2f}','0',f'{norm.vmax:.2f}'])
            cb.ax.tick_params(labelsize=13,length=0,pad=4)
            cb.ax.set_title(name,fontsize=14,pad=7)
        fig.text(.27,.165,'Negative',ha='right',va='center',fontsize=16)
        fig.text(.94,.165,'Positive',ha='left',va='center',fontsize=16)
        fig.savefig(output_path,dpi=600,facecolor='white')
        plt.close(fig)


def shared_limits(result):
    values = result.estimate.dropna()
    low = min(0., float(values.min())) if len(values) else 0.
    high = max(0., float(values.max())) if len(values) else 0.
    span = max(1., high-low)
    return float(np.floor((low-.22*span)/.2)*.2), float(np.ceil((high+.16*span)/.2)*.2)


def run(connectivity_path, gene_path, config_path, tree_path, mapping_path, output_dir):
    pairs, mapping = prepare_pairs(connectivity_path, {'transcriptomic': gene_path},
                                   config_path, tree_path, mapping_path, 185)
    # One common SD across all 185-region off-diagonal pairs, reused in all structures.
    scaler = (float(pairs.transcriptomic.mean()), float(pairs.transcriptomic.std(ddof=0)))
    records = []
    for structure in ORDER:
        subset = pairs[pairs.within_structure & pairs.source_structure.eq(structure)]
        n_regions = int(mapping.structure.eq(structure).sum())
        assert len(subset) == n_regions*(n_regions-1)
        records.extend(summarize_subset(subset, 'transcriptomic', structure, n_regions, scaler))
    records.extend(summarize_subset(pairs, 'transcriptomic', 'ALL', 185, scaler))
    result = pd.DataFrame(records)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for method, outcome in [('logistic', 'presence'), ('pearson', 'ln_strength')]:
        data = result[result.method.eq(method)].set_index('scope').loc[list(ORDER)+['ALL']].reset_index()
        limits = shared_limits(data if method == 'logistic' else result[result.outcome.eq('ln_strength')])
        title = 'Connection presence: univariable Logistic' if method == 'logistic' else 'ln(connectivity strength), C > 0'
        note = ('n = all eligible pairs; standardized coefficients; global 185-region SD (ddof=0).' if method == 'logistic'
                else 'n = pairs with C > 0; ln = natural logarithm.')
        draw_bars(data, list(ORDER)+['Overall (185)'], 'Transcriptomic similarity: structures and overall\n'+title,
                  note, output_dir/f'{method}_{outcome}_185.png', limits, separate_overall=True)
    # Additional output: scheme-2 style horizontal dual dot plot.
    logistic_data = result[result.method.eq('logistic')].set_index('scope').loc[list(ORDER)+['ALL']].reset_index()
    logistic_data['scope'] = list(ORDER) + ['Overall (185)']
    pearson_data = result[result.method.eq('pearson')].set_index('scope').loc[list(ORDER)+['ALL']].reset_index()
    pearson_data['scope'] = list(ORDER) + ['Overall (185)']
    draw_dual_horizontal_dotplot(logistic_data, pearson_data,
                                 output_dir/'dual_horizontal_dotplot_185.png')

    draw_dual_heatmap(result, output_dir/'dual_annotated_heatmap_185.png')

    print(result.to_string(index=False))
    return result, pairs, mapping


def main():
    # Configure full Linux paths directly; output only a 600 DPI PNG. Use univariable, not multivariable, logistic models.
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    gene_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv')
    config_path = Path('/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py')
    tree_path = Path('/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json')
    output_dir = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/logistic_ln_compact/structures_185')
    mapping_path = None
    # Without anatomy files, config_path and tree_path may be None; supply both for formal analysis.
    # mapping_path = Path('/home/csy/TranscriptomicConnectome/scripts/13structural/region_mapping.csv')
    run(connectivity_path, gene_path, config_path, tree_path, mapping_path, output_dir)


if __name__ == '__main__':
    main()

