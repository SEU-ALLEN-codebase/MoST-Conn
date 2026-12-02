#!/usr/bin/env python3
"""Independent script: numpy, pandas, scipy, matplotlib, statsmodels.

Configure paths in main(), then run with Python.
Figures: 600-DPI PNG and editable PDF; estimates are also exported as CSV.
Presence: empirical univariable ROC-AUC, higher similarity predicts presence.
Within-structure logistic beta uses the original unpenalized MLE and stability checks.
AUC is descriptive, not cross-validated; no direction flipping or edge-wise inference.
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
from scipy.stats import pearsonr, rankdata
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


def compute_auc(x, y):
    """Empirical ROC-AUC via average ranks (ties receive half credit).

    Raw similarity is the score; higher values predict y=1. Do not flip
    AUC values below 0.5. Constant scores yield 0.5 if both classes exist.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError('Scores and outcomes must be matching 1D arrays.')
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected finite scores and binary outcomes.')
    n_positive = int(np.sum(y == 1))
    n_negative = int(np.sum(y == 0))
    if not n_positive or not n_negative:
        return dict(estimate=np.nan, status='single_class_or_empty')
    ranks = rankdata(x, method='average')
    auc = (ranks[y == 1].sum() - n_positive*(n_positive+1)/2) / (n_positive*n_negative)
    return dict(estimate=float(auc), status='ok')


def summarize_subset(subset, dimension, scope, n_regions):
    model = compute_auc(subset[dimension].to_numpy(), subset.presence.to_numpy())
    records = [dict(method='roc_auc', outcome='presence', dimension=dimension,
                    scope=scope, n_regions=n_regions, n_pairs=len(subset),
                    n_connected=int(subset.presence.sum()), **model)]
    selected = subset[subset.presence.eq(1)]
    value, status = correlation(selected[dimension].to_numpy(),
                                selected.ln_strength.to_numpy())
    records.append(dict(method='pearson', outcome='ln_strength', dimension=dimension,
                        scope=scope, n_regions=n_regions, n_pairs=len(selected),
                        n_connected=len(selected), estimate=value, status=status))
    return records


def draw_lollipop(data, title, output_path):
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'font.size': 10, 'mathtext.fontset': 'dejavusans',
                         'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#D4A52B', '#65B49B', '#9B91CE', '#75AFDF']
    labels = ['Transcriptomic', 'Spatial', 'Ontological', 'Morphological']
    data = data.set_index('dimension').loc[list(DIMENSIONS)].reset_index()
    values = data.estimate.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    auc = data.method.iloc[0] == 'roc_auc'
    minimum_upper = 1.0 if auc else .60
    step = .10 if auc else .20
    high = max(minimum_upper, float(finite.max()) * 1.12 if finite.size else 0.)
    low = min(0., float(finite.min()) * 1.12 if finite.size else 0.)
    # Keep negative estimates visible and extend limits for larger estimates.
    high = max(minimum_upper, np.ceil((high - 1e-12) / step) * step)
    low = min(0., np.floor((low + 1e-12) / step) * step)
    if auc:
        step = .01
        low, high = .50, .55
    baseline = .5 if auc else 0.
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    fig.subplots_adjust(left=.32, right=.94, bottom=.16, top=.70)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(1.2 * plt.rcParams['axes.linewidth'])
        ax.spines[side].set_color('#999999')
    ax.tick_params(axis='x', width=1.2 * plt.rcParams['xtick.major.width'],
                   length=5, color='#999999', labelsize=12, pad=6)
    ax.tick_params(axis='y', length=0, pad=12, labelsize=13)
    y = np.arange(len(data))[::-1]
    ax.set(yticks=y, yticklabels=labels, ylim=(-.6, len(y)-.4), xlim=(low, high))
    ax.set_xticks(np.arange(low, high + step * .01, step))
    from matplotlib.ticker import FormatStrFormatter
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f' if auc else '%.1f'))
    if auc:
        ax.axvline(.5, color='#999999', linewidth=1, linestyle='--', zorder=1)
    if low < 0:
        ax.axvline(0, color='#999999', linewidth=1.2 * plt.rcParams['axes.linewidth'], zorder=1)
    annotations = []
    for yi, value, color in zip(y, values, colors):
        if np.isfinite(value):
            ax.hlines(yi, baseline, value, color=color, linewidth=3, zorder=2)
            ax.scatter(value, yi, s=145, color=color, edgecolor='none', zorder=3)
            annotations.append(ax.annotate(f'{value:.3f}', (value, yi),
                xytext=(9 if value >= baseline else -9, 0), textcoords='offset points',
                ha='left' if value >= baseline else 'right', va='center', fontsize=13,
                annotation_clip=False))
        else:
            annotations.append(ax.annotate('NA', (0, yi), xytext=(9, 0),
                textcoords='offset points', va='center', fontsize=13, color='#666666'))
    n = int(data.n_pairs.iloc[0])
    metric = 'Univariable ROC-AUC' if auc else r'Pearson $r$ on $\ln(C)$, $C>0$'
    fig.text(.60, .91, title, ha='center', va='center', fontsize=18, fontweight='bold')
    fig.text(.60, .81, f'{metric} · n = {n:,}', ha='center', va='center', fontsize=12, color='#808080')
    # Expand only when annotations would extend beyond the plotting area.
    fig.set_dpi(600)
    for _ in range(12):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [a.get_window_extent(renderer) for a in annotations]
        left_over = any(b.x0 < ax.bbox.x0 for b in boxes)
        right_over = any(b.x1 > ax.bbox.x1 for b in boxes)
        if not left_over and not right_over:
            break
        if auc:
            raise RuntimeError('AUC labels exceed the fixed 0.50-0.55 axis range.')
        if left_over:
            low -= step
        if right_over:
            high += step
        ax.set_xlim(low, high)
        ax.set_xticks(np.arange(low, high + step * .01, step))
    else:
        raise RuntimeError('Lollipop annotations do not fit.')
    fig.savefig(output_path, dpi=600, facecolor='white')
    matplotlib.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig.savefig(Path(output_path).with_suffix('.pdf'), facecolor='white')
    fig.savefig(Path(output_path).with_suffix('.svg'), facecolor='white')
    plt.close(fig)


def shared_limits(result):
    values = result.estimate.dropna()
    low = min(0., float(values.min())) if len(values) else 0.
    high = max(0., float(values.max())) if len(values) else 0.
    span = max(1., high-low)
    return float(np.floor((low-.22*span)/.2)*.2), float(np.ceil((high+.16*span)/.2)*.2)


DIMENSIONS = ('transcriptomic', 'spatial', 'ontological', 'morphological')
LABELS = ['Transcriptomic\nsimilarity', 'Spatial\ncloseness',
          'Ontological\nsimilarity', 'Morphological\nsimilarity']


def draw_structure_heatmap(result, outcome, output_path):
    methods = ['roc_auc'] if outcome == 'presence' else ['pearson']
    columns = [(method, dimension) for method in methods for dimension in DIMENSIONS]
    values = np.full((len(ORDER), len(columns)), np.nan)
    counts = []
    for i, structure in enumerate(ORDER):
        group = result[result.scope.eq(structure) & result.outcome.eq(outcome)]
        if group.n_pairs.nunique() != 1:
            raise AssertionError('Heatmap row must use identical pair counts across dimensions.')
        counts.append(int(group.n_pairs.iloc[0]))
        for j, (method, dimension) in enumerate(columns):
            values[i, j] = group[group.method.eq(method) & group.dimension.eq(dimension)].estimate.iloc[0]
    finite = values[np.isfinite(values)]
    limit = max(.1, float(np.max(np.abs(finite)))) if outcome == 'presence' and finite.size else 1.
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'font.size': 10, 'mathtext.fontset': 'dejavusans'})
    fig, ax = plt.subplots(figsize=(9.6, 7.6))
    fig.subplots_adjust(left=.24, right=.88, bottom=.16, top=.83)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#e7e7e7')
    mesh = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0. if outcome == 'presence' else -limit, vmax=1. if outcome == 'presence' else limit,
                     aspect='auto', interpolation='nearest')
    column_labels = LABELS*len(methods)
    ax.set_xticks(np.arange(len(columns)), column_labels)
    ax.set_yticks(np.arange(len(ORDER)), [f'{s}  ($n$={n})' for s, n in zip(ORDER, counts)])
    ax.tick_params(axis='both', length=0, pad=8)
    ax.set_xticks(np.arange(-.5, len(columns), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(ORDER), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.4)
    ax.tick_params(which='minor', length=0)
    ax.spines[:].set_visible(False)
    annotations = []
    for i in range(len(ORDER)):
        for j in range(len(columns)):
            value = values[i, j]
            text = f'{value:.3f}' if np.isfinite(value) else 'NA'
            color = 'white' if np.isfinite(value) and (abs(value-.5)*2 if outcome == 'presence' else abs(value)/limit) > .58 else '#222222'
            annotations.append(ax.text(j, i, text, ha='center', va='center', fontsize=10, color=color))
    if outcome == 'presence':
        title = 'Connection presence: ROC-AUC within each structure'
        ax.text(.5, 1.035, 'Univariable ROC-AUC', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=11)
        color_label = 'ROC-AUC'
    else:
        title = 'Nonzero ln connectivity strength: within each structure'
        ax.text(.5, 1.035, 'Pearson r', transform=ax.transAxes, ha='center', va='bottom', fontsize=12)
        color_label = 'Correlation coefficient'
    fig.suptitle(title + '\n109 regions', y=.965, fontsize=14)
    # This axis is a color legend, not a second comparable data panel.
    color_ax = fig.add_axes([.915, .30, .018, .39])
    fig.colorbar(mesh, cax=color_ax, label=color_label)
    note = ('n = all directed pairs within each structure. Higher similarity predicts presence; chance AUC = 0.5.\n'
            'Descriptive empirical AUC; no independent-pair significance tests.' if outcome == 'presence'
            else 'n = positive directed pairs within each structure. Strength uses natural log ln(C).\n'
                 'Each column retains every eligible pair; no averaging across structures.')
    fig.text(.03, .035, note + '\nDiagonal excluded. NA = empty subset or single-class outcome (AUC); constant variable (Pearson).', fontsize=9)
    fig.set_dpi(600)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in annotations:
        j, i = text.get_position()
        lo = ax.transData.transform((j-.48, i+.48))
        hi = ax.transData.transform((j+.48, i-.48))
        bbox = text.get_window_extent(renderer)
        if bbox.x0 < lo[0] or bbox.x1 > hi[0] or bbox.y0 < lo[1] or bbox.y1 > hi[1]:
            raise RuntimeError('Heatmap annotation does not fit its cell.')
    fig.savefig(output_path, dpi=600, facecolor='white')
    matplotlib.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig.savefig(Path(output_path).with_suffix('.pdf'), facecolor='white')
    fig.savefig(Path(output_path).with_suffix('.svg'), facecolor='white')
    plt.close(fig)


def draw_logistic_structure_heatmap(result, outcome, output_path):
    methods = ['logistic'] if outcome == 'presence' else ['pearson']
    columns = [(method, dimension) for method in methods for dimension in DIMENSIONS]
    values = np.full((len(ORDER), len(columns)), np.nan)
    counts = []
    for i, structure in enumerate(ORDER):
        group = result[result.scope.eq(structure) & result.outcome.eq(outcome)]
        if group.n_pairs.nunique() != 1:
            raise AssertionError('Heatmap row must use identical pair counts across dimensions.')
        counts.append(int(group.n_pairs.iloc[0]))
        for j, (method, dimension) in enumerate(columns):
            values[i, j] = group[group.method.eq(method) & group.dimension.eq(dimension)].estimate.iloc[0]
    finite = values[np.isfinite(values)]
    limit = max(.1, float(np.max(np.abs(finite)))) if outcome == 'presence' and finite.size else 1.
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'font.size': 10, 'mathtext.fontset': 'dejavusans'})
    fig, ax = plt.subplots(figsize=(9.6, 7.6))
    fig.subplots_adjust(left=.24, right=.88, bottom=.16, top=.83)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#e7e7e7')
    mesh = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=-limit, vmax=limit,
                     aspect='auto', interpolation='nearest')
    column_labels = ([label + rf' ($\beta_{{{symbol}}}$)' for label, symbol in zip(LABELS, ('T', 'S', 'O', 'M'))]
                     if outcome == 'presence' else LABELS*len(methods))
    ax.set_xticks(np.arange(len(columns)), column_labels)
    ax.set_yticks(np.arange(len(ORDER)), [f'{s}  ($n$={n})' for s, n in zip(ORDER, counts)])
    ax.tick_params(axis='both', length=0, pad=8)
    ax.set_xticks(np.arange(-.5, len(columns), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(ORDER), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.4)
    ax.tick_params(which='minor', length=0)
    ax.spines[:].set_visible(False)
    annotations = []
    for i in range(len(ORDER)):
        for j in range(len(columns)):
            value = values[i, j]
            text = f'{value:.3f}' if np.isfinite(value) else 'NA'
            color = 'white' if np.isfinite(value) and abs(value)/limit > .58 else '#222222'
            annotations.append(ax.text(j, i, text, ha='center', va='center', fontsize=10, color=color))
    if outcome == 'presence':
        title = 'Connection presence: Logistic effects within each structure'
        ax.text(.5, 1.035, r'Standardized coefficients $\beta$ (univariable)', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=11)
        color_label = r'Standardized coefficient $\beta$'
    else:
        title = 'Nonzero ln connectivity strength: within each structure'
        ax.text(.5, 1.035, 'Pearson r', transform=ax.transAxes, ha='center', va='bottom', fontsize=12)
        color_label = 'Correlation coefficient'
    fig.suptitle(title + '\n109 regions', y=.965, fontsize=14)
    # This axis is a color legend, not a second comparable data panel.
    color_ax = fig.add_axes([.915, .30, .018, .39])
    fig.colorbar(mesh, cax=color_ax, label=color_label)
    note = ('n = all directed pairs within each structure. Global 109-region z-score per similarity (ddof=0).\n'
            'Descriptive univariable effects; no independent-pair significance tests.' if outcome == 'presence'
            else 'n = positive directed pairs within each structure. Strength uses natural log ln(C).\n'
                 'Each column retains every eligible pair; no averaging across structures.')
    fig.text(.03, .035, note + '\nDiagonal excluded. NA = absent structure, constant variable, separation or failed estimation.', fontsize=9)
    fig.set_dpi(600)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in annotations:
        j, i = text.get_position()
        lo = ax.transData.transform((j-.48, i+.48))
        hi = ax.transData.transform((j+.48, i-.48))
        bbox = text.get_window_extent(renderer)
        if bbox.x0 < lo[0] or bbox.x1 > hi[0] or bbox.y0 < lo[1] or bbox.y1 > hi[1]:
            raise RuntimeError('Heatmap annotation does not fit its cell.')
    fig.savefig(output_path, dpi=600, facecolor='white')
    matplotlib.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig.savefig(Path(output_path).with_suffix('.pdf'), facecolor='white')
    fig.savefig(Path(output_path).with_suffix('.svg'), facecolor='white')
    plt.close(fig)


def export_logistic_beta(pairs, scopes, output_dir):
    # Identical scaling and fitting to the pre-ROC-AUC backup.
    scalers = {d: (float(pairs[d].mean()), float(pairs[d].std(ddof=0))) for d in DIMENSIONS}
    records = []
    for scope, subset, n_regions in scopes:
        for dimension in DIMENSIONS:
            center, scale = scalers[dimension]
            model = fit_logistic(subset[dimension].to_numpy(), subset.presence.to_numpy(), center, scale)
            records.append(dict(method='logistic', outcome='presence', dimension=dimension,
                                scope=scope, n_regions=n_regions, n_pairs=len(subset),
                                n_connected=int(subset.presence.sum()), similarity_center=center,
                                similarity_scale=scale, **model))
    result = pd.DataFrame(records)
    result.to_csv(output_dir/'summary_logistic_beta_109.csv', index=False)
    draw_logistic_structure_heatmap(result, 'presence', output_dir/'structures_logistic_presence_109.png')
    return result


def run(connectivity_path, similarity_paths, config_path, tree_path, mapping_path, output_dir):
    if set(similarity_paths) != set(DIMENSIONS):
        raise ValueError('Specify all four similarity matrices.')
    pairs, mapping = prepare_pairs(connectivity_path, similarity_paths,
                                    config_path, tree_path, mapping_path, 109)
    scopes = [('ALL', pairs, 109)]
    for structure in ORDER:
        subset = pairs[pairs.within_structure & pairs.source_structure.eq(structure)]
        n_regions = int(mapping.structure.eq(structure).sum())
        assert len(subset) == n_regions*(n_regions-1)
        scopes.append((structure, subset, n_regions))
    records = []
    for scope, subset, n_regions in scopes:
        for dimension in DIMENSIONS:
            records.extend(summarize_subset(subset, dimension, scope, n_regions))
    result = pd.DataFrame(records)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overall = result[result.scope.eq('ALL')]
    for method, outcome in [('roc_auc', 'presence'), ('pearson', 'ln_strength')]:
        data = overall[overall.method.eq(method)].set_index('dimension').loc[list(DIMENSIONS)].reset_index()
        title = 'Connection presence' if method == 'roc_auc' else 'Connection strength'
        draw_lollipop(data, title, output_dir/f'{method}_all_{outcome}_109.png')
    draw_structure_heatmap(result, 'presence', output_dir/'structures_roc_auc_presence_109.png')
    draw_structure_heatmap(result, 'ln_strength', output_dir/'structures_ln_strength_109.png')
    result.to_csv(output_dir/'summary_109.csv', index=False)
    export_logistic_beta(pairs, scopes, output_dir)
    print(result.to_string(index=False))
    return result, pairs, mapping


def main():
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv')
    similarity_paths = {
        'transcriptomic': Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_109x109.csv'),
        'spatial': Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_109x109_inverse_normalized_diagonalmax.csv'),
        'ontological': Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_109x109_normalized_diagonalmax.csv'),
        'morphological': Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv'),
    }
    config_path = Path('/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py')
    tree_path = Path('/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json')
    output_dir = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/logistic_ln_compact/four_dimensions_109')
    mapping_path = None
    # To use an exported mapping, set both config_path and tree_path to None.
    # mapping_path = Path('/home/csy/TranscriptomicConnectome/scripts/13structural/region_mapping.csv')
    run(connectivity_path, similarity_paths, config_path, tree_path, mapping_path, output_dir)


if __name__ == '__main__':
    main()
