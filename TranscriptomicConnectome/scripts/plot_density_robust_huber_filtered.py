"""深色蓝色二维直方图；沿用散点图排版，横坐标 ln(C)，剔除低于 Q1 - 3IQR 的连接后拟合。"""
from pathlib import Path
import numpy as np
import statsmodels.api as sm
from matplotlib.colors import LinearSegmentedColormap, Normalize
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                     'axes.titlesize': 16, 'axes.labelsize': 13,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.facecolor': 'white', 'pdf.fonttype': 42})


def read_pairs(connectivity, correlation):
    conn = pd.read_csv(connectivity, index_col=0)
    corr = pd.read_csv(correlation, index_col=0)
    for frame in (conn, corr):
        frame.index = frame.index.astype(str)
        frame.columns = frame.columns.astype(str)
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError('Duplicate region labels')
        if frame.shape[0] != frame.shape[1] or set(frame.index) != set(frame.columns):
            raise ValueError('Matrix must be square with matching row/column labels')
    if set(conn.index) != set(corr.index):
        raise ValueError('Connectivity and correlation region labels differ')
    labels = conn.index
    cm = conn.loc[labels, labels].to_numpy(dtype=float)
    gm = corr.loc[labels, labels].to_numpy(dtype=float)
    if not np.isfinite(cm).all() or np.any(cm < 0):
        raise ValueError('Connectivity must be finite and nonnegative')
    selected = (~np.eye(len(cm), dtype=bool)) & (cm != 0)
    i, j = np.nonzero(selected)
    raw, gene = cm[selected], gm[selected]
    if len(raw) < 3 or not np.isfinite(gene).all() or np.ptp(raw) == 0:
        raise ValueError('Need >=3 finite nonzero pairs and variable connectivity')
    if np.any(np.abs(gene) > 1 + 1e-8):
        raise ValueError('Gene correlations must lie in [-1, 1]')
    pairs = pd.DataFrame({'row_region': labels.to_numpy()[i],
                          'column_region': labels.to_numpy()[j],
                          'connectivity': raw, 'ln_connectivity': np.log(raw),
                          'gene_correlation': gene})
    return pairs, len(cm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--connectivity', type=Path, default='/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    parser.add_argument('--correlation', type=Path, default='/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv')
    parser.add_argument('--output', type=Path, default='/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/connectivity_gene_all_nonzero')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    pairs, _ = read_pairs(args.connectivity, args.correlation)
    # 在自然对数尺度上计算下侧 3IQR 围栏；仅删除低端异常值。
    ln_c = np.log(pairs.connectivity.to_numpy())
    q1, q3 = np.quantile(ln_c, [0.25, 0.75])
    iqr = q3 - q1
    lower_fence = q1 - 3 * iqr
    keep = ln_c >= lower_fence
    n_original = len(pairs)
    pairs = pairs.loc[keep].copy()
    x, y = ln_c[keep], pairs.gene_correlation.to_numpy()
    if len(x) < 3 or np.ptp(x) == 0:
        raise ValueError('Need >=3 pairs and variable ln(C) after filtering')
    print(f"ln(C) filtering: Q1={q1:.8f}, Q3={q3:.8f}, IQR={iqr:.8f}, lower fence={lower_fence:.8f}")
    print(f"Pairs: original={n_original}, removed={n_original - len(pairs)}, retained={len(pairs)}")
    xe = np.linspace(np.floor(x.min()), np.ceil(x.max()), 41)
    ye = np.linspace(.2, 1, 21)
    counts, _, _ = np.histogram2d(x, y, bins=(xe, ye))
    assert counts.sum() == len(pairs)
    # 截去原色图近白色部分，计数仍为线性映射；零计数保持白色。
    cmap = LinearSegmentedColormap.from_list('Blues_darker', plt.cm.Blues(np.linspace(.35, 1, 256)))
    cmap.set_bad('white')
    fig, ax = plt.subplots(figsize=(18, 8), layout='constrained')
    mesh = ax.pcolormesh(xe, ye, np.ma.masked_equal(counts.T, 0), cmap=cmap,
                         norm=Normalize(vmin=1, vmax=counts.max()),
                         shading='flat', edgecolors='none', rasterized=True)
    fit = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT(t=1.345)).fit(maxiter=200, tol=1e-10)
    r_squared = 1 - np.sum((y - fit.fittedvalues)**2) / np.sum((y - y.mean())**2)
    print(f"Huber fit: intercept={fit.params[0]:.8f}, slope={fit.params[1]:.8f}, descriptive R2={r_squared:.8f}, iterations={fit.fit_history['iteration']}")
    xx = np.linspace(x.min(), x.max(), 200)
    ax.plot(xx, fit.params[0] + fit.params[1]*xx, color='#D45B37', lw=2)
    ax.text(.03, .97, f'N={len(pairs)}\nrobust fit (R²={r_squared:.3f})',
            transform=ax.transAxes, va='top', fontsize=26,
            bbox=dict(facecolor='white', alpha=.9, edgecolor='none'))
    ax.set_xlabel('ln(Connectivity strength)', fontsize=34, labelpad=14)
    ax.set_ylabel('Transcriptomic similarity', fontsize=34, labelpad=14)
    ax.set_title('Connectivity strength vs Transcriptomic similarity', fontsize=32, loc='center', pad=20)
    ax.tick_params(axis='both', labelsize=28, length=6, width=1.8, pad=8)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(2)
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(.2, 1)
    ax.spines['left'].set_bounds(.2, 1)
    cb = fig.colorbar(mesh, ax=ax, pad=.025, fraction=.04)
    cb.set_label('Connections per bin', fontsize=28, labelpad=12)
    cb.ax.tick_params(labelsize=24, width=1.5, length=5)
    cb.outline.set_linewidth(1.5)
    for ext in ('png', 'pdf'):
        path = out / f'13_density_robust_huber_filtered_ln.{ext}'
        fig.savefig(path, dpi=600, bbox_inches='tight')
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()



