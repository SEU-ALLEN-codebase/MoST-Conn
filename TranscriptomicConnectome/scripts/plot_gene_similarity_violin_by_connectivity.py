"""Show gene-similarity distributions under five connectivity conditions; output violin plot and
CSV. Requires numpy, pandas, matplotlib; no command-line arguments. Align square region-labeled
matrices without dropping regions. Mean/SD use all raw connectivity entries including zeros,
diagonals and both triangles. Groups exclude diagonal by default and retain both directions;
Connected includes mutually exclusive Marginal, Salient and Strong. Gene means are arithmetic,
untransformed and unweighted.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Use DejaVu Sans italic only for the count-symbol math text.
plt.rcParams.update({"mathtext.fontset": "dejavusans"})


def read_matrix(path):
    """Validate labels and values strictly; align columns to rows."""
    # Read the raw table first so pandas cannot conceal duplicate columns by renaming.
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False,
                      encoding="utf-8-sig")
    labels = raw.iloc[1:, 0].str.strip().tolist()
    columns = raw.iloc[0, 1:].str.strip().tolist()
    if not labels or len(labels) != len(columns):
        raise ValueError(f"输入必须为非空带标签方阵：{path}")
    for axis in (labels, columns):
        if any(not s for s in axis) or len(set(axis)) != len(axis):
            raise ValueError(f"存在空白或重复脑区标签：{path}")
    if set(labels) != set(columns):
        raise ValueError(f"行列脑区集合不同：{path}")
    values = raw.iloc[1:, 1:].apply(pd.to_numeric, errors="raise").to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"矩阵含缺失值或无穷值，请先处理：{path}")
    return pd.DataFrame(values, index=labels, columns=columns).loc[labels, labels]


def summarize(connectivity, similarity, include_diagonal=False, ddof=0):
    """Threshold statistics are independent of pair selection; empty-group means are NaN."""
    if set(connectivity.index) != set(similarity.index):
        raise ValueError("两个矩阵的脑区集合不一致，无法逐位置比较")
    similarity = similarity.loc[connectivity.index, connectivity.columns]
    c = connectivity.to_numpy(float)
    g = similarity.to_numpy(float)
    if ddof not in (0, 1) or c.size <= ddof:
        raise ValueError("ddof 必须为 0 或 1，且小于连接矩阵元素数量")
    mean = float(c.mean())
    sd = float(c.std(ddof=ddof))
    threshold = mean + 3 * sd
    eligible = np.ones(c.shape, dtype=bool)
    if not include_diagonal:
        np.fill_diagonal(eligible, False)
    conditions = [("Not connected", c == 0), ("Connected", c != 0),
                  ("Marginal connection", (c != 0) & (c <= mean)),
                  ("Salient connection", (c > mean) & (c <= threshold)), ("Strong connection", c > threshold)]
    records = []
    distributions = []
    for name, condition in conditions:
        values = g[eligible & condition]
        distributions.append(values)
        records.append({
            "group": name,
            "n_pairs": int(values.size),
            "mean_gene_similarity": float(values.mean()) if values.size else np.nan,
            "connectivity_mean": mean,
            "connectivity_sd": sd,
            "connectivity_mean_plus_3sd": threshold,
            "threshold_n_elements": int(c.size),
            "sd_ddof": ddof,
            "include_diagonal_in_groups": include_diagonal,
        })
    return pd.DataFrame(records), distributions


def plot_results(summary, distributions, output_path):
    values = summary["mean_gene_similarity"].to_numpy()
    x = np.arange(len(values))
    fig, ax = plt.subplots(figsize=(32, 21))
    colors = ["#FFFFFF", "#A9D7D6", "#CCE1E5", "#EAB75F", "#DF9754"]
    edge_colors = ["#8A9199", *colors[1:]]
    box_colors = ["#FFFFFF", *colors[1:]]
    # Match translucent violin fills over white without double blending the boxes.
    from matplotlib.colors import to_rgb
    for index in (3, 4):
        box_colors[index] = tuple(0.9 * channel + 0.1 for channel in to_rgb(colors[index]))
    for i, (value, samples) in enumerate(zip(values, distributions)):
        if samples.size:
            # Use a short line for single or constant values whose density cannot be estimated.
            if samples.size >= 2 and np.ptp(samples) > 0:
                violin = ax.violinplot(samples, positions=[i], widths=0.75,
                                       showmeans=False, showmedians=False,
                                       showextrema=False, points=200,
                                       bw_method="scott")
                body = violin["bodies"][0]
                body.set_facecolor(colors[i])
                body.set_edgecolor(edge_colors[i])
                body.set_linewidth(13.5 if i == 0 else 1.5)
                body.set_alpha(0.9 if i in (3, 4) else 1.0)
            else:
                ax.hlines(value, i - 0.25, i + 0.25, color=edge_colors[i], linewidth=27 if i == 0 else 3)
            # Black points mark arithmetic means; labels above avoid obscuring distributions.
            # Overlay quartiles, median and 1.5-IQR whiskers; omit outlier markers.
            ax.boxplot(samples, positions=[i], widths=0.15,
                       patch_artist=True, showfliers=False, manage_ticks=False,
                       boxprops={"facecolor": box_colors[i], "edgecolor": "#505050", "linewidth": 6},
                       medianprops={"color": "#505050", "linewidth": 7.5},
                       whiskerprops={"color": "#505050", "linewidth": 6},
                       capprops={"color": "#505050", "linewidth": 6},
                       zorder=3)
            ax.scatter(i, value, c="black", s=1000, edgecolors="black", linewidths=2, zorder=4)
            ax.annotate(f"Mean={value:.3f}", (i, samples.max()),
                        xytext=(0, 14), textcoords="offset points",
                        ha="center", va="bottom", fontsize=43)
        else:
            ax.text(i, 0.2, "N/A", ha="center", va="bottom", fontsize=43)
    tick_labels = []
    for row in summary.itertuples():
        group_label = 'All connected' if row.group == 'Connected' else row.group.replace(' connection', '')
        tick_labels.append(f"{group_label}\n($\\mathit{{n}}$={row.n_pairs:,})")
    ax.set_xticks(x, tick_labels, fontsize=46)
    ax.set_ylabel("Transcriptomic similarity", fontsize=55, labelpad=22)
    ax.set_xlabel("Connectivity strength distribution", fontsize=55, labelpad=28)
    ax.set_title("Transcriptomic similarity by connectivity strength", fontsize=62, pad=80)
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0.2, 1.10)
    ax.set_yticks(np.linspace(0.2, 1, 5))
    ax.spines['left'].set_bounds(0.2, 1)
    ax.spines[['left', 'bottom']].set_linewidth(2)
    ax.tick_params(axis='both', width=2)
    ax.tick_params(axis='y', labelsize=46)
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.scatter([], [], c="black", s=1000, edgecolors="black", linewidths=2, label="Mean")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.15), frameon=False, fontsize=43)
    fig.tight_layout()
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    # Configure all full paths here; no parser.
    connectivity_path = Path("/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv")
    gene_similarity_path = Path("/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv")
    output_dir = Path("/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA")
    include_diagonal = False  # True includes qualifying self-connections in all five groups.
    ddof = 0  # Population SD; use 1 for sample SD if needed. Thresholds always use the full matrix.

    connectivity = read_matrix(connectivity_path)
    similarity = read_matrix(gene_similarity_path)
    summary, distributions = summarize(connectivity, similarity, include_diagonal, ddof)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "mean_gene_similarity_summary.csv", index=False,
                   encoding="utf-8-sig")
    plot_results(summary, distributions, output_dir / "gene_similarity_violin.png")
    print(summary.to_string(index=False))
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
