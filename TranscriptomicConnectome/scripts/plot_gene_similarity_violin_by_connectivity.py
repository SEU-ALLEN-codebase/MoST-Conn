"""按五种连接强度条件展示基因相似性分布，输出小提琴图和统计 CSV。

依赖：numpy、pandas、matplotlib。直接运行，无命令行参数。
输入为首行、首列含脑区标签的方阵；按标签对齐，禁止静默丢弃脑区。
mean 和 SD 始终基于原始连接矩阵全部元素（含零、对角线、上下三角）。
分组默认排除对角线，保留 i→j 与 j→i；Connected 包含后三组；Marginal、Salient、Strong 互斥。
基因相似性直接取输入矩阵数值的算术平均，不做变换或连接强度加权。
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
    """严格检查标签和数值，并将列顺序对齐到行顺序。"""
    # 先按原始表读取，避免 pandas 自动修改重复列名而掩盖问题。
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
    """阈值统计与脑区对筛选相互独立；空组平均值为 NaN。"""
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
            # 单个值或常数分布无法估计密度，改用短横线表示。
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
            # 黑点为算术平均值；顶部文字给出均值，避免遮挡分布。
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
    # 所有完整路径均在这里配置；不使用 parser。
    connectivity_path = Path("/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv")
    gene_similarity_path = Path("/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv")
    output_dir = Path("/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA")
    include_diagonal = False  # 改为 True，五组均包含满足条件的自身连接。
    ddof = 0  # 总体 SD；若需要样本 SD 可改为 1。阈值始终使用整个矩阵。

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
