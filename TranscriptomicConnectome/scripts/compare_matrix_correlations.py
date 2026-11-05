"""比较两个带脑区标签的 CSV，绘制五组非对角线脑区对的相关性。

所有组排除对角线，保留 i→j 和 j→i，不进行对数转换。
均值和总体标准差使用完整原始连接矩阵（含零值、对角线及上下三角）。
边界值 mean 和 mean+3SD 分别归入不超过该边界的组。
"""

import csv
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


def read_matrix(path):
    """严格校验标签与数值；遇到缺失或无穷值报错，不静默删掉数据。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    columns = [s.strip() for s in rows[0][1:]]
    labels = [row[0].strip() for row in rows[1:]]
    n = len(labels)
    if n < 2 or len(columns) != n or any(len(row) != n + 1 for row in rows[1:]):
        raise ValueError(f"{path}: 必须为带首行、首列脑区标签的方阵")
    for axis in (labels, columns):
        if len(set(axis)) != n or any(not s for s in axis):
            raise ValueError(f"{path}: 存在重复或空白标签")
    if set(labels) != set(columns):
        raise ValueError(f"{path}: 行列脑区集合不一致")
    values = np.array([row[1:] for row in rows[1:]], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: 存在 NaN/Inf，请先处理缺失或无效数据")
    # 将列顺序调整为本矩阵的行标签顺序。
    values = values[:, [columns.index(s) for s in labels]]
    return labels, values


def compute_metrics(x, y, include_dcor=False):
    """计算 Spearman，可选计算有偏样本距离相关 dCor；不足两个样本或常量组返回 NaN。"""
    values = dict(spearman=np.nan)
    if include_dcor:
        values["dcor"] = np.nan
    if x.size < 2:
        return values
    # 先缩放以改善数值稳定性，不改变秩相关系数。
    x = x / max(float(np.max(np.abs(x))), 1e-300)
    y = y / max(float(np.max(np.abs(y))), 1e-300)
    if np.ptp(x) > 0 and np.ptp(y) > 0:
        values["spearman"] = float(spearmanr(x, y).statistic)
        if include_dcor:
            import dcor
            values["dcor"] = float(dcor.distance_correlation(x, y, method="mergesort"))
    return values


def compare(connectivity, similarity, ddof=0, include_dcor=False):
    mean = float(connectivity.mean())
    sd = float(connectivity.std(ddof=ddof))
    threshold = mean + 3 * sd
    off_diagonal = ~np.eye(connectivity.shape[0], dtype=bool)
    nonzero = off_diagonal & (connectivity != 0)
    masks = {
        "All off-diagonal pairs": off_diagonal,
        "Nonzero off-diagonal pairs": nonzero,
        "Nonzero off-diagonal pairs ≤ mean": nonzero & (connectivity <= mean),
        "Off-diagonal pairs: mean < C ≤ mean+3SD": off_diagonal & (connectivity > mean) & (connectivity <= threshold),
        "Off-diagonal pairs: C > mean+3SD": off_diagonal & (connectivity > threshold),
    }
    results = []
    for group, mask in masks.items():
        results.append({"group": group, "n_pairs": int(mask.sum()),
                        **compute_metrics(connectivity[mask], similarity[mask], include_dcor)})
    return results, mean, sd, threshold


def plot_results(results, output_dir, threshold, include_dcor=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_panel(results, output_dir, include_dcor)


def _plot_panel(results, output_dir, include_dcor=False, panel=""):

    metrics = ["spearman", "dcor"] if include_dcor else ["spearman"]
    labels = ["Spearman’s ρ", "dCor"] if include_dcor else ["Spearman’s ρ"]
    colors = ["#ED7D31", "#70AD47", "#8064A2", "#4472C4",
              "#D45087", "#008B8B", "#B58B00", "#777777",
              "#8C564B", "#17BECF"]
    fig, ax = plt.subplots(figsize=(21, 9), facecolor="white")
    ax.set_facecolor("white")
    centers = np.arange(len(metrics)) * (len(results) * 0.20 + 0.40)
    for i, (result, color) in enumerate(zip(results, colors)):
        y = centers + (i - (len(results) - 1) / 2) * 0.20
        values = [result[m] for m in metrics]
        display_group = result["group"].replace(": mean", ":\nmean").replace(": C", ":\nC")
        legend_label = f"{display_group}\n(n={result['n_pairs']:,})"
        ax.barh(y, values, height=0.17, color=color,
                label=legend_label, zorder=3)
        for pos, value in zip(y, values):
            if np.isfinite(value):
                ax.annotate(f"{value:.4f}", (value, pos),
                            xytext=(6 if value >= 0 else -6, 0),
                            textcoords="offset points", va="center",
                            ha="left" if value >= 0 else "right", fontsize=27)
            else:
                ax.text(0.02, pos, "N/A", va="center", fontsize=25)
    finite = [r[m] for r in results for m in metrics if np.isfinite(r[m])]
    ax.set_yticks([])
    ax.invert_yaxis()
    # Tick range is separate from padding needed for the bar-end labels.
    tick_min = min(0.0, np.floor(min(finite, default=0) * 10) / 10)
    ax.set_xticks(np.round(np.arange(tick_min, 0.401, 0.1), 1))
    ax.set_xlim(tick_min, max(0.48, max(finite, default=0) + 0.065))
    ax.axvline(0, color="#AAAAAA", lw=1)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", labelsize=24)  # 放大横轴刻度字号
    fig.suptitle("Similarity between the two matrices", fontsize=42, y=0.94)
    ax.set_xlabel("Spearman correlation coefficient" if not include_dcor else "Correlation coefficient", fontsize=30, labelpad=18)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="center left", bbox_to_anchor=(0.025, 0.50),
               frameon=False, fontsize=24, labelspacing=0.8,
               handlelength=1.5, handletextpad=0.6, borderaxespad=0)
    fig.subplots_adjust(left=0.51, right=0.96, top=0.84, bottom=0.16)
    suffix = "with_dcor" if include_dcor else "without_dcor"
    fig.savefig(output_dir / f"matrix_correlations{panel}_{suffix}.png", dpi=600, facecolor="white")
    fig.savefig(output_dir / f"matrix_correlations{panel}_{suffix}_preview.png", dpi=100, facecolor="white")
    plt.close(fig)


def main():
    include_dcor = False  # 改为 True 启用 dCor；也可使用命令行 --dcor。

    # 在这里配置完整路径。
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    similarity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv')
    output_dir = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connectivity", type=Path, default=connectivity_path)
    parser.add_argument("--similarity", type=Path, default=similarity_path)
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    parser.add_argument("--dcor", action="store_true", default=include_dcor)
    args = parser.parse_args()
    connectivity_path, similarity_path = args.connectivity, args.similarity
    output_dir, include_dcor = args.output_dir, args.dcor
    ddof = 0  # 总体标准差；如需样本标准差，改为 1。

    labels, connectivity = read_matrix(connectivity_path)
    other_labels, similarity = read_matrix(similarity_path)
    if set(labels) != set(other_labels):
        raise ValueError("两个矩阵的脑区集合不一致，无法逐位置比较")
    order = [other_labels.index(s) for s in labels]
    similarity = similarity[np.ix_(order, order)]
    results, mean, sd, threshold = compare(connectivity, similarity, ddof, include_dcor)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "with_dcor" if include_dcor else "without_dcor"
    with (output_dir / f"matrix_correlations_{suffix}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]) + ["connectivity_mean", "connectivity_sd", "ddof", "threshold", "weak_threshold"])
        writer.writeheader()
        for result in results:
            writer.writerow({**result, "connectivity_mean": mean, "connectivity_sd": sd,
                             "ddof": ddof, "threshold": threshold, "weak_threshold": threshold})
    plot_results(results, output_dir, threshold, include_dcor)
    print(f"mean={mean:.10g}, SD={sd:.10g}, strong_threshold={threshold:.10g}, weak_threshold={threshold:.10g}, ddof={ddof}")
    for result in results:
        print(result)
    print(f"Saved to: {output_dir}/matrix_correlations_{suffix}.png")


if __name__ == "__main__":
    main()


