"""Compare two region-labeled CSV matrices, producing six main groups and four threshold groups.
Exclude diagonals and retain both directions without log transformation. Strong/weak thresholds
use full-matrix mean + 3SD including zeros and diagonal entries; weak connections are nonzero
and do not exceed the threshold. Mean-based groups also use the full matrix. Divide nonzero
connections into four ascending strength groups; assign quantile-boundary ties to the lower
group.
"""

import csv
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.font_manager as fm
from pathlib import Path

font_dir = Path("/home/csy/TranscriptomicConnectome/fonts")  

for font_file in font_dir.glob("*.ttf"):
    fm.fontManager.addfont(str(font_file))

matplotlib.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
})

import matplotlib.pyplot as plt
from scipy.stats import spearmanr


def read_matrix(path):
    """Strictly validate labels and values; raise errors for missing or infinite values without
    silently dropping data.
    """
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
    # Align columns to this matrix's row-label order.
    values = values[:, [columns.index(s) for s in labels]]
    return labels, values


def compute_metrics(x, y, include_dcor=False):
    """Compute Spearman and optionally biased sample dCor; return NaN for fewer than two
    observations or constant groups.
    """
    values = dict(spearman=np.nan)
    if include_dcor:
        values["dcor"] = np.nan
    if x.size < 2:
        return values
    # Rescale for numerical stability without changing rank correlation.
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
    weights = connectivity[nonzero]
    q25, q50, q75 = (np.quantile(weights, [0.25, 0.50, 0.75])
                       if weights.size else (np.nan, np.nan, np.nan))
    # Split at numerical quantiles, retaining ties together; group sizes may differ.
    masks = {
        "All region pairs": off_diagonal,
        "Connected pairs": nonzero,
        "Weak-connectivity pairs": nonzero & (connectivity <= threshold),
        "High-connectivity pairs": off_diagonal & (connectivity > threshold),
        "Connected 0–25% (weakest)": nonzero & (connectivity <= q25),
        "Connected 25–50%": nonzero & (connectivity > q25) & (connectivity <= q50),
        "Connected 50–75%": nonzero & (connectivity > q50) & (connectivity <= q75),
        "Connected >75% (strongest)": nonzero & (connectivity > q75),
        "Connected at/below-mean pairs": nonzero & (connectivity <= mean),
        "Above-mean pairs": off_diagonal & (connectivity > mean),
    }
    results = []
    for group, mask in masks.items():
        results.append({"group": group, "n_pairs": int(mask.sum()),
                        **compute_metrics(connectivity[mask], similarity[mask], include_dcor)})
    return results, mean, sd, threshold


THRESHOLD_GROUPS = {
    "Weak-connectivity pairs", "High-connectivity pairs",
    "Connected at/below-mean pairs", "Above-mean pairs",
}


def plot_results(results, output_dir, threshold, include_dcor=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for panel, subset in (
        ("", [r for r in results if r["group"] not in THRESHOLD_GROUPS]),
        ("_threshold_groups", [r for r in results if r["group"] in THRESHOLD_GROUPS]),
    ):
        if subset:
            _plot_panel(subset, output_dir, include_dcor, panel)


def _plot_panel(results, output_dir, include_dcor=False, panel=""):

    metrics = ["spearman", "dcor"] if include_dcor else ["spearman"]
    labels = ["Spearman’s ρ", "dCor"] if include_dcor else ["Spearman’s ρ"]
    # Bind colors to group names so filtering panels does not shift the palette.
    group_colors = {
        "All region pairs": "#C8E2FA",
        "Connected pairs": "#A9D7D6",
        "Connected 0–25% (weakest)": "#CCE1E5",
        "Connected 25–50%": "#C5E0C8",
        "Connected 50–75%": "#A9D1C8",
        "Connected >75% (strongest)": "#75A0B1",
        "Weak-connectivity pairs": "#ED7D31",
        "High-connectivity pairs": "#70AD47",
        "Connected at/below-mean pairs": "#8064A2",
        "Above-mean pairs": "#4472C4",
    }
    colors = [group_colors[result["group"]] for result in results]
    fig, ax = plt.subplots(figsize=(21, 9), facecolor="white")
    ax.set_facecolor("white")
    centers = np.arange(len(metrics)) * (len(results) * 0.20 + 0.40)
    for i, (result, color) in enumerate(zip(results, colors)):
        y = centers + (i - (len(results) - 1) / 2) * 0.20
        values = [result[m] for m in metrics]
        display_group = result["group"].replace("All region pairs", "All region pairs")
        legend_label = f"{display_group}\n($n$={result['n_pairs']:,})"
        ax.barh(y, values, height=0.17, color=color,
                label=legend_label, zorder=3)
        for pos, value in zip(y, values):
            if np.isfinite(value):
                ax.annotate(f"{value:.3f}", (value, pos),
                            xytext=(6 if value >= 0 else -6, 0),
                            textcoords="offset points", va="center",
                            ha="left" if value >= 0 else "right", fontsize=27)
            else:
                ax.text(0.02, pos, "N/A", va="center", fontsize=25)
    finite = [r[m] for r in results for m in metrics if np.isfinite(r[m])]
    ax.set_yticks([])
    ax.invert_yaxis()
    # Tick range is separate from padding needed for the bar-end labels.
    tick_min = -0.1 if panel else 0.0
    ax.set_xticks(np.round(np.arange(tick_min, 0.401, 0.1), 1))
    ax.set_xlim(tick_min, max(0.48, max(finite, default=0) + 0.065))
    ax.axvline(0, color="#AAAAAA", lw=1)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", labelsize=24)  # Increase x-axis tick-label size.
    fig.suptitle("Similarity between the two matrices", fontsize=42, y=0.94)
    ax.set_xlabel("Spearman correlation coefficient" if not include_dcor else "Correlation coefficient", fontsize=30, labelpad=18)
    ax.legend(loc="center left", bbox_to_anchor=(1.04, 0.43), frameon=False,
              fontsize=28, labelspacing=0.5, handlelength=1.5, handletextpad=0.6, borderaxespad=0)
    fig.subplots_adjust(left=0.06, right=0.53, top=0.84, bottom=0.16)
    suffix = "with_dcor" if include_dcor else "without_dcor"
    # Remove half of the unused right margin without changing the plot layout.
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    content_right = fig.get_tightbbox(fig.canvas.get_renderer()).x1
    width, height = fig.get_size_inches()
    cropped_width = (width + min(width, content_right)) / 2
    crop = Bbox.from_bounds(0, 0, cropped_width, height)
    fig.savefig(output_dir / f"matrix_correlations{panel}_{suffix}.png", dpi=600, facecolor="white", bbox_inches=crop)
    fig.savefig(output_dir / f"matrix_correlations{panel}_{suffix}_preview.png", dpi=100, facecolor="white", bbox_inches=crop)
    plt.close(fig)


def main():
    include_dcor = False  # Set True to enable dCor; --dcor is also available.

    # Configure full paths here.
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
    ddof = 0  # Population SD; use 1 for sample SD if needed.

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
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()


