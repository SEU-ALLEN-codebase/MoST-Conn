"""Plot three adjacent box plots excluding the diagonal: all pairs, C > 0, and C > global mean +
3SD. Select the latter two using connectivity. Count reciprocal directions separately. Run
alongside compute_bstructs13_connectivity_similarity.py. Use a fixed anatomical order. The
dashed line is mean + SD (ddof=0) of off-diagonal transcriptomic entries and does not change
connectivity groups.
"""
from pathlib import Path

from compute_bstructs13_connectivity_similarity import read_matrix, load_groups, save_outputs


def main():
    # Edit absolute paths directly; no command-line arguments or root-directory variable are required.
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    anatomy_config_path = Path('/home/csy/TranscriptomicConnectome/pylib-main/anatomy/anatomy_config.py')
    anatomy_tree_path = Path('/home/csy/TranscriptomicConnectome/pylib-main/anatomy/resources/tree.json')
    output_dir = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/genetic_correlation/13')
    png_dpi = 600       # Single panel: 10800 x 5400 pixels.
    overview_dpi = 300  # Three-panel overview: 5400 x 7200 pixels.
    correlation_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv')
    conn = read_matrix(connectivity_path)
    corr = read_matrix(correlation_path)
    if set(conn.index) != set(corr.index):
        raise ValueError('连接矩阵与基因矩阵必须包含相同脑区，避免取交集改变强连接阈值。')
    corr = corr.loc[conn.index, conn.index]
    groups = load_groups(conn.index, anatomy_config_path, anatomy_tree_path)
    save_outputs(conn, corr, groups, output_dir, gene=True, png_dpi=png_dpi, overview_dpi=overview_dpi)


if __name__ == '__main__':
    main()
