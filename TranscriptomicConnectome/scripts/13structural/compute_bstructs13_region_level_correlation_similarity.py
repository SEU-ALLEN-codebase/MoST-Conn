"""输出一张三组并排箱线图，全部排除对角线。

全部脑区对、连接强度>0、连接强度>全局均值+3SD；后两种均按连接矩阵筛选。
保留原脚本的有向元素计数方式（两个方向分别计数）。
与 compute_bstructs13_connectivity_similarity.py 放在同一目录运行。
固定解剖顺序，同框比较全部、非零连接和强连接脑区对。
虚线为转录组矩阵非对角线元素的 mean + SD（ddof=0），不改变连接分组。
"""
from pathlib import Path

from compute_bstructs13_connectivity_similarity import read_matrix, load_groups, save_outputs


def main():
    # 直接修改下列绝对路径，无需命令行参数或根目录变量。
    connectivity_path = Path('/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv')
    anatomy_config_path = Path('/home/csy/TranscriptomicConnectome/pylib-main/anatomy/anatomy_config.py')
    anatomy_tree_path = Path('/home/csy/TranscriptomicConnectome/pylib-main/anatomy/resources/tree.json')
    output_dir = Path('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/genetic_correlation/13')
    png_dpi = 600       # 单图 10800 × 5400 像素
    overview_dpi = 300  # 三联图 5400 × 7200 像素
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
