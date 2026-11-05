#!/usr/bin/env python
"""
计算连接组学 CSV 矩阵中出现的脑区两两之间的对称平均最近距离。

对称平均最近距离定义：
    d_sym(A, B) = 0.5 * ( mean_{b∈B} min_{a∈A} d(a,b)  +  mean_{a∈A} min_{b∈B} d(a,b) )

物理含义：区域 A 中每个体素到区域 B 最近体素距离的平均值，与
         区域 B 中每个体素到区域 A 最近体素距离的平均值，两者取算术平均。
         两个方向等权平均；距离仍可能受区域形状和体积影响。

脑区范围：始终包含目标脑区自身及所有后代标签的体素。
"""

import sys
import os
import time

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

# 将项目根目录加入 sys.path，确保 file_io 等模块可以被导入
_HERE = os.path.dirname(os.path.abspath(__file__))
_PYLIB_ROOT = os.path.abspath(os.path.join(_HERE, '..', 'pylib-main'))
if _PYLIB_ROOT not in sys.path:
    sys.path.insert(0, _PYLIB_ROOT)

from file_io import load_image
from anatomy.anatomy_core import parse_ana_tree


# ========================== 配置区 ==========================
CONFIG = {
    # 连接组学 CSV 文件路径，第一行/第一列为脑区 acronym
    'csv': '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv',
 
    # 标注掩码 NRRD 路径
    'mask': None,  # None 时自动使用 anatomy_config.MASK_CCF25_FILE
 
    # 体素间距（μm），顺序为 (Z, Y, X)，与 numpy 数组 shape 对应
    'spacing': (25, 25, 25),
 
    # 输出 CSV 路径，None 时自动推断为 <csv所在目录>/spatial_distance_full_regions_<N>x<N>.csv
    'output': '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv',
}

# ---------- 辅助函数 ----------

def build_region_voxel_mask(mask, region_ids):
    """
    将多个 region id 对应的体素合并成一张二值掩码。
    当 CSV 中的 acronym 对应父节点（而非叶节点）时，
    需要把该父节点所有子孙区域的体素合并起来使用。
    """
    merged = np.zeros(mask.shape, dtype=bool)
    for rid in region_ids:
        merged |= (mask == rid)
    return merged

# ---------- 核心距离计算 ----------

def compute_pairwise_distances(
    mask_path,
    region_acronyms,
    spacing=(25, 25, 25),
):
    """
    计算给定脑区之间的 N x N 对称平均最近距离矩阵（单位：mm）。

    对称平均最近距离定义：
        d_sym(A, B) = 0.5 * ( mean_{b∈B} min_{a∈A} d(a,b)
                            + mean_{a∈A} min_{b∈B} d(a,b) )

    参数
    ----------
    mask_path : str
        标注掩码 NRRD 文件路径（如 annotation_25.nrrd）。
    region_acronyms : list of str
        连接组学 CSV 中的脑区 acronym 列表。
    spacing : tuple of float
        体素间距（μm），顺序为 (Z, Y, X)，与 numpy 数组 shape 对应。

    返回
    -------
    dist_df : pd.DataFrame
        距离矩阵，行列索引均为 acronym，值的单位是 mm。
    missing : list of (str, str)
        无法解析的 acronym 列表，每项为 (acronym, 失败原因)。
    """
    spacing = tuple(spacing)

    # --- 第 1 步：加载标注掩码 ---
    print(f"[1/4] 正在加载掩码: {mask_path}")
    t0 = time.time()
    mask = load_image(mask_path)
    # SimpleITK 读入可能带有一个前导 singleton 维度，去掉它
    if mask.ndim == 4:
        mask = mask[0]
    print(f"      mask shape = {mask.shape}, 唯一标签数 = {len(np.unique(mask))} "
          f"({time.time() - t0:.1f}s)")

    # 收集 mask 中实际出现的 region id 集合
    mask_region_ids = set(np.unique(mask))

    # --- 第 2 步：将每个 acronym 解析为二值体素掩码 ---
    print(f"[2/4] 正在解析 {len(region_acronyms)} 个 acronym 到体素...")
    # 复用 anatomy_core 中的 parse_ana_tree，以 acronym 为 key
    ana_dict = parse_ana_tree(keyname='name')

    region_binary_masks = {}   # acronym -> 3D 二值数组
    missing = []

    for acro in region_acronyms:
        # 情况 A：该 acronym 根本不在 Allen tree 中
        if acro not in ana_dict:
            missing.append((acro, 'not_in_tree'))
            continue

        reg_info = ana_dict[acro]
        region_id = reg_info['id']
        descendants = reg_info['orig_ids']  # 自身 + 所有子孙节点的 id

        # 完整脑区 = 自身标签 + 所有层级的后代标签。
        # 自身 ID 出现在 atlas 中，不代表该脑区是叶节点。
        # orig_ids 已包含自身；显式加入 region_id 以保证自身不会遗漏。
        full_region_ids = set(descendants) | {region_id}
        valid_ids = sorted(full_region_ids & mask_region_ids)
        if not valid_ids:
            missing.append((acro, 'no_voxels_in_mask'))
            continue
        region_binary_masks[acro] = build_region_voxel_mask(mask, valid_ids)
        print(f"      {acro}: 合并 {len(valid_ids)} 个标签，"
              f"共 {int(region_binary_masks[acro].sum())} 个体素")

    print(f"      成功解析 {len(region_binary_masks)}/{len(region_acronyms)} 个区域；"
          f"{len(missing)} 个未能解析。")
    if missing:
        for acro, reason in missing[:10]:
            print(f"        - {acro}: {reason}")
        if len(missing) > 10:
            print(f"        ... 还有 {len(missing) - 10} 个")

    # --- 第 3 步：对每个区域做 EDT，缓存结果 ---
    # EDT = Euclidean Distance Transform
    # 对某个区域 A 做 EDT 后，每个体素的值 = 它到最近 A 体素的距离
    # 这样两两查询就变成纯索引操作，避免了 O(N^2) 次 EDT
    print(f"[3/4] 正在对每个区域做 EDT ({len(region_binary_masks)} 个)...")
    acronym_list = [a for a in region_acronyms if a in region_binary_masks]
    n = len(acronym_list)

    edt_cache = {}
    for i, acro in enumerate(acronym_list):
        t1 = time.time()
        foreground = region_binary_masks[acro]
        # ~foreground：把 A 当作背景，EDT 得到"每个体素到 A 的距离"
        edt_cache[acro] = distance_transform_edt(~foreground, sampling=spacing)
        if (i + 1) % 20 == 0 or (i + 1) == n:
            print(f"      EDT {i+1}/{n}: {acro} "
                  f"(非零体素={foreground.sum()}, {time.time() - t1:.1f}s)")

    # --- 第 4 步：组装两两对称平均距离矩阵 ---
    #
    # 核心思想：
    #   EDT_A[B体素] = B 中每个体素到 A 的最近距离（N_B 个值）
    #   → mean(d_b_to_a) = B 的体素到 A 的平均最近距离
    #   EDT_B[A体素] = A 中每个体素到 B 的最近距离（N_A 个值）
    #   → mean(d_a_to_b) = A 的体素到 B 的平均最近距离
    #   → d_sym = 0.5 * (mean(d_b_to_a) + mean(d_a_to_b))    ← 两个方向等权，保证对称
    #
    # 利用之前缓存的 EDT，可以先一次性算出所有 A→B 方向的均值，
    # 再利用对称性 d_sym(A,B)=d_sym(B,A) 填另一半和对角线，省掉 O(N^2/2) 次查询。
    print("[4/4] 正在组装两两对称平均距离矩阵...")
    dist_matrix_um = np.zeros((n, n), dtype=np.float64)

    for i, acro_a in enumerate(acronym_list):
        edt_a = edt_cache[acro_a]
        mask_a = region_binary_masks[acro_a]
        for j in range(i + 1, n):
            acro_b = acronym_list[j]
            mask_b = region_binary_masks[acro_b]

            # B 中每个体素到 A 的最近距离 → 取均值
            mean_b_to_a = edt_a[mask_b].mean()
            # A 中每个体素到 B 的最近距离 → 取均值（复用 edt_cache[acro_b]）
            mean_a_to_b = edt_cache[acro_b][mask_a].mean()

            # 对称平均
            d_sym = 0.5 * (mean_b_to_a + mean_a_to_b)
            dist_matrix_um[i, j] = d_sym
            dist_matrix_um[j, i] = d_sym  # 对称性，直接回填

    # 单位转换：μm → mm
    dist_matrix_mm = dist_matrix_um / 1000.0

    dist_df = pd.DataFrame(dist_matrix_mm, index=acronym_list, columns=acronym_list)
    nonzero = dist_df.values[dist_df.values > 0]
    print(f"      完成。Shape = {dist_df.shape}")
    if nonzero.size:
        print(f"      非零距离范围 = [{nonzero.min():.3f}, {nonzero.max():.3f}] mm")
    else:
        print("      无正距离：有效脑区不足两个，或脑区掩码相同。")

    return dist_df, missing

def main():
    # --- 推断默认 mask 路径 ---
    mask_path = CONFIG['mask']
    if mask_path is None:
        from anatomy.anatomy_config import MASK_CCF25_FILE
        mask_path = MASK_CCF25_FILE
 
    # --- 读取 CSV，提取脑区 acronym 列表 ---
    conn_df = pd.read_csv(CONFIG['csv'], index_col=0)
    region_acronyms = list(conn_df.index)
    print(f"已加载连接组学矩阵：{conn_df.shape[0]} 个脑区")
 
    # --- 计算距离矩阵 ---
    dist_df, missing = compute_pairwise_distances(
        mask_path=mask_path,
        region_acronyms=region_acronyms,
        spacing=tuple(CONFIG['spacing']),
    )
 
    # --- 推断输出路径 ---
    output = CONFIG['output']
    if output is None:
        out_dir = os.path.dirname(CONFIG['csv'])
        N = dist_df.shape[0]
        output = os.path.join(out_dir, f'spatial_distance_full_regions_{N}x{N}.csv')
 
    # --- 保存结果 ---
    dist_df.to_csv(output)
    print(f"\n距离矩阵已保存至:\n  {output}")
 
    # 如果有未能解析的区域，额外写一个文本文件说明原因
    if missing:
        missing_path = output.replace('.csv', '_missing.txt')
        with open(missing_path, 'w') as f:
            for acro, reason in missing:
                f.write(f"{acro}\t{reason}\n")
        print(f"未能解析的脑区已保存至:\n  {missing_path}")


if __name__ == '__main__':
    main()