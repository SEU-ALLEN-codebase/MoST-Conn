#!/usr/bin/env python
"""
将 preprocessed_features_101k.csv 中的 region_name_r316 列映射为
connectivity_bilateral_sum_filtered_1_185x185.csv 中的 185 个脑区缩写。

使用 anatomy_core.py 中的 parse_ana_tree() 构建 Allen Brain Atlas 树索引，
通过 structure_id_path 从叶节点向根节点查找匹配的目标脑区。
"""

import os
import sys
import pandas as pd

# 将 pylib-main 加入路径，以便导入 anatomy 模块
PYLIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..','..', 'pylib-main')
sys.path.insert(0, PYLIB_DIR)

from anatomy.anatomy_core import parse_ana_tree


def get_target_regions(connectivity_csv_path):
    """从连接矩阵 CSV 文件中提取 185 个目标脑区缩写。"""
    df = pd.read_csv(connectivity_csv_path)
    # 第一列是行索引（区域名）
    conn_regions = df.iloc[:, 0].tolist()
    # 列名（从第二列开始）
    conn_columns = df.columns.tolist()[1:]
    return conn_regions, conn_columns


def get_target_from_id_path(id_path, ana_dict_by_id, target_acronyms):
    """
    沿 structure_id_path 从叶向根查找第一个在 target_acronyms 中的区域缩写。
    """
    target_set = set(target_acronyms)
    for idx in reversed(id_path):
        if idx in ana_dict_by_id:
            reg = ana_dict_by_id[idx]
            if reg['acronym'] in target_set:
                return reg['acronym']
    return None


def map_r316_to_connectivity(df, ana_dict_by_name, ana_dict_by_id, target_acronyms,
                               region_col='region_name_r316'):
    """
    将 region_name_r316 列的每个值映射为连接矩阵中的脑区缩写。

    策略：通过 region_name_r316（Allen Brain Atlas 缩写）在 ana_dict_by_name 中查找区域，
    获取 structure_id_path，然后沿路径从叶向根查找第一个在目标列表中的区域缩写。
    如果找不到匹配则标记为 'Unassigned'。
    """
    unique_names = df[region_col].unique()

    # 构建映射: region_name_r316 -> 连接矩阵脑区缩写
    name_to_target = {}
    unassigned_counter = 0

    for name in unique_names:
        if pd.isna(name):
            name_to_target[name] = 'Unassigned'
            continue

        # 策略1: 通过缩写查找（region_name_r316 是 Allen Brain Atlas 缩写）
        if name in ana_dict_by_name:
            reg_info = ana_dict_by_name[name]
            id_path = reg_info['structure_id_path']
            result = get_target_from_id_path(id_path, ana_dict_by_id, target_acronyms)
            if result is not None:
                name_to_target[name] = result
                continue

        # 未找到匹配，标记为 Unassigned
        name_to_target[name] = 'Unassigned'
        unassigned_counter += 1
        print(f'  警告: 无法映射 "{name}" -> Unassigned')

    # 将映射结果写入 DataFrame
    df['mapped_region'] = df[region_col].map(name_to_target)

    # 统计成功和失败的细胞数
    total_cells = len(df)
    failed_mask = df['mapped_region'] == 'Unassigned'
    failed_cells = failed_mask.sum()
    successful_cells = total_cells - failed_cells

    print(f'\n映射统计:')
    print(f'  总行数: {total_cells}')
    print(f'  成功映射: {successful_cells}')
    print(f'  失败映射 (Unassigned): {failed_cells}')

    # 过滤掉 Unassigned 的行
    if failed_cells > 0:
        print(f'\n  正在移除 {failed_cells} 个 Unassigned 行...')
        df = df[~failed_mask].copy()
        print(f'  过滤后剩余行数: {len(df)}')

    # 打印映射统计信息
    print(f'\n映射后脑区统计:')
    counts = df['mapped_region'].value_counts()
    for k, v in counts.items():
        print(f'  {k}: {v}')

    if unassigned_counter > 0:
        print(f'\n  警告: {unassigned_counter} 个 region_name_r316 无法映射')

    # 统计目标脑区覆盖
    mapped_regions = set(counts.index) - {'Unassigned'}
    unmapped_targets = [r for r in target_acronyms if r not in mapped_regions]
    mapped_targets = [r for r in target_acronyms if r in mapped_regions]

    print(f'\n目标脑区覆盖统计:')
    print(f'  {len(target_acronyms)} 个目标脑区中，有映射的: {len(mapped_targets)} 个')
    print(f'  {len(target_acronyms)} 个目标脑区中，无映射的: {len(unmapped_targets)} 个')
    if unmapped_targets:
        print(f'\n  无映射的脑区列表:')
        for r in unmapped_targets:
            print(f'    {r}')

    return df, name_to_target


def main():
    # 直接在此处设置输入、输出路径
    input_path  = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k.csv'
    output_path = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped.csv'
    connectivity_csv_path = '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity_bilateral_sum_filtered_1_185x185.csv'

    # 获取 185 个目标脑区
    print('正在从连接矩阵读取 185 个目标脑区...')
    conn_regions, conn_columns = get_target_regions(connectivity_csv_path)
    target_acronyms = sorted(set(conn_regions) | set(conn_columns))
    print(f'  行索引数量: {len(conn_regions)}')
    print(f'  列名数量: {len(conn_columns)}')
    print(f'  去重后目标脑区数量: {len(target_acronyms)}')
    print(f'  示例: {target_acronyms[:10]}...')

    # 构建 Allen Brain Atlas 树索引
    print('正在通过 parse_ana_tree 构建树索引...')
    ana_dict_by_name = parse_ana_tree(keyname='name')
    print(f'  按缩写索引 {len(ana_dict_by_name)} 个区域')
    ana_dict_by_id = parse_ana_tree(keyname='id')
    print(f'  按 ID 索引 {len(ana_dict_by_id)} 个区域')

    # 加载 CSV 文件
    print(f'正在加载 CSV 文件: {input_path}')
    df = pd.read_csv(input_path)

    # 显示 region_name_r316 基本信息
    if 'region_name_r316' in df.columns:
        n_unique = df['region_name_r316'].nunique()
        print(f'  region_name_r316 唯一值数量: {n_unique}')
    else:
        print('  错误: 找不到 region_name_r316 列')
        return

    # 执行映射
    df, mapping_dict = map_r316_to_connectivity(
        df, ana_dict_by_name, ana_dict_by_id, target_acronyms,
        region_col='region_name_r316'
    )

    # 保存结果
    print(f'\n正在保存至: {output_path}')
    df.to_csv(output_path, index=False)
    print('完成!')

    # 额外保存映射对照表
    mapping_df = pd.DataFrame(list(mapping_dict.items()),
                              columns=['region_name_r316', 'mapped_region'])
    mapping_output_path = output_path.replace('.csv', '_mapping.csv')
    mapping_df.to_csv(mapping_output_path, index=False)
    print(f'映射对照表已保存至: {mapping_output_path}')


if __name__ == '__main__':
    main()