#!/usr/bin/env python
"""Map region_name_r316 in preprocessed_features_101k.csv to 185 acronyms in
connectivity_bilateral_sum_filtered_1_185x185.csv. Build Allen tree indices with
anatomy_core.parse_ana_tree(), then search structure_id_path from leaf to root for a target
region.
"""

import os
import sys
import pandas as pd

# Add pylib-main to the path to import anatomy.
PYLIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..','..', 'pylib-main')
sys.path.insert(0, PYLIB_DIR)

from anatomy.anatomy_core import parse_ana_tree


def get_target_regions(connectivity_csv_path):
    """Extract 185 target acronyms from connectivity CSV."""
    df = pd.read_csv(connectivity_csv_path)
    # The first column is the row index containing region names.
    conn_regions = df.iloc[:, 0].tolist()
    # Column names, starting from the second column.
    conn_columns = df.columns.tolist()[1:]
    return conn_regions, conn_columns


def get_target_from_id_path(id_path, ana_dict_by_id, target_acronyms):
    """Search structure_id_path from leaf to root for the first acronym in target_acronyms."""
    target_set = set(target_acronyms)
    for idx in reversed(id_path):
        if idx in ana_dict_by_id:
            reg = ana_dict_by_id[idx]
            if reg['acronym'] in target_set:
                return reg['acronym']
    return None


def map_r316_to_connectivity(df, ana_dict_by_name, ana_dict_by_id, target_acronyms,
                               region_col='region_name_r316'):
    """Map region_name_r316 to connectivity acronyms. Look up the Allen acronym in
    ana_dict_by_name, obtain structure_id_path, and search leaf to root for the first target
    match. Mark unmatched values 'Unassigned'.
    """
    unique_names = df[region_col].unique()

    # Build region_name_r316 -> connectivity acronym mapping.
    name_to_target = {}
    unassigned_counter = 0

    for name in unique_names:
        if pd.isna(name):
            name_to_target[name] = 'Unassigned'
            continue

        # Strategy 1: acronym lookup; region_name_r316 contains Allen acronyms.
        if name in ana_dict_by_name:
            reg_info = ana_dict_by_name[name]
            id_path = reg_info['structure_id_path']
            result = get_target_from_id_path(id_path, ana_dict_by_id, target_acronyms)
            if result is not None:
                name_to_target[name] = result
                continue

        # Mark unmatched entries Unassigned.
        name_to_target[name] = 'Unassigned'
        unassigned_counter += 1
        print(f'  警告: 无法映射 "{name}" -> Unassigned')

    # Write mapped values into the DataFrame.
    df['mapped_region'] = df[region_col].map(name_to_target)

    # Count successful and unsuccessful cell mappings.
    total_cells = len(df)
    failed_mask = df['mapped_region'] == 'Unassigned'
    failed_cells = failed_mask.sum()
    successful_cells = total_cells - failed_cells

    print(f'\n映射统计:')
    print(f'  总行数: {total_cells}')
    print(f'  成功映射: {successful_cells}')
    print(f'  失败映射 (Unassigned): {failed_cells}')

    # Remove Unassigned rows.
    if failed_cells > 0:
        print(f'\n  正在移除 {failed_cells} 个 Unassigned 行...')
        df = df[~failed_mask].copy()
        print(f'  过滤后剩余行数: {len(df)}')

    # Print mapping statistics.
    print(f'\n映射后脑区统计:')
    counts = df['mapped_region'].value_counts()
    for k, v in counts.items():
        print(f'  {k}: {v}')

    if unassigned_counter > 0:
        print(f'\n  警告: {unassigned_counter} 个 region_name_r316 无法映射')

    # Count target-region coverage.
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
    # Set input/output paths here.
    input_path  = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k.csv'
    output_path = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped.csv'
    connectivity_csv_path = '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity_bilateral_sum_filtered_1_185x185.csv'

    # Get 185 target regions.
    print('正在从连接矩阵读取 185 个目标脑区...')
    conn_regions, conn_columns = get_target_regions(connectivity_csv_path)
    target_acronyms = sorted(set(conn_regions) | set(conn_columns))
    print(f'  行索引数量: {len(conn_regions)}')
    print(f'  列名数量: {len(conn_columns)}')
    print(f'  去重后目标脑区数量: {len(target_acronyms)}')
    print(f'  示例: {target_acronyms[:10]}...')

    # Build Allen tree indices.
    print('正在通过 parse_ana_tree 构建树索引...')
    ana_dict_by_name = parse_ana_tree(keyname='name')
    print(f'  按缩写索引 {len(ana_dict_by_name)} 个区域')
    ana_dict_by_id = parse_ana_tree(keyname='id')
    print(f'  按 ID 索引 {len(ana_dict_by_id)} 个区域')

    # Load CSV.
    print(f'正在加载 CSV 文件: {input_path}')
    df = pd.read_csv(input_path)

    # Show basic region_name_r316 information.
    if 'region_name_r316' in df.columns:
        n_unique = df['region_name_r316'].nunique()
        print(f'  region_name_r316 唯一值数量: {n_unique}')
    else:
        print('  错误: 找不到 region_name_r316 列')
        return

    # Apply mapping.
    df, mapping_dict = map_r316_to_connectivity(
        df, ana_dict_by_name, ana_dict_by_id, target_acronyms,
        region_col='region_name_r316'
    )

    # Save results.
    print(f'\n正在保存至: {output_path}')
    df.to_csv(output_path, index=False)
    print('完成!')

    # Also save a mapping lookup table.
    mapping_df = pd.DataFrame(list(mapping_dict.items()),
                              columns=['region_name_r316', 'mapped_region'])
    mapping_output_path = output_path.replace('.csv', '_mapping.csv')
    mapping_df.to_csv(mapping_output_path, index=False)
    print(f'映射对照表已保存至: {mapping_output_path}')


if __name__ == '__main__':
    main()