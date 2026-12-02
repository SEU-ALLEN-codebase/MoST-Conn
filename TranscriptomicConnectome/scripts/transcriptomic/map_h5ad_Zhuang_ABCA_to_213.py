#!/usr/bin/env python
"""Map H5AD parcellation_term_name to 213 acronyms in connectivity_bilateral_sum.csv. Build Allen
indices with anatomy_core.parse_ana_tree() and search structure_id_path leaf to root for a
target region.
"""

import os
import sys
import pandas as pd
import scanpy as sc

# Add pylib-main to the path to import anatomy.
PYLIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pylib-main')
sys.path.insert(0, PYLIB_DIR)

from anatomy.anatomy_core import parse_ana_tree


def get_target_regions(csv_path):
    """Extract 213 target acronyms from CSV."""
    df = pd.read_csv(csv_path, index_col=0)
    return list(df.columns)


def get_target_from_id_path(id_path, ana_dict_by_id, target_acronyms):
    """Search structure_id_path leaf to root for the first target_acronyms match, analogous to
    anatomy_core.get_struct_from_id_path() but targeting 213 regions.
    """
    target_set = set(target_acronyms)
    for idx in reversed(id_path):
        if idx in ana_dict_by_id:
            reg = ana_dict_by_id[idx]
            if reg['acronym'] in target_set:
                return reg['acronym']
    return None


def map_parcellation_to_213(adata, ana_dict_full, ana_dict_by_id, target_acronyms,
                            term_name_col='parcellation_term_name'):
    """Map each cell's parcellation_term_name to a target acronym. Look up full names in
    ana_dict_full, obtain structure_id_path, and search leaf to root for the first match. Mark
    unmatched names 'Unassigned'.
    """
    obs = adata.obs
    unique_names = obs[term_name_col].unique()

    # Build parcellation_term_name-to-213-region-acronym mapping.
    name_to_target = {}
    unassigned_counter = 0

    for name in unique_names:
        if pd.isna(name):
            name_to_target[name] = 'Unassigned'
            continue

        # Strategy 1: full-name lookup; parcellation_term_name contains Allen full names.
        if name in ana_dict_full:
            reg_info = ana_dict_full[name]
            id_path = reg_info['structure_id_path']
            result = get_target_from_id_path(id_path, ana_dict_by_id, target_acronyms)
            if result is not None:
                name_to_target[name] = result
                continue

        # Mark unmatched entries Unassigned.
        name_to_target[name] = 'Unassigned'
        unassigned_counter += 1
        print(f'  警告: 无法映射 "{name}" -> Unassigned')

    # Write mappings into adata.obs.
    adata.obs['brain_region'] = obs[term_name_col].map(name_to_target)


    # Count successful and unsuccessful cell mappings.
    total_cells = len(adata)
    failed_mask = adata.obs['brain_region'] == 'Unassigned'
    failed_cells = failed_mask.sum()
    successful_cells = total_cells - failed_cells

    print(f'\n细胞映射统计:')
    print(f'  总细胞数: {total_cells}')
    print(f'  成功映射: {successful_cells}')
    print(f'  失败映射 (Unassigned): {failed_cells}')

    # Remove Unassigned cells.
    if failed_cells > 0:
        print(f'\n  正在移除 {failed_cells} 个 Unassigned 细胞...')
        adata = adata[~failed_mask].copy()
        print(f'  过滤后剩余细胞数: {len(adata)}')

    # Print mapping statistics.
    print(f'\n213 脑区映射统计:')
    counts = adata.obs['brain_region'].value_counts()
    for k, v in counts.items():
        print(f'  {k}: {v}')

    if unassigned_counter > 0:
        print(f'\n  警告: {unassigned_counter} 个 parcellation_term_name 无法映射')

    
    # Count target regions without mapped cells among the 213 regions.
    mapped_regions = set(counts.index) - {'Unassigned'}
    unmapped_targets = [r for r in target_acronyms if r not in mapped_regions]
    mapped_targets = [r for r in target_acronyms if r in mapped_regions]

    print(f'\n目标脑区覆盖统计:')
    print(f'  213 个目标脑区中，有细胞映射的: {len(mapped_targets)} 个')
    print(f'  213 个目标脑区中，无细胞映射的: {len(unmapped_targets)} 个')
    if unmapped_targets:
        print(f'\n  无细胞映射的脑区列表:')
        for r in unmapped_targets:
            print(f'    {r}')

    return adata


def main():
    # Set input/output paths here.
    input_path  = '/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation.h5ad'
    output_path = '/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation-213regions.h5ad'
    csv_path    = '/home/csy/TranscriptomicConnectome/matrix/connectivity_bilateral_sum.csv'

    # Get 213 target regions.
    print('正在从 CSV 读取 213 个目标脑区...')
    target_acronyms = get_target_regions(csv_path)
    print(f'  共 {len(target_acronyms)} 个目标脑区')
    print(f'  示例: {target_acronyms[:10]}...')

    # Build Allen tree indices.
    print('正在通过 parse_ana_tree 构建树索引...')
    ana_dict_full = parse_ana_tree(keyname='full name')
    print(f'  按全称索引 {len(ana_dict_full)} 个区域')
    ana_dict_by_id = parse_ana_tree(keyname='id')
    print(f'  按 ID 索引 {len(ana_dict_by_id)} 个区域')

    # Load H5AD.
    print(f'正在加载 h5ad 文件: {input_path}')
    adata = sc.read_h5ad(input_path)

    # Show basic parcellation_term_name information.
    if 'parcellation_term_name' in adata.obs.columns:
        n_unique = adata.obs['parcellation_term_name'].nunique()
        print(f'  parcellation_term_name 唯一值数量: {n_unique}')

    # Apply mapping.
    adata = map_parcellation_to_213(
        adata, ana_dict_full, ana_dict_by_id, target_acronyms,
        term_name_col='parcellation_term_name'
    )



    # Save results.
    print(f'\n正在保存至: {output_path}')
    adata.write_h5ad(output_path)
    print('完成!')


if __name__ == '__main__':
    main()