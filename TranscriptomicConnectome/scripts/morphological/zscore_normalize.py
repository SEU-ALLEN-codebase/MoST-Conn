#!/usr/bin/env python
# ================================================================
# Z-score 标准化脚本
# 对 preprocessed_features_101k_mapped_filtered.csv 进行 Z-score 标准化
# ================================================================
import numpy as np
import pandas as pd


def zscore_normalize_csv(input_file, output_file, exclude_cols=None):
    """
    对CSV文件中的数值特征列进行 Z-score 标准化。
    
    Parameters
    ----------
    input_file : str
        输入CSV文件路径
    output_file : str
        输出CSV文件路径
    exclude_cols : list
        需要排除不标准化的列名列表（如ID、坐标、标签列等）
    """
    if exclude_cols is None:
        exclude_cols = []

    # 读取数据
    df = pd.read_csv(input_file, index_col=0)
    print(f'输入数据形状: {df.shape}')
    print(f'列名: {list(df.columns)}')

    # 分离需要标准化的特征列与排除列
    feat_cols = [c for c in df.columns if c not in exclude_cols]
    non_feat_cols = [c for c in df.columns if c in exclude_cols]

    print(f'\n参与标准化的特征列 ({len(feat_cols)} 个):')
    print(feat_cols)
    print(f'\n保留原样的列 ({len(non_feat_cols)} 个):')
    print(non_feat_cols)

    # Z-score 标准化 (与 micro_env_features.py 中逻辑一致)
    feats = df.loc[:, feat_cols]
    feats_norm = (feats - feats.mean()) / (feats.std() + 1e-10)

    # 检查结果
    print('\n标准化后各特征的均值(应接近0)和标准差(应接近1):')
    stats = pd.DataFrame({
        'mean': feats_norm.mean(),
        'std': feats_norm.std()
    })
    print(stats.to_string())

    # 将标准化后的特征替换回原 DataFrame
    df[feat_cols] = feats_norm

    # 保存结果
    df.to_csv(output_file, float_format='%g')
    print(f'\n标准化完成，结果已保存至: {output_file}')


if __name__ == '__main__':
    input_file = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered.csv'
    output_file = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered_zscore.csv'

    # 排除列：ID/标签/坐标/分组等非特征列
    exclude_cols = [
        'Nodes',
        'SomaSurface',
        'AverageDiameter',
        'Surface',
        'brain_id',
        'region_name_r316',
        'soma_x',
        'soma_y',
        'soma_z',
        'region_id_r316',
        'mapped_region',
    ]

    zscore_normalize_csv(input_file, output_file, exclude_cols)