#!/usr/bin/env python
# ================================================================
# Z-score standardization script.
# Z-standardize preprocessed_features_101k_mapped_filtered.csv.
# ================================================================
import numpy as np
import pandas as pd


def zscore_normalize_csv(input_file, output_file, exclude_cols=None):
    """Z-standardize numeric CSV feature columns. Parameters: input_file and output_file, CSV
    paths; exclude_cols, columns left unstandardized, such as identifiers, coordinates and
    labels.
    """
    if exclude_cols is None:
        exclude_cols = []

    # Read data.
    df = pd.read_csv(input_file, index_col=0)
    print(f'输入数据形状: {df.shape}')
    print(f'列名: {list(df.columns)}')

    # Separate feature columns from excluded columns.
    feat_cols = [c for c in df.columns if c not in exclude_cols]
    non_feat_cols = [c for c in df.columns if c in exclude_cols]

    print(f'\n参与标准化的特征列 ({len(feat_cols)} 个):')
    print(feat_cols)
    print(f'\n保留原样的列 ({len(non_feat_cols)} 个):')
    print(non_feat_cols)

    # Z-score standardization, consistent with micro_env_features.py.
    feats = df.loc[:, feat_cols]
    feats_norm = (feats - feats.mean()) / (feats.std() + 1e-10)

    # Check results.
    print('\n标准化后各特征的均值(应接近0)和标准差(应接近1):')
    stats = pd.DataFrame({
        'mean': feats_norm.mean(),
        'std': feats_norm.std()
    })
    print(stats.to_string())

    # Replace original feature columns with standardized values.
    df[feat_cols] = feats_norm

    # Save results.
    df.to_csv(output_file, float_format='%g')
    print(f'\n标准化完成，结果已保存至: {output_file}')


if __name__ == '__main__':
    input_file = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered.csv'
    output_file = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered_zscore.csv'

    # Exclude identifiers, labels, coordinates, groups and other non-feature columns.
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