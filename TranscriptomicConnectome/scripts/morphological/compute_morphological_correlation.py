#!/usr/bin/env python
"""
计算不同脑区（基于 mapped_region 划分）之间的皮尔逊相关系数。
特征集使用 BrainParcellation-main/microenviron/config.py 中定义的 FEAT24D。

输出：
    - region_feature_matrix.csv: 每个脑区的 24 维特征均值矩阵
    - region_pearson_corr.csv:   脑区之间的皮尔逊相关系数矩阵
    - region_pearson_pvalue.csv: 对应的 p 值矩阵
"""

import os
import sys
import numpy as np
import pandas as pd

# ── 从 config.py 导入 FEAT24D ──────────────────────────────────
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         '..', 'BrainParcellation-main', 'microenviron')
sys.path.insert(0, CONFIG_DIR)
from config import __FEAT24D__

FEATURES = __FEAT24D__

# ── 文件路径 ──────────────────────────────────────────────────
INPUT_CSV = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered_zscore.csv'
OUTPUT_DIR = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology'

# ── 1. 读取数据 ──────────────────────────────────────────────
print(f"Loading data from: {INPUT_CSV}")
df = pd.read_csv(INPUT_CSV, index_col=0)
print(f"  Total samples: {len(df)}")

# ── 2. 提取 24 个特征 + mapped_region ────────────────────────
# 检查 FEAT24D 中的每个特征是否都存在于 CSV 列中
available = [f for f in FEATURES if f in df.columns]
missing = [f for f in FEATURES if f not in df.columns]
if missing:
    print(f"  [WARNING] Missing columns in CSV: {missing}")

feat_df = df[available + ['mapped_region']].copy()
print(f"  Features used ({len(available)}): {available}")

# ── 3. 按脑区分组，计算每个脑区的 24 维特征均值 ────────────────
region_groups = feat_df.groupby('mapped_region')
region_means = region_groups[available].mean()
region_counts = region_groups.size()

print(f"  Number of brain regions: {len(region_means)}")
print(f"  Min samples per region: {region_counts.min()}")
print(f"  Max samples per region: {region_counts.max()}")

# 保存每个脑区的特征均值矩阵
feat_matrix_path = os.path.join(OUTPUT_DIR, 'region_feature_matrix_zscore.csv')
region_means.to_csv(feat_matrix_path)
print(f"Saved feature matrix to: {feat_matrix_path}")

# ── 4. 计算脑区之间的皮尔逊相关系数 ──────────────────────────
# region_means 的形状: (n_regions, 24)
# 每一行是一个脑区的 24 维特征向量
region_names = region_means.index.tolist()
feature_matrix = region_means.values  # (n_regions, 24)

n_regions = len(region_names)
corr_matrix = np.zeros((n_regions, n_regions))
pval_matrix = np.zeros((n_regions, n_regions))

from scipy.stats import pearsonr

print(f"\nComputing Pearson correlation between {n_regions} brain regions...")
for i in range(n_regions):
    for j in range(i, n_regions):
        r, p = pearsonr(feature_matrix[i], feature_matrix[j])
        corr_matrix[i, j] = r
        corr_matrix[j, i] = r
        pval_matrix[i, j] = p
        pval_matrix[j, i] = p

# 保存相关系数矩阵
corr_df = pd.DataFrame(corr_matrix, index=region_names, columns=region_names)
pval_df = pd.DataFrame(pval_matrix, index=region_names, columns=region_names)

corr_path = os.path.join(OUTPUT_DIR, 'region_pearson_corr_zscore.csv')
pval_path = os.path.join(OUTPUT_DIR, 'region_pearson_pvalue_zscore.csv')
corr_df.to_csv(corr_path)
pval_df.to_csv(pval_path)

print(f"Saved Pearson correlation matrix to: {corr_path}")
print(f"Saved p-value matrix to: {pval_path}")

# ── 5. 打印统计摘要 ──────────────────────────────────────────
# 提取上三角（去掉对角线）的相关系数
upper_tri_idx = np.triu_indices(n_regions, k=1)
upper_corr = corr_matrix[upper_tri_idx]

print(f"\nPearson correlation summary (off-diagonal, {len(upper_corr)} pairs):")
print(f"  Mean r:   {np.mean(upper_corr):.4f}")
print(f"  Std r:    {np.std(upper_corr):.4f}")
print(f"  Min r:    {np.min(upper_corr):.4f}")
print(f"  Max r:    {np.max(upper_corr):.4f}")
print(f"  Median r: {np.median(upper_corr):.4f}")

# 找出相关性最高和最低的脑区对
max_idx = np.argmax(upper_corr)
min_idx = np.argmin(upper_corr)
region_i_max = region_names[upper_tri_idx[0][max_idx]]
region_j_max = region_names[upper_tri_idx[1][max_idx]]
region_i_min = region_names[upper_tri_idx[0][min_idx]]
region_j_min = region_names[upper_tri_idx[1][min_idx]]

print(f"\n  Highest correlation: {region_i_max} <-> {region_j_max} (r={upper_corr[max_idx]:.4f})")
print(f"  Lowest correlation:  {region_i_min} <-> {region_j_min} (r={upper_corr[min_idx]:.4f})")

print("\nDone.")