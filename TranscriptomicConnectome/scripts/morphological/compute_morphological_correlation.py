#!/usr/bin/env python
"""Calculate Pearson correlations between mapped_region groups using FEAT24D from
BrainParcellation-main/microenviron/config.py. Outputs: region_feature_matrix.csv, regional
means of 24 features; region_pearson_corr.csv, regional Pearson correlations;
region_pearson_pvalue.csv, corresponding p-values.
"""

import os
import sys
import numpy as np
import pandas as pd

# Import FEAT24D from config.py.
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         '..', 'BrainParcellation-main', 'microenviron')
sys.path.insert(0, CONFIG_DIR)
from config import __FEAT24D__

FEATURES = __FEAT24D__

# File paths.
INPUT_CSV = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered_zscore.csv'
OUTPUT_DIR = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology'

# 1. Read data.
print(f"Loading data from: {INPUT_CSV}")
df = pd.read_csv(INPUT_CSV, index_col=0)
print(f"  Total samples: {len(df)}")

# 2. Extract 24 features and mapped_region.
# Check every FEAT24D feature is a CSV column.
available = [f for f in FEATURES if f in df.columns]
missing = [f for f in FEATURES if f not in df.columns]
if missing:
    print(f"  [WARNING] Missing columns in CSV: {missing}")

feat_df = df[available + ['mapped_region']].copy()
print(f"  Features used ({len(available)}): {available}")

# 3. Group by region and compute the 24 regional feature means.
region_groups = feat_df.groupby('mapped_region')
region_means = region_groups[available].mean()
region_counts = region_groups.size()

print(f"  Number of brain regions: {len(region_means)}")
print(f"  Min samples per region: {region_counts.min()}")
print(f"  Max samples per region: {region_counts.max()}")

# Save regional mean features.
feat_matrix_path = os.path.join(OUTPUT_DIR, 'region_feature_matrix_zscore.csv')
region_means.to_csv(feat_matrix_path)
print(f"Saved feature matrix to: {feat_matrix_path}")

# 4. Calculate interregional Pearson correlations.
# region_means has shape (n_regions, 24).
# Each row is a region's 24-dimensional feature vector.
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

# Save the correlation matrix.
corr_df = pd.DataFrame(corr_matrix, index=region_names, columns=region_names)
pval_df = pd.DataFrame(pval_matrix, index=region_names, columns=region_names)

corr_path = os.path.join(OUTPUT_DIR, 'region_pearson_corr_zscore.csv')
pval_path = os.path.join(OUTPUT_DIR, 'region_pearson_pvalue_zscore.csv')
corr_df.to_csv(corr_path)
pval_df.to_csv(pval_path)

print(f"Saved Pearson correlation matrix to: {corr_path}")
print(f"Saved p-value matrix to: {pval_path}")

# 5. Print summary statistics.
# Extract upper-triangle correlations without the diagonal.
upper_tri_idx = np.triu_indices(n_regions, k=1)
upper_corr = corr_matrix[upper_tri_idx]

print(f"\nPearson correlation summary (off-diagonal, {len(upper_corr)} pairs):")
print(f"  Mean r:   {np.mean(upper_corr):.4f}")
print(f"  Std r:    {np.std(upper_corr):.4f}")
print(f"  Min r:    {np.min(upper_corr):.4f}")
print(f"  Max r:    {np.max(upper_corr):.4f}")
print(f"  Median r: {np.median(upper_corr):.4f}")

# Find pairs with highest and lowest correlations.
max_idx = np.argmax(upper_corr)
min_idx = np.argmin(upper_corr)
region_i_max = region_names[upper_tri_idx[0][max_idx]]
region_j_max = region_names[upper_tri_idx[1][max_idx]]
region_i_min = region_names[upper_tri_idx[0][min_idx]]
region_j_min = region_names[upper_tri_idx[1][min_idx]]

print(f"\n  Highest correlation: {region_i_max} <-> {region_j_max} (r={upper_corr[max_idx]:.4f})")
print(f"  Lowest correlation:  {region_i_min} <-> {region_j_min} (r={upper_corr[min_idx]:.4f})")

print("\nDone.")