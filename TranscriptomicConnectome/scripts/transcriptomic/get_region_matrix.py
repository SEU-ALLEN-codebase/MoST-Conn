# Convert single-cell data to a matrix and heatmap.


import scanpy as sc
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.sparse import issparse


def apply_transformation(corr_matrix, method='fisher_z', power=2, threshold=0.3):
    """Transform correlations to emphasize high values and suppress low values. Parameters:
    corr_matrix, original DataFrame; method: fisher_z uses z = 0.5 * log((1+r)/(1-r)), power
    raises absolute values, threshold sets values below cutoff to zero, none applies no
    transformation; power, exponent; threshold, cutoff. Return transformed DataFrame.
    """
    if method == 'none':
        return corr_matrix
    
    result = corr_matrix.copy()
    
    if method == 'fisher_z':
        # Fisher z-transform maps [-1, 1] to (-infinity, infinity).
        result = 0.5 * np.log((1 + corr_matrix) / (1 - corr_matrix))
        # Clip out-of-range values, including r = 1.
        result = np.clip(result, -10, 10)
    
    elif method == 'power':
        # Raise absolute values to the power while preserving signs.
        sign = np.sign(corr_matrix)
        result = sign * (np.abs(corr_matrix) ** power)
    
    elif method == 'threshold':
        # Set values below threshold to zero.
        result[np.abs(corr_matrix) < threshold] = 0
    
    elif method == 'combine':
        # Combined method: threshold then power.
        sign = np.sign(corr_matrix)
        abs_vals = np.abs(corr_matrix)
        abs_vals[abs_vals < threshold] = 0
        result = sign * (abs_vals ** power)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return result
 




# Get row and column order.
conn_df = pd.read_csv('/home/csy/TranscriptomicConnectome/matrix/Zhuang-ABCA/connectivity_bilateral_sum_filtered_1_185x185.csv', index_col=0)
target_order = conn_df.index.tolist()


# 1. Load data.
adata = sc.read_h5ad('/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-parcellation_mapped_0.05%.h5ad')

# Confirm region-column name.
region_col = 'brain_region'


# 2. Generate region-by-gene mean expression.
regions = adata.obs[region_col]             # Get cell region labels as a one-dimensional array.
uniq_regions = regions.unique()             # Get unique region labels.

X = adata.X                                 # Expression matrix: rows are cells, columns are genes.
gene_names = adata.var_names                # Gene-name list.

# Compute means region by region to limit memory use.
means_list = []
for reg in uniq_regions:
    mask = (regions == reg).values
    if issparse(X):
        reg_mean = X[mask].mean(axis=0).A1  # Average sparse rows and convert to a one-dimensional array.
    else:
        reg_mean = X[mask].mean(axis=0)
    means_list.append(reg_mean)

region_expr = pd.DataFrame(means_list, index=uniq_regions, columns=gene_names)
print(f"脑区×基因矩阵形状: {region_expr.shape}")

# 3. Compute interregional Pearson correlations.
region_corr = region_expr.T.corr()   # Genes are variables; transpose before computing interregional correlations.
print(f"脑区关联矩阵形状: {region_corr.shape}")

# 4. Reorder to connectivity_bilateral_sum_filtered.csv rows and columns.
region_corr = region_corr.reindex(index=target_order, columns=target_order)
 

# 4.5. Optionally transform correlations to emphasize high values.
# Methods: 'fisher_z', 'power', 'threshold', 'combine', 'none'.
# region_corr_transformed = apply_transformation(
#     region_corr,
# method='combine': combined method.
# power=3: larger exponents emphasize high correlations.
# threshold=0.2: set lower values to zero.
# )
 
# Use transformed data.
# plot_data = region_corr_transformed


# 5. Heatmap visualization.
# plt.figure(figsize=(10, 8))
# sns.heatmap(plot_data, cmap='RdBu_r', center=0, 
#             annot=False, square=True, linewidths=0.5, vmin=-1, vmax=1)
# plt.title('Brain Region Correlation (Transformed)')
# plt.tight_layout()
# plt.savefig('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/brain_region_correlation_1_185x185.png', dpi=150)
# plt.show()

# 6. Save correlation matrix.
region_corr.to_csv('/home/csy/TranscriptomicConnectome/matrix/Zhuang-ABCA/brain_region_correlation_1_185x185.csv')
