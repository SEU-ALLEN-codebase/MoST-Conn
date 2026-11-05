###用于将单细胞数据转化为矩阵并生成热图###


import scanpy as sc
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.sparse import issparse


def apply_transformation(corr_matrix, method='fisher_z', power=2, threshold=0.3):
    """
    对相关系数矩阵应用非线性变换，使显著的点更突出，不显著的点更稀疏
    
    Parameters:
    -----------
    corr_matrix : pd.DataFrame
        原始相关系数矩阵
    method : str
        变换方法：
        - 'fisher_z': Fisher z-transform (z = 0.5 * log((1+r)/(1-r)))
        - 'power': 取绝对值后进行幂次变换 |r|^power
        - 'threshold': 低于阈值的设为0
        - 'none': 不进行变换
    power : float
        幂次变换的指数（仅当method='power'时有效）
    threshold : float
        阈值（仅当method='threshold'时有效）
    
    Returns:
    --------
    pd.DataFrame
        变换后的相关系数矩阵
    """
    if method == 'none':
        return corr_matrix
    
    result = corr_matrix.copy()
    
    if method == 'fisher_z':
        # Fisher z-transform，将 [-1,1] 映射到 (-∞, ∞)
        result = 0.5 * np.log((1 + corr_matrix) / (1 - corr_matrix))
        # 将超出范围的值截断（处理r=1的情况）
        result = np.clip(result, -10, 10)
    
    elif method == 'power':
        # 取绝对值后进行幂次变换，保留符号
        sign = np.sign(corr_matrix)
        result = sign * (np.abs(corr_matrix) ** power)
    
    elif method == 'threshold':
        # 低于阈值的设为0
        result[np.abs(corr_matrix) < threshold] = 0
    
    elif method == 'combine':
        # 组合方法：先阈值过滤，再进行幂次变换
        sign = np.sign(corr_matrix)
        abs_vals = np.abs(corr_matrix)
        abs_vals[abs_vals < threshold] = 0
        result = sign * (abs_vals ** power)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return result
 




# 获取行列顺序
conn_df = pd.read_csv('/home/csy/TranscriptomicConnectome/matrix/Zhuang-ABCA/connectivity_bilateral_sum_filtered_1_185x185.csv', index_col=0)
target_order = conn_df.index.tolist()


# ---------- 1. 加载数据 ----------
adata = sc.read_h5ad('/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-parcellation_mapped_0.05%.h5ad')

# 确认脑区列名
region_col = 'brain_region'


# ---------- 2. 生成「脑区 × 基因」平均表达矩阵 ----------
regions = adata.obs[region_col]             # 获取所有细胞的脑区标签（一维数组）
uniq_regions = regions.unique()             # 获取所有脑区标签（不重复）

X = adata.X                                 # 基因表达矩阵：行=细胞，列=基因
gene_names = adata.var_names                # 基因名称列表            

# 内存友好地逐个脑区计算均值
means_list = []
for reg in uniq_regions:
    mask = (regions == reg).values
    if issparse(X):
        reg_mean = X[mask].mean(axis=0).A1  # 稀疏矩阵按行取均值，转一维数组
    else:
        reg_mean = X[mask].mean(axis=0)
    means_list.append(reg_mean)

region_expr = pd.DataFrame(means_list, index=uniq_regions, columns=gene_names)
print(f"脑区×基因矩阵形状: {region_expr.shape}")

# ---------- 3. 计算脑区间的皮尔逊相关系数 ----------
region_corr = region_expr.T.corr()   # 基因是变量，所以先转置，让基因变列，再求脑区间相关
print(f"脑区关联矩阵形状: {region_corr.shape}")

# ---------- 4. 按照 connectivity_bilateral_sum_filtered.csv 的行列顺序重新排列 ----------
region_corr = region_corr.reindex(index=target_order, columns=target_order)
 

# # ---------- 4.5 对相关系数矩阵应用非线性变换，使显著点更突出 ----------
# # 可选方法: 'fisher_z', 'power', 'threshold', 'combine', 'none'
# region_corr_transformed = apply_transformation(
#     region_corr,
#     method='combine',      # 使用组合方法
#     power=3,              # 幂次指数，越大高相关越突出
#     threshold=0.2         # 低于此阈值的设为0
# )
 
# # 使用变换后的数据
# plot_data = region_corr_transformed


# # ---------- 5. 热图可视化 ----------
# plt.figure(figsize=(10, 8))
# sns.heatmap(plot_data, cmap='RdBu_r', center=0, 
#             annot=False, square=True, linewidths=0.5, vmin=-1, vmax=1)
# plt.title('Brain Region Correlation (Transformed)')
# plt.tight_layout()
# plt.savefig('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/brain_region_correlation_1_185x185.png', dpi=150)
# plt.show()

# ---------- 6. 保存关联矩阵 ----------
region_corr.to_csv('/home/csy/TranscriptomicConnectome/matrix/Zhuang-ABCA/brain_region_correlation_1_185x185.csv')
