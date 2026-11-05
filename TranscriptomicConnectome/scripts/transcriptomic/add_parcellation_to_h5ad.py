import scanpy as sc
import pandas as pd

# 加载H5AD文件
adata = sc.read_h5ad('/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2.h5ad')

# 加载ccf_coordinates_1_with_name.csv
ccf_df = pd.read_csv('/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/ccf_coordinates_1_with_name.csv')

# 创建cell_label到parcellation_term_name的映射字典
label_to_parcellation = dict(zip(ccf_df['cell_label'], ccf_df['parcellation_term_name']))

# 查看h5ad文件obs中的细胞标识
print("H5AD文件中的细胞标识（前5个）:")
print(list(adata.obs_names[:5]))
print("\nH5AD文件obs的列:")
print(list(adata.obs.columns))

# 检查obs中是否有cell_label列，如果没有则使用obs_names作为cell_label
if 'cell_label' in adata.obs.columns:
    adata.obs['parcellation_term_name'] = adata.obs['cell_label'].map(label_to_parcellation)
else:
    # 使用obs_names作为cell_label
    adata.obs['parcellation_term_name'] = adata.obs_names.map(label_to_parcellation)

# 删除那些在csv中没有的细胞（parcellation_term_name为NaN的细胞）
original_cell_count = adata.n_obs
adata = adata[~adata.obs['parcellation_term_name'].isna()]
remaining_cell_count = adata.n_obs

print(f"\n原始细胞数量: {original_cell_count}")
print(f"删除后细胞数量: {remaining_cell_count}")
print(f"删除的细胞数量: {original_cell_count - remaining_cell_count}")

# 保存新的h5ad文件
output_path = '/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation.h5ad'
adata.write_h5ad(output_path)

print(f"\n新文件已保存到: {output_path}")

# 验证结果
print("\n验证新文件:")
new_adata = sc.read_h5ad(output_path)
print(f"新文件细胞数量: {new_adata.n_obs}")
print(f"新文件obs列: {list(new_adata.obs.columns)}")
print("\nparcellation_term_name列的前5个值:")
print(new_adata.obs['parcellation_term_name'].head())