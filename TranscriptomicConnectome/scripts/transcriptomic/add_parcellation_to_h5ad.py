import scanpy as sc
import pandas as pd

# Load H5AD.
adata = sc.read_h5ad('/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2.h5ad')

# Load ccf_coordinates_1_with_name.csv.
ccf_df = pd.read_csv('/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/ccf_coordinates_1_with_name.csv')

# Build cell_label-to-parcellation_term_name mapping.
label_to_parcellation = dict(zip(ccf_df['cell_label'], ccf_df['parcellation_term_name']))

# Inspect H5AD obs cell identifiers.
print("H5AD文件中的细胞标识（前5个）:")
print(list(adata.obs_names[:5]))
print("\nH5AD文件obs的列:")
print(list(adata.obs.columns))

# Use obs cell_label if present, otherwise obs_names.
if 'cell_label' in adata.obs.columns:
    adata.obs['parcellation_term_name'] = adata.obs['cell_label'].map(label_to_parcellation)
else:
    # Use obs_names as cell_label.
    adata.obs['parcellation_term_name'] = adata.obs_names.map(label_to_parcellation)

# Remove cells absent from CSV, with NaN parcellation_term_name.
original_cell_count = adata.n_obs
adata = adata[~adata.obs['parcellation_term_name'].isna()]
remaining_cell_count = adata.n_obs

print(f"\n原始细胞数量: {original_cell_count}")
print(f"删除后细胞数量: {remaining_cell_count}")
print(f"删除的细胞数量: {original_cell_count - remaining_cell_count}")

# Save new H5AD.
output_path = '/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation.h5ad'
adata.write_h5ad(output_path)

print(f"\n新文件已保存到: {output_path}")

# Verify results.
print("\n验证新文件:")
new_adata = sc.read_h5ad(output_path)
print(f"新文件细胞数量: {new_adata.n_obs}")
print(f"新文件obs列: {list(new_adata.obs.columns)}")
print("\nparcellation_term_name列的前5个值:")
print(new_adata.obs['parcellation_term_name'].head())