import pandas as pd
from pathlib import Path

# File paths.
connectivity_path = "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_185x185.csv"
reference_path = "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv"
output_path = "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_109x109.csv"

# Read CSVs with row labels in the first column.
conn = pd.read_csv(connectivity_path, index_col=0)
ref  = pd.read_csv(reference_path, index_col=0)

# Strip possible whitespace.
conn.index   = conn.index.astype(str).str.strip()
conn.columns = conn.columns.astype(str).str.strip()
ref.index    = ref.index.astype(str).str.strip()
ref.columns  = ref.columns.astype(str).str.strip()

# Intersect labels in reference-matrix order for subsequent alignment.
intersect_rows = [r for r in ref.index    if r in conn.index]
intersect_cols = [c for c in ref.columns if c in conn.columns]

print(f"连接矩阵维度: {conn.shape}")
print(f"参考矩阵维度: {ref.shape}")
print(f"行交集数量:   {len(intersect_rows)}")
print(f"列交集数量:   {len(intersect_cols)}")
print(f"仅在连接矩阵中的区域: {set(conn.index) - set(ref.index)}")
print(f"仅在参考矩阵中的区域: {set(ref.index) - set(conn.index)}")

# Warn if row and column intersections differ.
if set(intersect_rows) != set(intersect_cols):
    print("⚠  警告：行与列的交集集合不同，行列都将独立筛选。")

# Filter rows in reference-row order, then columns in reference-column order.
filtered = conn.loc[intersect_rows, intersect_cols]

# Save row labels as the first column.
Path(output_path).parent.mkdir(parents=True, exist_ok=True)
filtered.to_csv(output_path, index=True)
print(f"\n已保存到: {output_path}")
print(f"输出矩阵维度: {filtered.shape}")