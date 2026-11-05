import pandas as pd
from pathlib import Path

# 文件路径
connectivity_path = "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_185x185.csv"
reference_path = "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv"
output_path = "/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_109x109.csv"

# 读取 CSV（第一列为行名）
conn = pd.read_csv(connectivity_path, index_col=0)
ref  = pd.read_csv(reference_path, index_col=0)

# 去除可能的空格
conn.index   = conn.index.astype(str).str.strip()
conn.columns = conn.columns.astype(str).str.strip()
ref.index    = ref.index.astype(str).str.strip()
ref.columns  = ref.columns.astype(str).str.strip()

# 交集（以参考矩阵的顺序输出，便于后续对齐）
intersect_rows = [r for r in ref.index    if r in conn.index]
intersect_cols = [c for c in ref.columns if c in conn.columns]

print(f"连接矩阵维度: {conn.shape}")
print(f"参考矩阵维度: {ref.shape}")
print(f"行交集数量:   {len(intersect_rows)}")
print(f"列交集数量:   {len(intersect_cols)}")
print(f"仅在连接矩阵中的区域: {set(conn.index) - set(ref.index)}")
print(f"仅在参考矩阵中的区域: {set(ref.index) - set(conn.index)}")

# 若行列交集不同，给出警告
if set(intersect_rows) != set(intersect_cols):
    print("⚠  警告：行与列的交集集合不同，行列都将独立筛选。")

# 先按参考行顺序筛行，再按参考列顺序筛列
filtered = conn.loc[intersect_rows, intersect_cols]

# 保存（保留行名作为第一列）
Path(output_path).parent.mkdir(parents=True, exist_ok=True)
filtered.to_csv(output_path, index=True)
print(f"\n已保存到: {output_path}")
print(f"输出矩阵维度: {filtered.shape}")