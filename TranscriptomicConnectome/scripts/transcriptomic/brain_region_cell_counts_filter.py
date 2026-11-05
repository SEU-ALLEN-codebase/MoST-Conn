import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

# 加载数据
adata = sc.read_h5ad('/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation-213regions.h5ad')

# 确认脑区列名
region_col = 'brain_region'

# 统计每个脑区的细胞数量
region_counts = adata.obs[region_col].value_counts()

# 打印原始统计结果
print("【筛选前】各脑区细胞数量统计：")
print("-" * 40)
print(region_counts)
print("-" * 40)
print(f"总计细胞数: {region_counts.sum()}")
print(f"脑区数量: {len(region_counts)}")

# ---------- 筛选占比小于0.05%的脑区 ----------
total_cells = region_counts.sum()
min_ratio = 0.0005  # 0.05%
 
# 计算每个脑区的占比
region_ratios = region_counts / total_cells
 
# 筛选出占比 >= 0.05% 的脑区
valid_regions = region_ratios[region_ratios >= min_ratio].index.tolist()
filtered_region_counts = region_counts[valid_regions]



# 打印筛选后结果
print("\n【筛选后】各脑区细胞数量统计（占比 >= 0.05%）：")
print("-" * 40)
for region in valid_regions:
    count = region_counts[region]
    ratio = region_ratios[region] * 100
    print(f"{region}: {count} 个细胞 ({ratio:.2f}%)")
print("-" * 40)
print(f"筛选后细胞数: {filtered_region_counts.sum()}")
print(f"筛选后脑区数: {len(valid_regions)}")
 
# 显示被筛掉的脑区
removed_regions = region_ratios[region_ratios < min_ratio]
if len(removed_regions) > 0:
    print(f"\n被筛掉的脑区（占比 < 0.05%）：")
    for region in removed_regions.index:
        count = region_counts[region]
        ratio = region_ratios[region] * 100
        print(f"{region}: {count} 个细胞 ({ratio:.2f}%)")
 
# ---------- 从原始数据中移除占比小于0.05%脑区的细胞 ----------
adata_filtered = adata[adata.obs[region_col].isin(valid_regions)].copy()
 
# 打印数据形状对比
print(f"\n【数据筛选结果】")
print(f"原始数据形状: {adata.shape}")
print(f"筛选后数据形状: {adata_filtered.shape}")
print(f"移除的细胞数: {adata.shape[0] - adata_filtered.shape[0]}")
 
# 保存筛选后的 h5ad 文件
output_path = '/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-parcellation_mapped_0.05%.h5ad'
adata_filtered.write_h5ad(output_path)
print(f"\n筛选后的 h5ad 数据已保存到: {output_path}")



# ---------- 生成筛选后的柱状图 ----------
plt.figure(figsize=(12, 8))
ax = filtered_region_counts.plot(kind='bar', color='skyblue', edgecolor='black')
 
# 添加数值标签
for p in ax.patches:
    ax.annotate(str(p.get_height()), 
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='center',
                xytext=(0, 5),
                fontsize=3,
                textcoords='offset points')
 
plt.title('Number of Cells per Brain Region', fontsize=14, pad=20)
plt.xlabel('Brain Region', fontsize=12)
plt.ylabel('Number of Cells', fontsize=12)
plt.xticks(rotation=45, ha='right', fontsize=3)
plt.tight_layout()
 
# 保存柱状图
plt.savefig('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_0.05%_filtered_count.png', dpi=150, bbox_inches='tight')
print("筛选后的柱状图已保存到: /home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_0.05%_filtered_count.png")


# ---------- 生成筛选前的柱状图（标注被筛掉的脑区） ----------
plt.figure(figsize=(14, 8))

# 为每个脑区分配颜色：保留的用浅蓝色，被筛掉的用橙红色
bar_colors = ['skyblue' if region in valid_regions else '#ff6b35'
              for region in region_counts.index]

# 绘制柱状图
ax = region_counts.plot(kind='bar', color=bar_colors)

# # 添加数值标签
# for p in ax.patches:
#     ax.annotate(str(p.get_height()),
#                 (p.get_x() + p.get_width() / 2., p.get_height()),
#                 ha='center', va='center',
#                 xytext=(0, 5),
#                 fontsize=3,
#                 textcoords='offset points')

# 为被筛掉的脑区添加向下箭头标注
for patch, region in zip(ax.patches, region_counts.index):
    if region not in valid_regions:
        height = patch.get_height()
        ax.annotate('\u2193',  # 向下箭头
                    (patch.get_x() + patch.get_width() / 2., height),
                    ha='center', va='bottom',
                    xytext=(0, 8),
                    fontsize=10,
                    color='red',
                    fontweight='bold',
                    textcoords='offset points')

# 添加图例
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='skyblue', edgecolor='black', label=f'Regions retained (n={len(valid_regions)})'),
    Patch(facecolor='#ff6b35', edgecolor='black', label=f'Regions filtered out (n={len(removed_regions)})')
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=16)

plt.title('Number of Cells per Brain Region (Before Filtering)', fontsize=18, pad=20)
plt.xlabel('Brain Region', fontsize=16)
plt.ylabel('Number of Cells', fontsize=16)
plt.xticks(rotation=45, ha='right', fontsize=3)
plt.tight_layout()

# 保存柱状图
plt.savefig('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_211_count.png', dpi=150, bbox_inches='tight')
print("筛选前的柱状图已保存到: /home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_211_count.png")