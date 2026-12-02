import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

# Load data.
adata = sc.read_h5ad('/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation-213regions.h5ad')

# Confirm region-column name.
region_col = 'brain_region'

# Count cells per region.
region_counts = adata.obs[region_col].value_counts()

# Print original statistics.
print("【筛选前】各脑区细胞数量统计：")
print("-" * 40)
print(region_counts)
print("-" * 40)
print(f"总计细胞数: {region_counts.sum()}")
print(f"脑区数量: {len(region_counts)}")

# Filter regions with proportions below 0.05%.
total_cells = region_counts.sum()
min_ratio = 0.0005  # 0.05%
 
# Compute regional proportions.
region_ratios = region_counts / total_cells
 
# Retain regions with proportions >= 0.05%.
valid_regions = region_ratios[region_ratios >= min_ratio].index.tolist()
filtered_region_counts = region_counts[valid_regions]



# Print filtered results.
print("\n【筛选后】各脑区细胞数量统计（占比 >= 0.05%）：")
print("-" * 40)
for region in valid_regions:
    count = region_counts[region]
    ratio = region_ratios[region] * 100
    print(f"{region}: {count} 个细胞 ({ratio:.2f}%)")
print("-" * 40)
print(f"筛选后细胞数: {filtered_region_counts.sum()}")
print(f"筛选后脑区数: {len(valid_regions)}")
 
# Show removed regions.
removed_regions = region_ratios[region_ratios < min_ratio]
if len(removed_regions) > 0:
    print(f"\n被筛掉的脑区（占比 < 0.05%）：")
    for region in removed_regions.index:
        count = region_counts[region]
        ratio = region_ratios[region] * 100
        print(f"{region}: {count} 个细胞 ({ratio:.2f}%)")
 
# Remove cells from regions with proportions below 0.05%.
adata_filtered = adata[adata.obs[region_col].isin(valid_regions)].copy()
 
# Compare data shapes.
print(f"\n【数据筛选结果】")
print(f"原始数据形状: {adata.shape}")
print(f"筛选后数据形状: {adata_filtered.shape}")
print(f"移除的细胞数: {adata.shape[0] - adata_filtered.shape[0]}")
 
# Save filtered H5AD.
output_path = '/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-parcellation_mapped_0.05%.h5ad'
adata_filtered.write_h5ad(output_path)
print(f"\n筛选后的 h5ad 数据已保存到: {output_path}")



# Generate post-filtering bar plot.
plt.figure(figsize=(12, 8))
ax = filtered_region_counts.plot(kind='bar', color='skyblue', edgecolor='black')
 
# Add numeric labels.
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
 
# Save bar plot.
plt.savefig('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_0.05%_filtered_count.png', dpi=150, bbox_inches='tight')
print("筛选后的柱状图已保存到: /home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_0.05%_filtered_count.png")


# Generate pre-filtering bar plot marking removed regions.
plt.figure(figsize=(14, 8))

# Color retained regions light blue and removed regions orange-red.
bar_colors = ['skyblue' if region in valid_regions else '#ff6b35'
              for region in region_counts.index]

# Draw bar plot.
ax = region_counts.plot(kind='bar', color=bar_colors)

# Add numeric labels.
# for p in ax.patches:
#     ax.annotate(str(p.get_height()),
#                 (p.get_x() + p.get_width() / 2., p.get_height()),
#                 ha='center', va='center',
#                 xytext=(0, 5),
#                 fontsize=3,
#                 textcoords='offset points')

# Mark removed regions with downward arrows.
for patch, region in zip(ax.patches, region_counts.index):
    if region not in valid_regions:
        height = patch.get_height()
        ax.annotate('\u2193',  # Downward arrow.
                    (patch.get_x() + patch.get_width() / 2., height),
                    ha='center', va='bottom',
                    xytext=(0, 8),
                    fontsize=10,
                    color='red',
                    fontweight='bold',
                    textcoords='offset points')

# Add legend.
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

# Save bar plot.
plt.savefig('/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_211_count.png', dpi=150, bbox_inches='tight')
print("筛选前的柱状图已保存到: /home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_211_count.png")