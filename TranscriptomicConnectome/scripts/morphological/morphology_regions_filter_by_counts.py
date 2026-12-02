"""Remove regions containing less than 0.05% of cells and plot all regional cell counts. Input: /ho
me/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped.csv.
Regions are defined by mapped_region.
"""

import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np

# Configure paths.
input_path = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped.csv'
output_path = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered.csv'
plot_output_path = '/home/csy/TranscriptomicConnectome/data/dendritic_morphology/region_cell_counts_bar.png'

# Remove regions with cell proportions below 0.05%.
threshold = 0.0005  # 0.05% = 0.0005

print("正在读取数据...")
# Count in chunks because the file is large.
chunk_size = 100000

# First pass: count cells per region.
region_counts = {}
total_rows = 0

for chunk in pd.read_csv(input_path, chunksize=chunk_size, usecols=['mapped_region']):
    counts = chunk['mapped_region'].value_counts()
    for region, count in counts.items():
        region_counts[region] = region_counts.get(region, 0) + count
    total_rows += len(chunk)
    print(f"已处理 {total_rows:,} 行...")

print(f"\n总细胞数: {total_rows:,}")
print(f"原始脑区数量: {len(region_counts)}")

# Compute regional proportions.
region_df = pd.DataFrame([
    {'mapped_region': region, 'count': count, 'ratio': count / total_rows}
    for region, count in region_counts.items()
])

# Identify retained regions.
kept_regions = region_df[region_df['ratio'] >= threshold]['mapped_region'].tolist()
removed_regions = region_df[region_df['ratio'] < threshold]

print(f"\n需要保留的脑区数量: {len(kept_regions)}")
print(f"需要移除的脑区数量: {len(removed_regions)}")

if len(removed_regions) > 0:
    print(f"\n被移除的脑区（占比 < 0.05%）:")
    for _, row in removed_regions.iterrows():
        print(f"  {row['mapped_region']}: {row['count']} 个细胞 ({row['ratio']*100:.4f}%)")

# Plot regional cell counts.
print(f"\n正在生成脑区细胞数柱状图...")
region_df_sorted = region_df.sort_values('count', ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(max(14, len(region_df_sorted) * 0.3), 8))

x = np.arange(len(region_df_sorted))
colors = ['#2196F3' if r in kept_regions else '#F44336' for r in region_df_sorted['mapped_region']]
bars = ax.bar(x, region_df_sorted['count'], color=colors, edgecolor='white', linewidth=0.5)

# Mark the cell-count threshold corresponding to 0.05%.
threshold_count = total_rows * threshold
ax.axhline(y=threshold_count, color='#FF9800', linestyle='--', linewidth=1.5,
           label=f'阈值线 (0.05% = {threshold_count:.0f} cells)')

ax.set_xlabel('Brain Regions (sorted by cell count)', fontsize=12)
ax.set_ylabel('Cell Count', fontsize=12)
ax.set_title(f'Cell Count per Brain Region (Total: {total_rows:,}, Regions: {len(region_df_sorted)})', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(region_df_sorted['mapped_region'], rotation=45, ha='right', fontsize=8)
ax.set_yscale('log')
ax.legend(loc='upper right', fontsize=10)
ax.grid(axis='y', alpha=0.3)

# Label smaller regions only to avoid crowding.
for bar, count in zip(bars, region_df_sorted['count']):
    if count < threshold_count * 3:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{count}', ha='center', va='bottom', fontsize=7, rotation=90)

plt.tight_layout()
plt.savefig(plot_output_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"柱状图已保存至: {plot_output_path}")

# Second pass: filter and save.
print(f"\n正在筛选并保存数据至: {output_path}")
filtered_rows = 0
total_filtered = 0

# Create a retained-region set for fast lookup.
kept_set = set(kept_regions)

# Read and write in chunks.
first_chunk = True
for chunk in pd.read_csv(input_path, chunksize=chunk_size):
    # Filter to retained regions.
    filtered_chunk = chunk[chunk['mapped_region'].isin(kept_set)]
    
    # Write CSV.
    filtered_chunk.to_csv(output_path, mode='w', header=first_chunk, index=False)
    first_chunk = False
    
    filtered_rows += len(filtered_chunk)
    total_filtered += len(chunk)
    print(f"已筛选 {filtered_rows:,} / {total_filtered:,} 行...")

print(f"\n筛选完成！")
print(f"原始细胞数: {total_rows:,}")
print(f"筛选后细胞数: {filtered_rows:,}")
print(f"移除细胞数: {total_rows - filtered_rows:,} ({(1 - filtered_rows/total_rows)*100:.2f}%)")
print(f"输出文件: {output_path}")