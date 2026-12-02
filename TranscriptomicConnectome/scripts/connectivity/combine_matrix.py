import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Read ipsilateral/contralateral matrices with row labels in the first column and column labels in the first row.
df_contra = pd.read_csv('project/data/matrix/oh_etal_2014_connectome_contra.csv', header=0, index_col=0)
df_ipsi = pd.read_csv('project/data/matrix/oh_etal_2014_connectome_ipsi.csv', header=0, index_col=0)
 
# Convert all entries to numeric values, handling string representations.
df_contra = df_contra.apply(pd.to_numeric, errors='coerce')
df_ipsi = df_ipsi.apply(pd.to_numeric, errors='coerce')

# Print matrix shapes.
print(f"对侧脑矩阵形状: {df_contra.shape}")
print(f"同侧脑矩阵形状: {df_ipsi.shape}")

# Ensure identical matrix shapes before calculation.
if df_contra.shape == df_ipsi.shape:
    # Replace NaN with zero, then take the elementwise average.
    df_combined = (df_contra.fillna(0) + df_ipsi.fillna(0))/2
    
    # Preserve original row and column labels.
    df_combined.index = df_contra.index
    df_combined.columns = df_contra.columns
    
    print(f"合并后矩阵形状: {df_combined.shape}")
    df_combined.to_csv('project/data/matrix/connectivity_bilateral_sum.csv')
    print("文件已保存: project/data/matrix/connectivity_bilateral_sum.csv")




    # Generate the heatmap.


    # Row normalization: divide each row by its sum.
    # row_sums = df_combined.sum(axis=1)
    # df_normalized = df_combined.div(row_sums, axis=0).fillna(0)

    # print("Generating the heatmap...")
    # plt.figure(figsize=(12, 10))
    
    # Use logarithmic colors for the potentially broad connectivity range.
    # ax = sns.heatmap(df_normalized, 
    #                  cmap='viridis', 
    #                  norm=plt.matplotlib.colors.LogNorm(vmin=df_normalized.values[df_normalized.values > 0].min(), vmax=df_normalized.values.max()),
    # xticklabels=50: label every 50 regions.
    #                  yticklabels=50,
    #                  cbar=True)
    
    # plt.title('Bilateral Connectivity Matrix Heatmap', fontsize=16)
    # plt.xlabel('Target Brain Region', fontsize=12)
    # plt.ylabel('Source Brain Region', fontsize=12)
    # plt.tight_layout()
    
    # Save the heatmap.
    # plt.savefig('connectivity_heatmap.png', dpi=300, bbox_inches='tight')
    # print("Heatmap saved: connectivity_heatmap.png")


else:
    print("错误：两个矩阵形状不匹配，无法直接相加！")