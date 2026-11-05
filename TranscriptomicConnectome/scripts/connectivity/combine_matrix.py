import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# 读取同侧/对侧连接矩阵（第一行作为列名，第一列作为索引）
df_contra = pd.read_csv('project/data/matrix/oh_etal_2014_connectome_contra.csv', header=0, index_col=0)
df_ipsi = pd.read_csv('project/data/matrix/oh_etal_2014_connectome_ipsi.csv', header=0, index_col=0)
 
# 将数据转换为数值类型（处理可能的字符串格式）
df_contra = df_contra.apply(pd.to_numeric, errors='coerce')
df_ipsi = df_ipsi.apply(pd.to_numeric, errors='coerce')

# 检查两个矩阵的形状
print(f"对侧脑矩阵形状: {df_contra.shape}")
print(f"同侧脑矩阵形状: {df_ipsi.shape}")

# 确保两个矩阵形状相同才能相加
if df_contra.shape == df_ipsi.shape:
    # 将NaN替换为0，然后直接相加求平均值
    df_combined = (df_contra.fillna(0) + df_ipsi.fillna(0))/2
    
    # 保留原始脑区名称作为索引和列名
    df_combined.index = df_contra.index
    df_combined.columns = df_contra.columns
    
    print(f"合并后矩阵形状: {df_combined.shape}")
    df_combined.to_csv('project/data/matrix/connectivity_bilateral_sum.csv')
    print("文件已保存: project/data/matrix/connectivity_bilateral_sum.csv")




    # # 生成热图


    # # 行标准化（每行除以行和）
    # row_sums = df_combined.sum(axis=1)
    # df_normalized = df_combined.div(row_sums, axis=0).fillna(0)

    # print("\n正在生成热图...")
    # plt.figure(figsize=(12, 10))
    
    # # 使用对数颜色映射更好地展示数据（连接强度可能范围很大）
    # ax = sns.heatmap(df_normalized, 
    #                  cmap='viridis', 
    #                  norm=plt.matplotlib.colors.LogNorm(vmin=df_normalized.values[df_normalized.values > 0].min(), vmax=df_normalized.values.max()),
    #                  xticklabels=50,  # 每50个脑区显示一个标签
    #                  yticklabels=50,
    #                  cbar=True)
    
    # plt.title('Bilateral Connectivity Matrix Heatmap', fontsize=16)
    # plt.xlabel('Target Brain Region', fontsize=12)
    # plt.ylabel('Source Brain Region', fontsize=12)
    # plt.tight_layout()
    
    # # 保存热图
    # plt.savefig('connectivity_heatmap.png', dpi=300, bbox_inches='tight')
    # print("热图已保存: connectivity_heatmap.png")


else:
    print("错误：两个矩阵形状不匹配，无法直接相加！")