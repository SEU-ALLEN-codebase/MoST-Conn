import pandas as pd
import scanpy as sc

def filter_connectivity_matrix(h5ad_path, conn_path, output_path):
    """Filter connectivity to regions present in single-cell data. Parameters: h5ad_path, mapped
    single-cell data path; conn_path, connectivity matrix path; output_path, destination path.
    """
    # 1. Read mapped single-cell data.
    print("正在读取映射后的单细胞数据...")
    adata = sc.read(h5ad_path)
    print(f"单细胞数据形状: {adata.shape}")
    
    # 2. Get regions represented in single-cell data.
    if 'brain_region' in adata.obs.columns:
        h5ad_regions = set(adata.obs['brain_region'].dropna().unique())
        print(f"单细胞数据中存在的脑区数: {len(h5ad_regions)}")
        print(f"脑区列表: {sorted(list(h5ad_regions))}")
    else:
        print("错误：单细胞数据中没有 'brain_region' 列！")
        return None
    
    # 3. Read connectivity.
    print("\n正在读取连接矩阵...")
    conn_df = pd.read_csv(conn_path, index_col=0)
    print(f"连接矩阵原始形状: {conn_df.shape}")
    print(f"连接矩阵脑区数: {len(conn_df.columns)}")
    
    # 4. Find shared regions.
    conn_regions = set(conn_df.columns)
    common_regions = sorted(list(conn_regions & h5ad_regions))
    print(f"\n共有脑区数: {len(common_regions)}")
    
    if len(common_regions) == 0:
        print("警告：没有找到共有脑区！")
        return None
    
    # 5. Filter connectivity.
    print("\n正在过滤连接矩阵...")
    filtered_df = conn_df.loc[common_regions, common_regions]
    print(f"过滤后矩阵形状: {filtered_df.shape}")
    
    # 6. Summarize removed regions.
    filtered_regions = sorted(list(conn_regions - h5ad_regions))
    print(f"\n过滤掉的脑区数: {len(filtered_regions)}")
    if len(filtered_regions) > 0:
        print(f"过滤掉的脑区列表: {filtered_regions}")
        
    
    # 7. Save results.
    filtered_df.to_csv(output_path)
    print(f"\n过滤后的连接矩阵已保存到: {output_path}")
    
    return filtered_df

if __name__ == "__main__":
    # Set file paths.
    h5ad_path = '/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-parcellation_mapped_0.05%.h5ad'
    conn_path = '/home/csy/TranscriptomicConnectome/matrix/connectivity_bilateral_sum.csv'
    output_path = '/home/csy/TranscriptomicConnectome/matrix/Zhuang-ABCA/connectivity_bilateral_sum_filtered_1_185x185.csv'

    # Run filtering.
    filter_connectivity_matrix(h5ad_path, conn_path, output_path)