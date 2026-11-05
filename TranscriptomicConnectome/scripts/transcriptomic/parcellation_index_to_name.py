import pandas as pd

# 读取两个CSV文件
coordinates_df = pd.read_csv('project/data/transcriptomic_data/ccf_coordinates_1.csv')
mapping_df = pd.read_csv('project/data/transcriptomic_data/parcellation_to_parcellation_term_membership.csv')

# 创建 parcellation_index 到 parcellation_term_name 的映射字典
# 由于同一个 parcellation_index 可能有多个条目（不同层级），我们选择最具体的（substructure层级）
# 如果没有 substructure，则选择第一个匹配项
mapping_df['priority'] = mapping_df['parcellation_term_set_label'].map({
    'AllenCCF-Ontology-2017-SUBS': 0,  # 最高优先级
    'AllenCCF-Ontology-2017-STRU': 1,
    'AllenCCF-Ontology-2017-DIVI': 2,
    'AllenCCF-Ontology-2017-CATE': 3,
    'AllenCCF-Ontology-2017-ORGA': 4   # 最低优先级
})

# 按优先级排序并去重，保留优先级最高的
mapping_df = mapping_df.sort_values('priority').drop_duplicates('parcellation_index', keep='first')

# 创建映射字典
index_to_name = mapping_df.set_index('parcellation_index')['parcellation_term_name'].to_dict()

# 添加 parcellation_term_name 列到 coordinates_df
coordinates_df['parcellation_term_name'] = coordinates_df['parcellation_index'].map(index_to_name)

# 保存新文件
output_path = 'project/data/transcriptomic_data/ccf_coordinates_1_with_name.csv'
coordinates_df.to_csv(output_path, index=False)

print(f"新文件已生成: {output_path}")
print(f"原始记录数: {len(coordinates_df)}")
print(f"成功匹配名称的记录数: {coordinates_df['parcellation_term_name'].notna().sum()}")