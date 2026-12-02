import pandas as pd

# Read both CSVs.
coordinates_df = pd.read_csv('project/data/transcriptomic_data/ccf_coordinates_1.csv')
mapping_df = pd.read_csv('project/data/transcriptomic_data/parcellation_to_parcellation_term_membership.csv')

# Build parcellation_index-to-parcellation_term_name mapping.
# Each index may have multiple hierarchy entries; prioritize the specific substructure level.
# Without substructure, choose the first match.
mapping_df['priority'] = mapping_df['parcellation_term_set_label'].map({
    'AllenCCF-Ontology-2017-SUBS': 0,  # Highest priority.
    'AllenCCF-Ontology-2017-STRU': 1,
    'AllenCCF-Ontology-2017-DIVI': 2,
    'AllenCCF-Ontology-2017-CATE': 3,
    'AllenCCF-Ontology-2017-ORGA': 4   # Lowest priority.
})

# Sort by priority and deduplicate, retaining the highest-priority entry.
mapping_df = mapping_df.sort_values('priority').drop_duplicates('parcellation_index', keep='first')

# Create mapping dictionary.
index_to_name = mapping_df.set_index('parcellation_index')['parcellation_term_name'].to_dict()

# Add parcellation_term_name to coordinates_df.
coordinates_df['parcellation_term_name'] = coordinates_df['parcellation_index'].map(index_to_name)

# Save new file.
output_path = 'project/data/transcriptomic_data/ccf_coordinates_1_with_name.csv'
coordinates_df.to_csv(output_path, index=False)

print(f"新文件已生成: {output_path}")
print(f"原始记录数: {len(coordinates_df)}")
print(f"成功匹配名称的记录数: {coordinates_df['parcellation_term_name'].notna().sum()}")