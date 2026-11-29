## 连接矩阵
数据来源：Oh, S., Harris, J., Ng, L. et al. A mesoscale connectome of the mouse brain. Nature 508, 207–214 (2014).(https://doi.org/10.1038/nature13186)

1. 合并同侧（data/matrix/oh_etal_2014_connectome_ipsi.csv）、对侧（data/matrix/oh_etal_2014_connectome_contra.csv）矩阵并取平均值，得到全脑连接矩阵。
生成：connectivity_bilateral_sum.csv
使用脚本：scripts/connectivity/combine_matrix.py

5. 得到与基因相似性矩阵脑区数量一致的 185x185 连接矩阵。
生成：results/connectivity/matrix/connectivity_bilateral_sum_filtered_1_185x185.csv
使用脚本：scripts/connectivity/filter_connectivity.py

9. 得到与形态学相似性矩阵脑区数量一致的 109x109 连接矩阵。
生成：results/connectivity/matrix/connectivity_bilateral_sum_filtered_1_109x109.csv
使用脚本：scripts/connectivity/filter_matrix_by_morphological_region.py


## 基因相似性矩阵
数据来源：Zhang, M., Pan, X., Jung, W. et al. Molecularly defined and spatially resolved cell atlas of the whole mouse brain. Nature 624, 343–354 (2023). (https://doi.org/10.1038/s41586-023-06808-9)

2. 处理空间转录组数据，将其映射到连接矩阵的脑区划分中：
(1) 将 ccf_coordinates_1.csv 中的parcellation_index根据 parcellation_to_parcellation_term_membership.csv 映射为parcellation_term_name，使用substructure层级。
生成：data/transcriptomic_data/Zhuang-ABCA/ccf_coordinates_1_with_name.csv
使用脚本：scripts/map/parcellation_index_to_name.py

(2) 将 parcellation_term_name 列加入 Zhuang-ABCA-log2-with-parcellation.h5ad 的obs，并删去无法配准到CCF的细胞（即csv文件中没有的细胞）。
生成：data/transcriptomic_data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation.h5ad
使用脚本：scripts/map/add_parcellation_to_h5ad.py

(3) 将 parcellation_term_name 映射为全脑连接矩阵的脑区。
生成：data/transcriptomic_data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation-213regions.h5ad
使用脚本：scripts/map/map_h5ad_Zhuang_ABCA_to_213.py

3. 删去空转数据中细胞数量过少的脑区，此处筛选掉细胞数占比小于0.05%的脑区。
生成：data/transcriptomic_data/Zhuang-ABCA/Zhuang-ABCA-1-log2-parcellation_mapped_0.05%.h5ad，
使用脚本：scripts/filter/brain_region_cell_counts_filter.py

4. 得到 185x185 脑区基因相似性矩阵。此处先将每个脑区中所有细胞的基因取均值，作为该脑区的基因表达水平，再计算脑区之间的Pearson相关系数。
生成：data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv
使用脚本：scripts/get_region_matrix.py

10. 得到与形态学相似性矩阵脑区数量一致的 109x109 基因相似性矩阵。
生成：data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_109x109.csv
使用脚本：scripts/filter/filter_matrix_by_morphological_region.py



## 空间接近度矩阵
6. 得到 185x185 脑区空间接近度矩阵：
(1) 计算脑区空间距离矩阵，此处使用EDT计算两脑区之间的对称平均最近距离。
对称平均最近距离：区域 A 中每个体素到区域 B 最近体素距离的平均值，与区域 B 中每个体素到区域 A 最近体素距离的平均值，两者取算术平均。
生成：data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv
使用脚本：scripts/compute_region_distance_matrix_full_regions.py

(2) 反向、归一化得到脑区空间接近度矩阵。
生成：data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv
使用脚本：scripts/process_matrix.py

11. 得到与形态学相似性矩阵脑区数量一致的 109x109 空间接近度矩阵和距离矩阵。
生成：data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_109x109_inverse_normalized_diagonalmax.csv，data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_109x109.csv
使用脚本：scripts/filter/filter_matrix_by_morphological_region.py

## ontology 相似性矩阵
7. 得到 185x185 脑区 ontology 相似性矩阵：
(1) 计算脑区 ontology 相似性矩阵，此处 ontology similarity = dist_to_root_A + dist_to_root_B - tree_distance(A, B)。
生成：data/matrix/Zhuang-ABCA/topological/topological_similarity_185x185.csv
使用脚本：scripts/topological_similarity.py

(2) 归一化得到脑区 ontology 相似性矩阵。
生成：data/matrix/Zhuang-ABCA/topological/topological_similarity_185x185_normalized_diagonalmax.csv
使用脚本：scripts/process_matrix.py

12. 得到与形态学相似性矩阵脑区数量一致的 109x109 ontology 相似性矩阵。
生成：data/matrix/Zhuang-ABCA/topological/topological_similarity_109x109.csv，data/matrix/Zhuang-ABCA/topological/topological_similarity_109x109_normalized_diagonalmax.csv
使用脚本：scripts/filter/filter_matrix_by_morphological_region.py

## 细胞形态学相似性矩阵
8. 得到 109x109 脑区细胞形态学相似性矩阵：
(1) 按照 filtered_101k.csv 将 179k（179568）个SWC文件中的101k（101136）个复制到新文件夹中。
生成：data/dendritic_morphology/SEU-ALLEN_auto_dendrities_v2_filtered_101k
使用脚本：scripts/filter/filter_179k_to_101k.py

(2) 使用 resample_swc.py 中的 resample_sort_swc 函数对 101k 个SWC文件进行重采样和排序：
此处由于系统缺乏 libqt6printsupport6 库（没有sudo权限，无法下载）导致Vaa3D运行时报错（Vaa3D 退出码 = 1 → check_output 抛异常），因此将 check_output 替换为 run ，使程序运行。
生成：data/dendritic_morphology/SEU-ALLEN_auto_dendrities_v2_filtered_101k_resampled
使用脚本：BrainParcellation-main/microenviron/resample_swc.py

(3) 使用 calc_global_features_from_folder 函数计算 features。存在少量（57个）SWC文件处理失败，疑似为缺少节点。
生成：data/dendritic_morphology/global_features_101k.csv
使用脚本：BrainParcellation-main/microenviron/get_global_features.py 

(4) 新增脚本对57个失败SWC进行修复,修改后重跑 get_global_features.py，得到CSV文件形状：(101136, 23)
生成：data/dendritic_morphology/global_features_101k.csv
使用脚本：BrainParcellation-main/microenviron/reprocess_failed_swc.py

(5) 得到补充了脑区信息的特征数据。
生成：data/dendritic_morphology/preprocessed_features_101k.csv
使用脚本：BrainParcellation-main/microenviron/preprocess.py

(6) 将数据映射到连接矩阵所划分的脑区:
生成：data/dendritic_morphology/preprocessed_features_101k_mapped.csv
使用脚本：scripts/map/map_r316_to_connectivity.py

(7) 删去细胞数量过少的脑区：
生成：data/dendritic_morphology/preprocessed_features_101k_mapped_filtered.csv
使用脚本：scripts/filter/morphology_regions_filter_by_counts.py

(8) 进行 z-score 标准化：
生成：data/dendritic_morphology/preprocessed_features_101k_mapped_filtered_zscore.csv
使用脚本：scripts/zscore_normalize.py

(9) 计算脑区之间的 109x109 形态学相似性矩阵。
生成：data/matrix/Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv
使用脚本：scripts/compute_morphological_correlation.py


## 多维度分析
(1) 计算连接强度与基因相似性矩阵之间的相关系数（Spearman 和 dCor）。
使用脚本：scripts/compare_matrix_correlations.py

(2) 计算连接强度和基因相似性矩阵之间的一致性。
生成：data/matrix/Zhuang-ABCA/consistency_185x185.csv
使用脚本：scripts/connectivity_gene_consistency.py

(3) 计算不同维度矩阵之间的 Spearman 相关系数。
生成：data/matrix/Zhuang-ABCA/multidimensional/spearman_5x5.csv
使用脚本：scripts/multidimensional_matrix_spearman_5.py

(4) 可视化各维度矩阵热图。
使用脚本：scripts/draw_pics/generate_heatmap_2_positioned.py



(6) 计算13个大区内部的连接强度的与基因相似性，绘制小提琴图。分为全部脑区对、连接非零脑区对、强连接脑区对。
使用脚本：scripts/compute_bstructs13_connectivity_similarity.py，scripts/compute_bstructs13_region_level_correlation_similarity.py

(7) 绘制13个大区内部的连接强度的与基因相似性散点图。分为全部脑区对、连接非零脑区对、强连接脑区对。
使用脚本：scripts/draw_pics/plot_bstructs13_connectivity_vs_correlation.py

(8) 绘制 spacial closeness、ontological similarity、morphological similarity 与连接和基因的 Spearman 相关系数的线性拟合图。分为全部脑区对、连接非零脑区对、强连接脑区对。
使用脚本：scripts/draw_pics/plot_spearman_multidimensional_linear.py

