# Script inventory and configuration locations

Paths and line numbers refer to this submission copy. Path literals are preserved from the source; they are configuration locations, not claims that files exist. See WORKFLOW.md for execution order.

## scripts/13structural/2D_package/audit_panel_alignment.py

Audit multi-panel figure alignment from rendered layout geometry.

Entry points / definitions: PanelAlignmentError (line 38); _atomic_write_text (line 42); _bbox (line 57); _group_rows (line 72); _inferred_groups (line 96); _inferred_boundary_groups (line 113); _validated_layout (line 154); _is_exempt (line 280); _metric_spread (line 287); _finding (line 291); audit_layout_manifest (line 317); exit_code (line 614); render_text (line 626); write_json_report (line 647); write_overlay_svg (line 651); _alphabetic_id (line 686); _font_is_bold (line 695); _matplotlib_panel_label_anchor (line 701); matplotlib_layout_manifest (line 715); require_matplotlib_panel_alignment (line 817); run_self_tests (line 846); build_parser (line 882); main (line 898)

## scripts/13structural/2D_package/representative_strong_projections_IA_fixed.py

Real-data Fig. 3f-g. Python 3; run this file from any working directory.

Entry points / definitions: read_matrix (line 30); tree_records (line 39); analyze (line 58); save (line 145); scatter (line 159); masks_and_meshes (line 179); anatomy3d (line 207); quant (line 226); in_mask_slice_anchor (line 233); draw_atlas_section (line 257); draw_g (line 299); plot_compact_ef (line 328); reports (line 415); main (line 453)

| Line | Existing path / resource literal |
| --- | --- |
| 455 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 456 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 457 | `/home/csy/TranscriptomicConnectome/pylib-main/anatomy/anatomy_config.py` |
| 458 | `/home/csy/TranscriptomicConnectome/pylib-main/anatomy/resources/tree.json` |
| 459 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv` |
| 460 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv` |
| 461 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/ontological/topological_similarity_185x185_normalized_diagonalmax.csv` |
| 463 | `/home/csy/TranscriptomicConnectome/project/scripts/draw_pics/2D_package/atlas/annotation_50.nrrd` |
| 464 | `/home/csy/TranscriptomicConnectome/project/scripts/draw_pics/2D_package/atlas/average_template_50.nrrd` |
| 465 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/representative_strong_projections_IA_fixed` |

## scripts/13structural/compute_bstructs13_connectivity_similarity.py

Plot nonzero log-connectivity violins with strong-connection points and density bars. Keep the

Entry points / definitions: read_matrix (line 32); load_groups (line 42); collect (line 58); structure_labels (line 95); style_axes (line 104); save_outputs (line 115); main (line 258)

| Line | Existing path / resource literal |
| --- | --- |
| 260 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 261 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py` |
| 262 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json` |
| 263 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/connectivity/13` |

## scripts/13structural/compute_bstructs13_region_level_correlation_similarity.py

Plot three adjacent box plots excluding the diagonal: all pairs, C > 0, and C > global mean +

Entry points / definitions: main (line 12)

| Line | Existing path / resource literal |
| --- | --- |
| 14 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 15 | `/home/csy/TranscriptomicConnectome/pylib-main/anatomy/anatomy_config.py` |
| 16 | `/home/csy/TranscriptomicConnectome/pylib-main/anatomy/resources/tree.json` |
| 17 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/genetic_correlation/13` |
| 20 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |

## scripts/13structural/logistic_within_between_bstructs13.py

Within/between logistic fit. Run with Python, numpy, pandas, matplotlib.

Entry points / definitions: font_size (line 19); sigmoid (line 22); fit (line 23); main (line 41); cluster_tests (line 114); make_figures (line 137)

| Line | Existing path / resource literal |
| --- | --- |
| 43 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 44 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 45 | `/home/csy/TranscriptomicConnectome/pylib-main/anatomy/anatomy_config.py` |
| 46 | `/home/csy/TranscriptomicConnectome/pylib-main/anatomy/resources/tree.json` |
| 47 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/logistic_results/13` |

## scripts/13structural/ols_within_between_bstructs13.py

Reproducible positive-connectivity within-between decomposition.

Entry points / definitions: font_size (line 19); read_matrix (line 23); main (line 31); cluster_tests (line 138); make_figures (line 161)

| Line | Existing path / resource literal |
| --- | --- |
| 33 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 34 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 35 | `/home/csy/TranscriptomicConnectome/pylib-main/anatomy/anatomy_config.py` |
| 36 | `/home/csy/TranscriptomicConnectome/pylib-main/anatomy/resources/tree.json` |
| 37 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/ols_results/13` |

## scripts/13structural/plot_bstructs13_connectivity_vs_correlation.py

Plot connected-pair centroids by structure with arrows to strongly connected-pair centroids.

Entry points / definitions: marker_area (line 38); read_matrix (line 43); load_groups (line 52); collect (line 67); correlation_statistics (line 94); data_axis (line 103); draw (line 113); place_labels (line 187); main (line 249)

| Line | Existing path / resource literal |
| --- | --- |
| 251 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 252 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 253 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py` |
| 254 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json` |
| 255 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/13` |

## scripts/13structural/plot_bstructs13_nonzero_percentage_vs_gene_similarity.py

Plot intra-structure nonzero connectivity percentage against mean gene similarity. y = 100 *

Entry points / definitions: marker_area (line 36); read_matrix (line 41); load_groups (line 50); correlation_statistics (line 65); data_axis (line 74); draw (line 84); place_labels (line 135); summarize (line 195); main (line 212)

| Line | Existing path / resource literal |
| --- | --- |
| 213 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 214 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 215 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py` |
| 216 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json` |
| 217 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA` |

## scripts/13structural/plot_logistic_ols_figures.py

Plot original within/between outputs without rerunning bootstrap.

Entry points / definitions: panel_fonts (line 24); sigmoid (line 30); enlarge_fonts (line 33); style_axes (line 39); save (line 46); load (line 52); slopes (line 69); coefficient_inset (line 115); counts (line 154); influence (line 176); main (line 205)

| Line | Existing path / resource literal |
| --- | --- |
| 17 | `/home/csy/TranscriptomicConnectome` |

## scripts/13structural/structure_logistic_ln_185_heatmap.py

Independent script: numpy, pandas, scipy, matplotlib, statsmodels.

Entry points / definitions: read_matrix (line 29); load_mapping (line 40); correlation (line 71); prepare_pairs (line 84); fit_logistic (line 112); summarize_subset (line 146); draw_bars (line 162); draw_dual_horizontal_dotplot (line 218); draw_dual_heatmap (line 300); shared_limits (line 360); run (line 368); main (line 405)

| Line | Existing path / resource literal |
| --- | --- |
| 407 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 408 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 409 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py` |
| 410 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json` |
| 411 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/logistic_ln_compact/structures_185` |

## scripts/compare_matrix_correlations.py

Compare two region-labeled CSV matrices, producing six main groups and four threshold groups.

Entry points / definitions: read_matrix (line 38); compute_metrics (line 62); compare (line 82); plot_results (line 117); _plot_panel (line 128); main (line 195)

| Line | Existing path / resource literal |
| --- | --- |
| 20 | `/home/csy/TranscriptomicConnectome/fonts` |
| 199 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 200 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 201 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA` |

## scripts/connectivity/combine_matrix.py

Entry points / definitions: Top-level script; executes on import.

| Line | Existing path / resource literal |
| --- | --- |
| 8 | `project/data/matrix/oh_etal_2014_connectome_contra.csv` |
| 9 | `project/data/matrix/oh_etal_2014_connectome_ipsi.csv` |
| 29 | `project/data/matrix/connectivity_bilateral_sum.csv` |
| 30 | `文件已保存: project/data/matrix/connectivity_bilateral_sum.csv` |

## scripts/connectivity/filter_connectivity.py

Entry points / definitions: filter_connectivity_matrix (line 4)

| Line | Existing path / resource literal |
| --- | --- |
| 57 | `/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-parcellation_mapped_0.05%.h5ad` |
| 58 | `/home/csy/TranscriptomicConnectome/matrix/connectivity_bilateral_sum.csv` |
| 59 | `/home/csy/TranscriptomicConnectome/matrix/Zhuang-ABCA/connectivity_bilateral_sum_filtered_1_185x185.csv` |

## scripts/connectivity/generate_connectivity_distribution_heatmap.py

Standalone connectivity-category plot; configure paths and plotting in main(). Requires numpy,

Entry points / definitions: read_matrix (line 36); load_anatomy (line 50); compute_ordered_regions (line 64); classify_values (line 86); plot_distribution (line 95); main (line 208)

| Line | Existing path / resource literal |
| --- | --- |
| 210 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 211 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 212 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json` |
| 213 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py` |
| 214 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/connectivity/connectivity_distribution_185x185.png` |

## scripts/filter_matrix_by_morphological_region.py

Entry points / definitions: Top-level script; executes on import.

| Line | Existing path / resource literal |
| --- | --- |
| 5 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_185x185.csv` |
| 6 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv` |
| 7 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_109x109.csv` |

## scripts/generate_heatmap_2_positioned.py

Entry points / definitions: normalize_to_01 (line 44); apply_transformation (line 60); get_anatomy_category (line 100); compute_ordered_regions (line 111); _spread_label_centers (line 162); _finish_anatomy_layout (line 180); _maximize_fixed_layout_fonts (line 247); plot_correlation_heatmap (line 325); generate_version (line 674); generate_109 (line 711); generate_185 (line 715); main (line 719)

| Line | Existing path / resource literal |
| --- | --- |
| 637 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_109x109.csv` |
| 638 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv` |
| 639 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_109x109.csv` |
| 640 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_109x109.csv` |
| 641 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv` |
| 644 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/brain_region_correlation_1_109x109_positioned.png` |
| 645 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_109x109_positioned.png` |
| 646 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/topological/topological_similarity_109x109_positioned.png` |
| 647 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/spatial/spatial_distance_full_regions_109x109_positioned.png` |
| 648 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/morphological/morphological_similarity_109x109_positioned.png` |
| 661 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 662 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 663 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_185x185.csv` |
| 664 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv` |
| 667 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/brain_region_correlation_1_185x185_positioned.png` |
| 668 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185_positioned.png` |
| 669 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/topological/topological_similarity_185x185_positioned.png` |
| 670 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185_positioned.png` |

## scripts/morphological/compute_morphological_correlation.py

Calculate Pearson correlations between mapped_region groups using FEAT24D from

Entry points / definitions: Top-level script; executes on import.

| Line | Existing path / resource literal |
| --- | --- |
| 2 | `Calculate Pearson correlations between mapped_region groups using FEAT24D from BrainParcellation-main/microenviron/config.py. Outputs: region_feature_matrix.csv, regional means of 24 features; region_pearson_corr.csv, regional Pearson correlations; region_pearson_pvalue.csv, corresponding p-values. ` |
| 22 | `/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered_zscore.csv` |
| 23 | `/home/csy/TranscriptomicConnectome/data/dendritic_morphology` |

## scripts/morphological/filter_179k_to_101k.py

Entry points / definitions: copy_file (line 45)

| Line | Existing path / resource literal |
| --- | --- |
| 7 | `/home/csy/TranscriptomicConnectome/data/dendritic morphology/filtered_101k.csv` |
| 8 | `/home/csy/TranscriptomicConnectome/data/dendritic morphology/SEU-ALLEN_auto_dendrites_v2_179k` |
| 9 | `/home/csy/TranscriptomicConnectome/data/dendritic morphology/SEU-ALLEN_auto_dendrities_v2_filtered_101k` |

## scripts/morphological/map_r316_to_connectivity.py

Map region_name_r316 in preprocessed_features_101k.csv to 185 acronyms in

Entry points / definitions: get_target_regions (line 19); get_target_from_id_path (line 29); map_r316_to_connectivity (line 40); main (line 116)

| Line | Existing path / resource literal |
| --- | --- |
| 118 | `/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k.csv` |
| 119 | `/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped.csv` |
| 120 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity_bilateral_sum_filtered_1_185x185.csv` |

## scripts/morphological/morphology_regions_filter_by_counts.py

Remove regions containing less than 0.05% of cells and plot all regional cell counts. Input: /ho

Entry points / definitions: Top-level script; executes on import.

| Line | Existing path / resource literal |
| --- | --- |
| 1 | `Remove regions containing less than 0.05% of cells and plot all regional cell counts. Input: /ho me/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped.csv. Regions are defined by mapped_region. ` |
| 12 | `/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped.csv` |
| 13 | `/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered.csv` |
| 14 | `/home/csy/TranscriptomicConnectome/data/dendritic_morphology/region_cell_counts_bar.png` |

## scripts/morphological/zscore_normalize.py

Entry points / definitions: zscore_normalize_csv (line 10)

| Line | Existing path / resource literal |
| --- | --- |
| 53 | `/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered.csv` |
| 54 | `/home/csy/TranscriptomicConnectome/data/dendritic_morphology/preprocessed_features_101k_mapped_filtered_zscore.csv` |

## scripts/multidimensional/four_similarity_logistic_ln_109_lollipop.py

Independent script: numpy, pandas, scipy, matplotlib, statsmodels.

Entry points / definitions: read_matrix (line 32); load_mapping (line 43); correlation (line 74); prepare_pairs (line 87); fit_logistic (line 115); compute_auc (line 149); summarize_subset (line 169); draw_lollipop (line 183); shared_limits (line 264); draw_structure_heatmap (line 277); draw_logistic_structure_heatmap (line 350); export_logistic_beta (line 424); run (line 442); main (line 473)

| Line | Existing path / resource literal |
| --- | --- |
| 474 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv` |
| 476 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_109x109.csv` |
| 477 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_109x109_inverse_normalized_diagonalmax.csv` |
| 478 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_109x109_normalized_diagonalmax.csv` |
| 479 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv` |
| 481 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py` |
| 482 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json` |
| 483 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/logistic_ln_compact/four_dimensions_109` |

## scripts/multidimensional/logistic_multidimensional.py

Standalone reproduction from the five original CSV matrices.

Entry points / definitions: fit_score_decomposition (line 39); save_figure (line 76); plot_model_results (line 83); plot_overall_comparison (line 196); export_joint_single_comparison (line 228); plot_oof_auc (line 315); plot_structure_logistic (line 383); load_mapping (line 551); main (line 582)

| Line | Existing path / resource literal |
| --- | --- |
| 584 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA` |
| 585 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/logistic_results/5` |
| 587 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py` |
| 588 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json` |
| 593 | `genetic/brain_region_correlation_1_109x109.csv` |
| 594 | `spatial/spatial_closeness_full_regions_109x109_inverse_normalized_diagonalmax.csv` |
| 595 | `topological/topological_similarity_109x109_normalized_diagonalmax.csv` |
| 596 | `morphology/region_pearson_corr_zscore_109x109.csv` |
| 597 | `connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv` |

## scripts/multidimensional/logistic_ols_generate_adjusted_stability.py

Actual-data adjusted relationships and node-subsampling coefficient stability.

Entry points / definitions: logistic_fit (line 28); load (line 49); dyadic_cov (line 77); enlarge_relationship_style (line 90); save (line 101); clean (line 110); annotate_p_value (line 115); adjusted_logistic (line 122); partial_ols (line 177); stability (line 226); main (line 275)

| Line | Existing path / resource literal |
| --- | --- |
| 50 | `logistic_results/input_audit.json` |
| 63 | `logistic_results/standardization.csv` |
| 125 | `logistic_results/coefficients.csv` |
| 178 | `ols_results/coefficients.csv` |

## scripts/multidimensional/multidimensional_matrix_spearman_5.py

Compute a 5 x 5 Spearman matrix from five label-aligned 109 x 109 CSVs. Output all valid off-

Entry points / definitions: read_matrix (line 25); calculate_spearman (line 53); _enlarge_plot_fonts (line 77); plot_spearman_heatmap (line 201); plot_spearman_heatmap_full_labels (line 303); main (line 435)

| Line | Existing path / resource literal |
| --- | --- |
| 17 | `Zhuang-ABCA/genetic/brain_region_correlation_1_109x109.csv` |
| 18 | `Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv` |
| 19 | `Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv` |
| 20 | `Zhuang-ABCA/spatial/spatial_closeness_full_regions_109x109_inverse_normalized_diagonalmax.csv` |
| 21 | `Zhuang-ABCA/topological/topological_similarity_109x109_normalized_diagonalmax.csv` |
| 437 | `/home/csy/TranscriptomicConnectome/data/matrix` |
| 438 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/multidimensional` |

## scripts/multidimensional/ols_multidimensional.py

Standalone reproduction from the five original CSV matrices.

Entry points / definitions: fit_score_decomposition (line 38); save_figure (line 75); plot_model_results (line 82); plot_overall_comparison (line 195); export_joint_single_comparison (line 227); plot_oof_multiple_r (line 315); plot_structure_multiple_r (line 401); load_mapping (line 504); main (line 535)

| Line | Existing path / resource literal |
| --- | --- |
| 537 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA` |
| 538 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/ols_results/5` |
| 540 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/anatomy_config.py` |
| 541 | `/home/csy/TranscriptomicConnectome/project/pylib-main/anatomy/resources/tree.json` |
| 546 | `genetic/brain_region_correlation_1_109x109.csv` |
| 547 | `spatial/spatial_closeness_full_regions_109x109_inverse_normalized_diagonalmax.csv` |
| 548 | `topological/topological_similarity_109x109_normalized_diagonalmax.csv` |
| 549 | `morphology/region_pearson_corr_zscore_109x109.csv` |
| 550 | `connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv` |

## scripts/multidimensional/plot_binned_mean_lnC_linear_multidimensional.py

Binned mean(ln(C)) for nonzero connections in four dimensions, with linear fits weighted by

Entry points / definitions: read_matrix (line 20); summarize (line 32); fit_bins (line 61); jackknife (line 81); plot (line 106); draw_plot (line 163); main (line 182)

| Line | Existing path / resource literal |
| --- | --- |
| 183 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA` |
| 184 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/multidimensional` |
| 186 | `genetic/brain_region_correlation_1_185x185.csv` |
| 188 | `spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv` |
| 190 | `topological/topological_similarity_185x185_normalized_diagonalmax.csv` |
| 192 | `morphology/region_pearson_corr_zscore_109x109.csv` |
| 194 | `connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |

## scripts/multidimensional/plot_four_dimensions_nonzero_percentage.py

Plot binned nonzero percentages for gene, spatial, ontology and morphology with count-weighted

Entry points / definitions: read_matrix (line 22); summarize (line 36); fit_bins (line 68); jackknife (line 90); plot (line 115); draw_plot (line 172); main (line 191)

| Line | Existing path / resource literal |
| --- | --- |
| 193 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA` |
| 194 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/multidimensional` |
| 196 | `genetic/brain_region_correlation_1_185x185.csv` |
| 198 | `spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv` |
| 200 | `topological/topological_similarity_185x185_normalized_diagonalmax.csv` |
| 202 | `morphology/region_pearson_corr_zscore_109x109.csv` |
| 204 | `connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |

## scripts/multidimensional/plot_spearman_scheme2.py

Binned Spearman analysis preserving paths; run main() directly. Percentile 95% CIs use 1,000

Entry points / definitions: rho (line 21); interval (line 27); summarize (line 51); fit_bins (line 75); lowess_matrix (line 89); bubble (line 103); smooth_series (line 108); pair_data (line 145); draw_overlay (line 152); save_figure (line 205); add_landscape_colorbar (line 213); draw_landscape (line 224); draw_3d_landscape (line 278); main (line 330)

| Line | Existing path / resource literal |
| --- | --- |
| 331 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/multidimensional/linear` |
| 332 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 333 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 334 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv` |
| 335 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological/topological_similarity_185x185_normalized_diagonalmax.csv` |
| 336 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_109x109.csv` |
| 337 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_109x109.csv` |
| 338 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/morphology/region_pearson_corr_zscore_109x109.csv` |

## scripts/multidimensional/plot_weighted_correlation_summary.py

Coupling baseline versus modulation; preserve the original path configuration.

Entry points / definitions: main (line 25)

| Line | Existing path / resource literal |
| --- | --- |
| 14 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/multidimensional/linear/scheme2_weighted_bubbles` |

## scripts/ontological/ontological_similarity.py

Entry points / definitions: find_bstruct13 (line 14); find_lca (line 40); tree_distance (line 65); tree_similarity (line 91); build_similarity_matrix (line 119); compute_tree_similarity_from_conn_csv (line 138); filter_intersecting_pairs_by_tree_similarity_1 (line 183); filter_intersecting_pairs_by_tree_similarity_2 (line 296)

| Line | Existing path / resource literal |
| --- | --- |
| 423 | `/home/csy/TranscriptomicConnectome/data/selected_pairs_or_regions/below_threshold_connectivity_pairs_no_diagonal.csv` |
| 424 | `/home/csy/TranscriptomicConnectome/data/selected_pairs_or_regions/above_threshold_correlation_points.csv` |
| 429 | `/home/csy/TranscriptomicConnectome/data/intersecting_pairs_(5)_tree_sim_lt_` |
| 444 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 445 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological_similarity_185x185.csv` |

## scripts/plot_density_robust_huber.py

Teal two-dimensional histogram retaining scatter layout, with ln(C) on the x-axis.

Entry points / definitions: read_pairs (line 19); main (line 50)

| Line | Existing path / resource literal |
| --- | --- |
| 52 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 53 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 54 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/connectivity_gene_all_nonzero` |

## scripts/plot_gene_similarity_violin_by_connectivity.py

Show gene-similarity distributions under five connectivity conditions; output violin plot and

Entry points / definitions: read_matrix (line 22); summarize (line 42); plot_results (line 79); main (line 144)

| Line | Existing path / resource literal |
| --- | --- |
| 146 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 147 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/genetic/brain_region_correlation_1_185x185.csv` |
| 148 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA` |

## scripts/process_matrix.py

Entry points / definitions: normalize_to_01 (line 11); apply_transformation (line 30); set_diagonal_max (line 72); process_matrix (line 82); main (line 113)

| Line | Existing path / resource literal |
| --- | --- |
| 115 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv` |
| 116 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv` |

## scripts/spatial/compute_region_distance_matrix_full_regions.py

Calculate symmetric mean nearest distances for regions in a connectomics CSV: d_sym(A, B) = 0.5

Entry points / definitions: build_region_voxel_mask (line 43); compute_pairwise_distances (line 54); main (line 180)

| Line | Existing path / resource literal |
| --- | --- |
| 29 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 38 | `/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv` |

## scripts/transcriptomic/add_parcellation_to_h5ad.py

Entry points / definitions: Top-level script; executes on import.

| Line | Existing path / resource literal |
| --- | --- |
| 5 | `/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2.h5ad` |
| 8 | `/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/ccf_coordinates_1_with_name.csv` |
| 36 | `/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation.h5ad` |

## scripts/transcriptomic/brain_region_cell_counts_filter.py

Entry points / definitions: Top-level script; executes on import.

| Line | Existing path / resource literal |
| --- | --- |
| 6 | `/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation-213regions.h5ad` |
| 65 | `/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-parcellation_mapped_0.05%.h5ad` |
| 91 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_0.05%_filtered_count.png` |
| 92 | `筛选后的柱状图已保存到: /home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_0.05%_filtered_count.png` |
| 142 | `/home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_211_count.png` |
| 143 | `筛选前的柱状图已保存到: /home/csy/TranscriptomicConnectome/pics/Zhuang-ABCA/Zhuang-ABCA_1_211_count.png` |

## scripts/transcriptomic/get_region_matrix.py

Entry points / definitions: apply_transformation (line 12)

| Line | Existing path / resource literal |
| --- | --- |
| 55 | `/home/csy/TranscriptomicConnectome/matrix/Zhuang-ABCA/connectivity_bilateral_sum_filtered_1_185x185.csv` |
| 60 | `/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-parcellation_mapped_0.05%.h5ad` |
| 117 | `/home/csy/TranscriptomicConnectome/matrix/Zhuang-ABCA/brain_region_correlation_1_185x185.csv` |

## scripts/transcriptomic/map_h5ad_Zhuang_ABCA_to_213.py

Map H5AD parcellation_term_name to 213 acronyms in connectivity_bilateral_sum.csv. Build Allen

Entry points / definitions: get_target_regions (line 19); get_target_from_id_path (line 25); map_parcellation_to_213 (line 38); main (line 117)

| Line | Existing path / resource literal |
| --- | --- |
| 119 | `/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation.h5ad` |
| 120 | `/home/csy/TranscriptomicConnectome/data/Zhuang-ABCA/Zhuang-ABCA-1-log2-with-parcellation-213regions.h5ad` |
| 121 | `/home/csy/TranscriptomicConnectome/matrix/connectivity_bilateral_sum.csv` |

## scripts/transcriptomic/parcellation_index_to_name.py

Entry points / definitions: Top-level script; executes on import.

| Line | Existing path / resource literal |
| --- | --- |
| 4 | `project/data/transcriptomic_data/ccf_coordinates_1.csv` |
| 5 | `project/data/transcriptomic_data/parcellation_to_parcellation_term_membership.csv` |
| 28 | `project/data/transcriptomic_data/ccf_coordinates_1_with_name.csv` |

