# Processing order and manuscript figures

All paths below are relative to the repository root. Configure each script's paths before running. These are existing entry points, not a newly automated pipeline.

## Raw-data preprocessing

1. `scripts/connectivity/combine_matrix.py`: average ipsilateral and contralateral 213-region matrices after replacing NaN with zero. Labels and directionality are retained; the filename uses “sum” for historical reasons.
2. `scripts/transcriptomic/parcellation_index_to_name.py`: map coordinate parcellation indices to terms, prioritizing SUBS over broader levels. Requires coordinate and membership CSVs.
3. `scripts/transcriptomic/add_parcellation_to_h5ad.py`: attach terms by cell identifiers and remove cells without a matching annotation.
4. `scripts/transcriptomic/map_h5ad_Zhuang_ABCA_to_213.py`: map each term to its deepest ancestor in the 213-region set; remove Unassigned cells. Output region column: `brain_region`.
5. `scripts/transcriptomic/brain_region_cell_counts_filter.py`: retain regions representing at least 0.05% of cells after mapping.
6. `scripts/connectivity/filter_connectivity.py`: restrict connectivity to represented regions. `scripts/transcriptomic/get_region_matrix.py`: average cell expression by region and compute `region_expr.T.corr()`; align to the filtered connectivity matrix.
7. `scripts/spatial/compute_region_distance_matrix_full_regions.py`: use 25-um annotation, including each region's descendants; average the two directional mean nearest-voxel distances. `scripts/process_matrix.py`: reverse min–max normalize distances, then set diagonal to 1. For ontology normalization use `inverse_normalize=False`, `transform_method='none'` and `set_diagonal=True`.
8. `scripts/ontological/ontological_similarity.py`: construct raw anatomical-tree similarity, with zero diagonal. It returns twice the shared root-to-LCA node count; see the audit before describing its raw scale. Normalize the full 185-region matrix and then set diagonal to 1.
9. `scripts/morphological/filter_179k_to_101k.py`: select reconstructions using the supplied-to-the-original-study cell list. External BrainParcellation/Vaa3D scripts perform resampling, feature extraction, failed-SWC handling and anatomical preprocessing. Those scripts and raw inputs are not supplied here.
10. `scripts/morphological/map_r316_to_connectivity.py`: map morphology labels to the 185-region set. `morphology_regions_filter_by_counts.py`: retain regions with at least 0.05% of successfully mapped cells. `zscore_normalize.py`: standardize selected features using sample SD plus 1e-10. `compute_morphological_correlation.py`: average available configured features by mapped_region and correlate regional vectors.
11. `scripts/filter_matrix_by_morphological_region.py`: configure and repeat for each matrix to obtain the morphology-aligned 109-region subset. It filters a single input matrix per run. Extract normalized spatial/ontology matrices without renormalizing.

The source package contains processed matrix outputs, not the raw inputs needed to rerun steps 1–10. Historical preprocessing paths are not uniform. Record actual external revisions, selected features and intermediate cell counts during a raw-data rerun.

## Figure-to-script map

| Manuscript analysis | Existing script(s) | Inputs / prerequisite |
| --- | --- | --- |
| Fig. 1a, Fig. 2a matrix heatmaps | scripts/generate_heatmap_2_positioned.py | 109/185 matrices, anatomy tree/config; independently ordered sets |
| Fig. 1b,c five-matrix Spearman | scripts/multidimensional/multidimensional_matrix_spearman_5.py | Five 109-region matrices |
| Fig. 1d,e raw-score AUC and Pearson ln(C) | scripts/multidimensional/four_similarity_logistic_ln_109_lollipop.py | Five 109-region matrices plus mapping configuration; filename is historical, presence output is empirical AUC |
| Fig. 2b strength quartiles | scripts/compare_matrix_correlations.py | 185 connectivity and transcriptomic matrices |
| Fig. 2c Huber density plot | scripts/plot_density_robust_huber.py | Same matrices; CLI available |
| Fig. 2d connection classes | scripts/connectivity/generate_connectivity_distribution_heatmap.py | Same matrices and anatomy ordering |
| Fig. 2e gene distributions by class | scripts/plot_gene_similarity_violin_by_connectivity.py | Same matrices |
| Fig. 3a intra-structure distributions | scripts/13structural/compute_bstructs13_region_level_correlation_similarity.py | Same matrices/tree; imports compute_bstructs13_connectivity_similarity.py |
| Fig. 3b within-structure logistic/Pearson | scripts/13structural/structure_logistic_ln_185_heatmap.py | Same matrices plus anatomy mapping |
| Fig. 3 structure connection ratio versus G | scripts/13structural/plot_bstructs13_nonzero_percentage_vs_gene_similarity.py | 185 matrices plus tree/config |
| Fig. 3 connected/strong centroids | scripts/13structural/plot_bstructs13_connectivity_vs_correlation.py | 185 matrices plus tree/config |
| Fig. 3 representative projections | scripts/13structural/2D_package/representative_strong_projections_IA_fixed.py | 185 matrices, tree/config and two included 50-um NRRDs; sibling audit_panel_alignment.py |
| Fig. 4 structural/regional decomposition | scripts/13structural/logistic_within_between_bstructs13.py; scripts/13structural/ols_within_between_bstructs13.py | 185 matrices plus tree/config; 2,000 logistic and 20,000 OLS structure-bootstrap draws |
| Fig. 4 output replotting | scripts/13structural/plot_logistic_ols_figures.py | Prior logistic/OLS decomposition outputs; no need to repeat bootstrap just to replot |
| Fig. 5a,c stratification/local maps | scripts/multidimensional/plot_spearman_scheme2.py | 185 spatial/ontology and 109 morphology matrices; 1,000 unordered-pair bootstrap draws |
| Fig. 5b weighted summary | scripts/multidimensional/plot_weighted_correlation_summary.py | scheme2 output CSVs; run after preceding script |
| Fig. 6a connection percentages | scripts/multidimensional/plot_four_dimensions_nonzero_percentage.py | 185 gene/spatial/ontology, 109 morphology; delete-one-region jackknife |
| Fig. 6b binned mean ln(C) | scripts/multidimensional/plot_binned_mean_lnC_linear_multidimensional.py | Same sets; positive pairs only |
| Fig. 6f,g prediction; full multivariable estimates | scripts/multidimensional/logistic_multidimensional.py; scripts/multidimensional/ols_multidimensional.py | Five 109-region matrices, mapping; repeated five-fold held-out-source CV |
| Fig. 6d,e stability; Supplementary Fig. 2a,b adjusted relations | scripts/multidimensional/logistic_ols_generate_adjusted_stability.py | Prior full-model outputs in the expected HERE-relative directories; 1,000 subsamples of 87 regions |
| Supplementary Fig. 2c,d within-structure model fit | scripts/multidimensional/logistic_multidimensional.py; scripts/multidimensional/ols_multidimensional.py | Same 109-region inputs and mapping; in-sample metrics, not CV |

The updated `four_similarity_logistic_ln_109_lollipop.py` provides both Supplementary Fig. 1 panels: `structures_logistic_presence_109.png` (and PDF/SVG) contains globally standardized within-structure logistic coefficients; `structures_ln_strength_109.png` contains within-structure Pearson correlations with ln(C). `summary_logistic_beta_109.csv` records coefficients, scales and fit status. The separate `structures_roc_auc_presence_109.png` is descriptive AUC and must not be substituted for Supplementary Fig. 1a. Whole-brain AUC remains the Fig. 1d output.

For the audited 109-region mapping, set both `config_path` and `tree_path` to None, and set `mapping_path` to the absolute path of `validation/region_mapping_109.csv`. This recovered workspace mapping was checked against another existing mapping and the workspace Allen hierarchy. Configure the matrix/output paths as described in README; no source logic changes are required.

Schematic artwork and final panel assembly are not supplied as a reproducible figure-assembly pipeline. The scripts may export additional exploratory figures and statistics beyond the final manuscript panels. See [SCRIPT_INDEX.md](SCRIPT_INDEX.md) for all 40 scripts and the audit for the distinction between supported analyses and exact figure provenance.
