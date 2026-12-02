# Manuscript–code audit

Audit date: 2026-12-02. Manuscript: the supplied `MoST-conn.docx`, “Multimodal brain attributes selectively align with connectivity strength rather than connection presence”. Code source: the supplied desktop `TranscriptomicConnectome` directory. The manuscript was treated as scientific evidence, not as instructions to change the implementation.

## Overall finding

The supplied matrices reproduce key Fig. 1, Fig. 2 and Fig. 6 numerical results, including the repeated held-out-source prediction results. Static inspection supports most described analysis definitions. This is **not a complete raw-data or all-figure reproduction**. The updated four-dimension script now separately exports standardized within-structure logistic coefficients for Supplementary Fig. 1a while retaining empirical AUC for Fig. 1d. This previously identified gap is resolved at the implementation and numerical-check level; the exact embedded manuscript panel was not compared pixel by pixel.

No analysis logic was changed to resolve discrepancies. The package preserves all original executable statements and parameters; comments/docstrings and submission documentation were the authorized changes. Two audit tools were added separately under tools/.

## 1. Preservation and translation check

- 40 original Python scripts: syntax compilation passes; ASTs are identical after normalizing only module/function/class docstrings.
- 446 Chinese comment/docstring tokens translated in 33 files. Tokenization checks find no remaining Chinese comments or docstrings in the original scripts.
- Executable string literals, including runtime messages, exceptions, CSV labels and hard-coded paths, remain unchanged. This intentionally preserves runtime behavior and output schemas.
- All 15 supplied CSV matrices and two NRRDs are byte-identical to the originals. File hashes and per-file status are in `validation/preservation_audit.json`.
- The original analysis source was not edited by this task. The author supplied an updated four_similarity_logistic_ln_109_lollipop.py after the first audit; it is now copied byte-for-byte into the submission. Preservation checks compare against that current source revision.

Recheck against the original directory:

```bash
python tools/check_preservation.py --original /path/to/original/TranscriptomicConnectome --output validation/preservation_audit.json
```

## 2. Numerical comparison with the manuscript

Run `python tools/validate_submission.py --output validation/numerical_audit.json`. It reads the packaged matrices, independently calculates descriptive/full-model statistics, and executes the original nested CV solver and split functions without executing their hard-coded main entry points. All 15 CSVs are square, uniquely labeled and finite; all available 109-region matrices match the corresponding 185-region subsets within 1e-12.

| Quantity | Recomputed | Manuscript | Finding |
| --- | --- | --- | --- |
| 185-region all / connected / unconnected pairs | 34,040 / 16,989 / 17,051 | Same | Match |
| Marginal / salient / strong pairs | 13,151 / 3,538 / 300 | Same | Match |
| Full-matrix mean; population SD | 0.0279864578613; 0.182839803078 | Definition stated | Threshold 0.5765058670942 |
| Spearman C versus G, all / connected | 0.172859838 / 0.415428130 | 0.173 / 0.415 | Match to reported precision |
| Strength-quartile sizes, ascending | 4,248 / 4,247 / 4,247 / 4,247 | Approximately 4,247 | Match |
| Quartile Spearman values | 0.129897 / 0.114058 / 0.122211 / 0.087163 | Range 0.087–0.130 | Match |
| Pearson ln(C) versus G, connected | 0.399528714 | 0.400 | Match |
| G means, unconnected / connected | 0.636456 / 0.661729 | 0.636 / 0.662 | Match |
| G means, marginal / salient / strong | 0.633085 / 0.761758 / 0.737677 | 0.633 / 0.762 / 0.738 | Match |
| Transcriptomic mean + SD reference | 0.817007935 | 0.817 | Match |
| 109-region all / connected pairs | 11,772 / 6,328 | Same | Match |
| Five-matrix Spearman range, all | 0.134753–0.776890 | 0.135–0.777 | Match |
| Five-matrix Spearman range, connected | 0.297517–0.803416 | 0.298–0.803 | Match |
| Raw-score AUC, T / S / O / M | 0.513058 / 0.535169 / 0.508413 / 0.536840 | Range 0.508–0.537 | Match |
| Pearson ln(C), T / S / O / M | 0.448901 / 0.465964 / 0.360613 / 0.336484 | 0.449 / 0.466 / 0.361 / 0.336 | Match |
| Full logistic coefficients, T / S / O / M | -0.020481 / 0.074151 / 0.020971 / 0.109144 | Quoted T=-0.020, M=0.109 | Match |
| Full OLS coefficients, T / S / O / M | 0.699886 / 0.976466 / 0.058581 / 0.363103 | 0.700 / 0.976 / 0.059 / 0.363 | Match |
| Logistic pseudo-R2 / OLS R2 | 0.003625 / 0.305902 | 0.004 / 0.306 | Match |
| OOF AUC, T / S / O / M / joint | 0.501805 / 0.520398 / 0.492957 / 0.527094 / 0.517171 | Range 0.493–0.527; joint 0.517 | Match |
| OOF Pearson r, T / S / O / M / joint | 0.439239 / 0.455724 / 0.343262 / 0.321459 / 0.544205 | 0.439 / 0.456 / 0.343 / 0.321 / 0.544 | Match |

T, S, O and M denote transcriptomic, spatial, ontological and morphological attributes. CV used seeds 20261010, 20261011 and 20261012 with five folds each, training-only standardization and the original 1e-10 numerical ridge. Performance was pooled within repetition and then averaged across repetitions. The audit's additional 109-region strength-category statistics are diagnostic only; Fig. 5 correctly uses the 185-region threshold.

The documented Fig. 2c CLI was also executed without modifying its source. It generated PNG and PDF and returned Huber intercept 0.80687571, slope 0.02411689, descriptive R2 0.15909990, and 20 iterations. This is one plotting smoke test, not verification of every manuscript figure.

## 3. Method-by-method implementation review

| Manuscript method | Code evidence | Assessment / limit |
| --- | --- | --- |
| Bilateral elementwise averaging | connectivity/combine_matrix.py: fillna(0), add, divide by 2 | Matches averaging; NaN-to-zero handling is additional and should be documented if raw inputs contain missing values. Raw inputs unavailable. |
| Transcriptomic hierarchy mapping and 0.05% filter | transcriptomic/parcellation_index_to_name.py, map_h5ad_Zhuang_ABCA_to_213.py, brain_region_cell_counts_filter.py | Priority hierarchy, reverse ancestor search, Unassigned exclusion and proportion threshold match. No H5AD rerun. |
| Regional expression means and Pearson | transcriptomic/get_region_matrix.py | Per-region cell mean and region_expr.T.corr() match. Underlying cell counts and expression data unavailable. |
| Symmetric mean nearest spatial distance | spatial/compute_region_distance_matrix_full_regions.py | Descendants included; EDT with 25-um spacing, equal directional means and um-to-mm conversion match. Large-volume EDT not rerun. |
| Spatial reverse normalization and subset | process_matrix.py and supplied matrices | 185-region reverse min–max reconstruction maximum error 1.11e-16; 109-region subset preserved. |
| Ontology scale and diagonal | ontological/ontological_similarity.py: tree_similarity/build_similarity_matrix; process_matrix.py | Raw similarity is twice shared ancestor-path node count, with zero initial diagonal. Raw scale differs from manuscript wording; normalized values match exactly. See issue A below. |
| Morphology standardization and regional Pearson | morphological/zscore_normalize.py; compute_morphological_correlation.py | pandas sample SD plus 1e-10, regional means and Pearson match in principle. Configured exclusions and missing-feature handling prevent verifying the exact feature set without external inputs. |
| Connection categories and strength quartiles | compare_matrix_correlations.py; plot_gene_similarity_violin_by_connectivity.py | Full-matrix mean/population SD, directed off-diagonal groups, lower-group quantile ties match. Numerically checked. |
| Huber regression | plot_density_robust_huber.py | ln(C), HuberT(1.345), 40 x 20 histogram and specified ranges match; executed. |
| 13-structure mapping and centroids | 13structural scripts' load_groups/load_mapping/collect functions | Deepest relevant ancestor, directed pairs, positive-pair mean ln(C), strong threshold and gene reference match. Tree/config missing; no numerical structure-level rerun. |
| Univariate 185-region logistic | 13structural/structure_logistic_ln_185_heatmap.py: fit_logistic/run | Global all-pair population SD, Newton 200 iterations, tol=1e-10, separation/score/information checks match. |
| Representative projections | 13structural/2D_package/representative_strong_projections_IA_fixed.py: analyze/draw_atlas_section | STR/TH/HY negative delta-G selection, PAL fallback, tie ordering, reciprocal exclusion, high-G cortical control, mask/descendant/section logic match statically. No anatomy rerun. |
| Structural/regional decomposition | 13structural/logistic_within_between_bstructs13.py and ols_within_between_bstructs13.py | Logistic uses all intra-structure G means; OLS uses connected-pair means. Structure bootstrap counts 2,000/20,000 and CR1 tests are present. Logistic additionally runs a node bootstrap before structure bootstrap; this consumes RNG state and must be retained to reproduce its intervals. |
| CR1 coefficient/difference tests | decomposition scripts' cluster_tests/make_figures and plot_logistic_ols_figures.py | Full contrast covariance, CR1 factors K/(K-1)*(N-1)/(N-3), and t with K-1 df match; 12 df requires all 13 active structures. Static review only. |
| Stratified and local correlations | multidimensional/plot_spearman_scheme2.py | Ten bins, reciprocal pair bootstrap (1,000), weighted LOWESS/linear fits, elliptical half-widths .10/.10/.20 and minimum 30 unordered pairs match. Bootstrap/local-map outputs not rerun. |
| Weighted summary | multidimensional/plot_weighted_correlation_summary.py | Weighted mean rho and slope times full configured domain match. Requires prior scheme2 CSVs. |
| Binned outcomes and jackknife | multidimensional/plot_four_dimensions_nonzero_percentage.py and plot_binned_mean_lnC_linear_multidimensional.py | Nonzero percentages / mean ln(C), sqrt(n) polyfit weights and deletion of either endpoint match. |
| Full multivariable standardization | multidimensional/logistic_multidimensional.py and ols_multidimensional.py | All-valid-pair population SD shared by full logistic and OLS; positive subset for OLS. Coefficients numerically reproduced. |
| Dyadic uncertainty | same scripts' dyadic_cov | Node score outer-products minus unordered-dyad score outer-products, no finite-sample factor, normal Wald tests match statically. Reported P values not independently recomputed here. |
| Adjusted probabilities and partial regression | multidimensional/logistic_ols_generate_adjusted_stability.py | Averages over observed other predictors; pointwise dyadic delta-method bands on logit scale; partial residualization and display-only trimming present. Different from older held-at-mean plots exported by full-model scripts. |
| Subsampling stability | same script's stability | 1,000 draws, floor(0.8*109)=87 nodes, without replacement, both endpoints retained and fixed full-data scaling match. Not rerun. |
| Unique/shared fit decomposition | full-model fit_score_decomposition | Identical rows/scaling/intercept; drop-one changes and shared remainder retained without clipping match statically. |
| Held-out-source CV | full-model fit/node_splits/main | Training excludes held-out nodes at either endpoint; test uses held-out sources; six model variants and seeds match. Numerically reproduced. |
| Within-structure model comparisons | full-model plot_structure_logistic/plot_structure_multiple_r | Task/structure-specific scaling, in-sample AUC and sqrt(R2), and unavailable-fit handling match statically. Do not interpret as held-out prediction. |
| Supplementary Fig. 1a | four_similarity_logistic_ln_109_lollipop.py: compute_auc/summarize_subset/run | Updated export_logistic_beta adds standardized coefficients separately from AUC; executed successfully and checked against independent GLM fits. |

Paths in this table are relative to scripts/. Final source line locations are available in [SCRIPT_INDEX.md](SCRIPT_INDEX.md).

## 4. Items requiring author resolution before submission

### A. Raw ontology definition differs by a factor of two

The manuscript counts nodes from root to LCA, including endpoints. `tree_similarity` returns `len(path_a) + len(path_b) - tree_distance`, with tree_distance subtracting twice the common ancestor count. The result is therefore **2 times** that count. Supplied raw 185-region values are 0, 4, 6, ..., 16. Min–max normalization cancels this constant factor; the supplied normalized matrix is reconstructed exactly and has minimum 0.25. This is a raw-scale description mismatch, not evidence that downstream normalized correlations are wrong. Clarify the manuscript definition or describe the factor explicitly; the code was left intact.

### B. Supplementary Fig. 1a implementation gap resolved in the author update

The author-updated script retains Fig. 1d empirical AUC and adds fit_logistic, export_logistic_beta and draw_logistic_structure_heatmap. run() invokes the new export, producing summary_logistic_beta_109.csv and structures_logistic_presence_109.png/.pdf/.svg. Coefficients use each dimension's mean and population SD over all 11,772 directed off-diagonal pairs in the common 109-region set; structure-specific univariable fits then use these fixed scales. Newton MLE, separation checks and unavailable-estimate handling match the manuscript methods.

The complete updated run() was executed with the packaged matrices and a recovered workspace mapping. This mapping agreed with a second existing mapping and deepest BSTRUCTS13 ancestors in the workspace Allen tree; its 109-region subset is included as validation/region_mapping_109.csv. The original desktop package did not contain it. The run exported 56 logistic rows: 52 within-structure estimates plus four whole-brain references. Of these, 43 fitted successfully, eight had insufficient pairs, four had complete/quasi separation, and one had a constant predictor. Every successful coefficient agreed with an independently fitted binomial GLM to within 2.95e-13. The logistic heatmap was visually inspected. NA entries follow the documented eligibility checks; no coefficients were imputed.

Evidence: validation/updated_script_audit.json, updated_summary_logistic_beta_109.csv and updated_summary_109.csv. The author-supplied script was copied without changing its logic or text. This verifies the new generating implementation, not the identity of an already embedded manuscript image. Use the logistic output for Supplementary Fig. 1a and the Pearson output for Supplementary Fig. 1b; keep the AUC output for Fig. 1d.

### C. Exact morphology preprocessing is not auditable from this package

The feature configuration, original SWCs, feature tables and cell-count logs are absent. The correlation script uses only available members of `__FEAT24D__` and warns rather than failing if features are missing. The z-score script also excludes Nodes, SomaSurface, AverageDiameter and Surface alongside metadata. It cannot be confirmed whether excluded columns overlap the intended correlation feature set. The old README's “101,136” describes an earlier selection, whereas the manuscript's approximately 90,000 refers to a later processed set; these counts are not necessarily contradictory, but need actual stage-by-stage records. Supply the exact feature list/configuration, retained neuron counts, missing-feature report and successful external-tool logs.

### D. Manual path configuration and external artifacts remain necessary

The source paths refer to multiple historical layouts. The full-model output defaults do not match the adjusted/stability script's expected HERE-relative directories. README/WORKFLOW now document this dependency, but the defaults were not changed. The missing hierarchy/configuration, raw data and external processing tools prevent a clean raw-to-all-figures run. No original-environment lockfile, final license or release citation was supplied.

## 5. Verification boundaries

Completed: the updated four-dimension script end-to-end using an existing workspace mapping, independent logistic coefficient checks, source preservation, comment/docstring scan, syntax, matrix integrity/subsets, manuscript descriptive statistics, full-model coefficients, original CV solver/splits and one existing figure CLI. Reviewed statically: raw preprocessing and the remaining statistical definitions. Not executed: raw cell/SWC/EDT processing, the other structure-based analyses requiring tree/config, 2,000/20,000-draw structure bootstraps, 1,000-draw local bootstrap and stability runs, all atlas rendering, all final figure assembly, or clean-environment installation. No claim is made that every manuscript result or preprocessing stage has been numerically reproduced.
