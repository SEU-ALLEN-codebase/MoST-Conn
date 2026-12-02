# Dependency provenance and verification

## Python packages

Core pins come from the existing local Python 3.10.10 installation. They record the submission audit environment, not the unknown original study environment. No packages were installed or upgraded; no clean-environment installation was performed. Transitive dependencies are not locked.

| Import | Distribution | Use |
| --- | --- | --- |
| numpy | numpy | Arrays, algebra and resampling |
| pandas | pandas | Labeled matrices and CSV |
| scipy | scipy | Statistics, clustering, sparse arrays and EDT |
| matplotlib, mpl_toolkits | matplotlib | Figures and 3D axes |
| seaborn | seaborn | Heatmaps and distributions |
| statsmodels | statsmodels | Logistic, OLS and Huber models |
| sklearn | scikit-learn | Model metrics |
| adjustText | adjustText | Label placement |
| threadpoolctl | threadpoolctl | Numerical thread control |
| scanpy | scanpy | H5AD preprocessing; additional requirements |
| nrrd | pynrrd | Atlas loading; atlas requirements |
| skimage | scikit-image | Atlas surfaces; atlas requirements |
| dcor | dcor | Optional distance correlation |

Standard-library imports are not requirements. mpl_toolkits comes with matplotlib. Do not substitute import names sklearn, skimage or nrrd for the distribution names above.

The matrix audit uses numpy, pandas, scipy, statsmodels, scikit-learn and threadpoolctl. Plotting checks are recorded separately. Scanpy, pynrrd and dCor workflows were not run; unknown versions are deliberately unpinned. Resolve and record them when reproducing raw preprocessing. Export a complete frozen environment only after executing the intended full workflow.

## External projects and resources

| Module/resource | Requirement |
| --- | --- |
| anatomy.anatomy_core and anatomy.anatomy_config | SEU-ALLEN pylib with parse_ana_tree, BSTRUCTS13 and atlas paths. Supply a checkout and make its root importable. |
| file_io.load_image | SEU-ALLEN pylib image loading; the script anticipates SimpleITK-backed loading. Follow that checkout's own dependencies. |
| config.__FEAT24D__ | BrainParcellation-main/microenviron/config.py. Exact file/revision missing. Do not install unrelated PyPI config. |
| Morphology preprocessing | Original resample_swc.py, get_global_features.py, reprocess_failed_swc.py, preprocess.py, Vaa3D and required plugins/runtime. Not included. |
| Hierarchy | pylib anatomy/resources/tree.json and anatomy_config.py; some scripts read these as data. |
| 25-um CCF annotation | Required for EDT preprocessing; not included. |
| 50-um annotation/template | Included in scripts/13structural/2D_package/atlas/; update absolute defaults. |
| Arial fonts | Some scripts register fonts from a historical directory. Supply the intended fonts or accept fallback, which may change layout. |

Sibling imports compute_bstructs13_connectivity_similarity and audit_panel_alignment refer to included scripts; retain their directory placement.

Some sys.path.insert expressions assume scripts/pylib-main/ or scripts/BrainParcellation-main/, while others use absolute paths. PYTHONPATH alone does not fix data-file paths or a wrongly resolved config module. Inspect [SCRIPT_INDEX.md](SCRIPT_INDEX.md) before preprocessing.

The old README described suppressing a Vaa3D subprocess failure caused by a missing Qt library. Suppressing an exit error does not establish successful resampling. No such repair was made here. A functioning toolchain and original processing logs are needed to verify that stage.
