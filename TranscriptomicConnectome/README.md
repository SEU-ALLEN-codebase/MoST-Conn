# MoST-Conn: multimodal attributes and the mouse connectome

Analysis code accompanying **“Multimodal brain attributes selectively align with connectivity strength rather than connection presence”**, by Shuyan Chen and Yufeng Liu.

The analyses compare directed mesoscale connectivity with transcriptomic similarity, spatial closeness, ontological similarity and morphological similarity. They distinguish binary connection presence from the strength of existing connections, using 185 regions for transcriptomic analyses and a common 109-region subset for analyses involving morphology.

This submission copy preserves the calculations, executable statements, parameter defaults and filenames of the current author-supplied source. The updated four_similarity_logistic_ln_109_lollipop.py is included byte-for-byte. Chinese comments and docstrings have been translated into English. Runtime messages, data labels and path strings remain unchanged. These are research scripts with individually configured paths, rather than an installed Python package or a one-command workflow.

## Repository contents

```text
README.md
requirements.txt                  Core matrix-analysis and plotting dependencies
requirements-preprocessing.txt    Additional raw-data preprocessing dependencies
requirements-atlas.txt            Additional anatomical rendering dependencies
requirements-optional.txt         Optional distance correlation
scripts/
  connectivity/                   Bilateral averaging and region filtering
  transcriptomic/                 Cell mapping, filtering and regional expression
  spatial/                        Symmetric mean nearest-region distances
  ontological/                    Anatomical-tree similarity
  morphological/                  Reconstruction selection and feature processing
  13structural/                   Within-structure and structural/regional analyses
    2D_package/atlas/             Supplied 50-um annotation and template NRRDs
  multidimensional/               Binning, multivariable models and prediction
results/<modality>/matrix/         Supplied processed CSV matrices
tools/validate_submission.py      Independent matrix and CV audit
docs/WORKFLOW.md                  Processing order and figure-to-script map
docs/DEPENDENCIES.md              Python and external dependency details
docs/SCRIPT_INDEX.md              Complete script inventory and path locations
docs/MANUSCRIPT_CODE_AUDIT.md      Manuscript comparison and remaining limitations
validation/                      Audit outputs and preservation checks
```

The 203-region connectivity/transcriptomic matrices are retained as intermediate artifacts; they are not the manuscript's 185- or 109-region analysis sets. All supplied CSV and NRRD files are preserved byte-for-byte.

## Installation

Create an isolated Python environment and install the core requirements:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell alternative:
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Core pins record the existing **Python 3.10.10** Windows environment used for this submission audit. They are not a recovered environment lockfile from the original study, and a fresh installation has not been tested. Transitive dependencies are not locked. See [dependency details](docs/DEPENDENCIES.md).

Install additional requirements for the corresponding workflows:

```bash
python -m pip install -r requirements-preprocessing.txt  # H5AD and atlas-distance preprocessing
python -m pip install -r requirements-atlas.txt          # Representative projection rendering
python -m pip install -r requirements-optional.txt       # Optional --dcor analysis
```

`anatomy`, `file_io` and morphology `config` are external project modules, not similarly named PyPI packages. Obtain SEU-ALLEN pylib and the original BrainParcellation morphology-processing resources separately. The latter's exact source revision and feature configuration are absent from the supplied materials. See [external dependencies](docs/DEPENDENCIES.md#external-projects-and-resources).

## Start with the supplied matrices

Run the numerical audit from the repository root:

```bash
python tools/validate_submission.py --output validation/numerical_audit.json
```

This checks labels, dimensions and finite values; verifies 109-region subsets; reproduces key manuscript counts, correlations and full-model coefficients; and executes the original CV solver/split functions for six model specifications. It requires neither cell-level data nor anatomical hierarchy files. It does not rerun all bootstrap analyses or generate all manuscript figures.

An existing command-line figure entry point accepts the included data directly:

```bash
python scripts/plot_density_robust_huber.py --connectivity results/connectivity/matrix/connectivity_bilateral_sum_filtered_1_185x185.csv --correlation results/transcriptomic/matrix/brain_region_correlation_1_185x185.csv --output generated/figure2c
```

It produces `13_density_robust_huber_ln.png` and `.pdf`, using 16,989 connected directed off-diagonal pairs, natural-log connectivity and Huber regression with tuning constant 1.345.

## Configure other scripts

Most scripts use absolute Linux paths beginning with `/home/csy/TranscriptomicConnectome/`. These defaults are preserved. Before executing an entry point, edit its input, output and external-library path assignments for your environment. Some preprocessing scripts execute at import time; run them after configuration rather than importing them for inspection. Use separate output directories for new runs to avoid overwriting prior outputs.

The historical layout differs from the submission layout:

| Historical matrix directory | Included directory |
| --- | --- |
| `data/matrix/Zhuang-ABCA/connectivity/` | `results/connectivity/matrix/` |
| `data/matrix/Zhuang-ABCA/genetic/` | `results/transcriptomic/matrix/` |
| `data/matrix/Zhuang-ABCA/spatial/` | `results/spatial/matrix/` |
| `data/matrix/Zhuang-ABCA/topological/` | `results/ontological/matrix/` |
| `data/matrix/Zhuang-ABCA/morphology/` | `results/morphological/matrix/` |

For scripts using `ROOT` and `FILES`, update both. For example, set `ROOT = Path('/your/checkout/results')` and the transcriptomic entry to `transcriptomic/matrix/brain_region_correlation_1_109x109.csv`. Changing only ROOT leaves old subdirectories unresolved. Earlier scripts sometimes use `matrix/Zhuang-ABCA/` instead; inspect each assignment. The [script index](docs/SCRIPT_INDEX.md) lists path-bearing source lines.

For adjusted relationships and stability, configure full logistic and OLS scripts to write to `scripts/multidimensional/logistic_results/` and `scripts/multidimensional/ols_results/`, respectively, or update the consumer's HERE-relative paths consistently. It verifies the prior runs' input hashes and coefficients.

## Input conventions and definitions

- CSV headers and first columns contain region acronyms. Align rows and columns by labels.
- Connectivity rows are sources and columns are targets. Reciprocal entries are separate observations. Pairwise analyses exclude self-connections.
- Despite filenames containing `bilateral_sum`, connectivity is **(ipsilateral + contralateral) / 2**, with NaN replaced by zero before averaging.
- Connected means `C > 0`; several scripts equivalently use `C != 0` for the nonnegative supplied matrices.
- The manuscript's strength categories use mean and population SD (`ddof=0`) over **all 185 × 185 entries**, including zeros and diagonal entries. Marginal: `0 < C <= mean`; salient: `mean < C <= mean + 3*SD`; strong: `C > mean + 3*SD`.
- The 185-region strong threshold is **0.5765058670942099**. Fig. 5 applies this reference threshold to morphology too; do not recalculate it from 109 regions.
- Strength models use `ln(C)` for positive connections, not `log(1+C)` or `ln(mean(C))`.
- Full multivariable models standardize using all valid off-diagonal 109-region pairs. CV uses training-only standardization; training excludes both endpoints belonging to held-out source-region groups.
- Morphology is rescaled by `(r + 1) / 2` for the relevant visualizations, not substituted into every analysis.

## Data and external resources

Processed matrices are supplied. Raw connectivity inputs, H5AD cells and coordinate/membership metadata, SWC reconstructions, intermediate morphology features, the 25-um annotation, anatomical tree/configuration and external morphology tools are not bundled. Two 50-um NRRDs for anatomical rendering are included.

Sources recorded in the manuscript:

- Connectivity: Oh et al., Nature (2014), [doi:10.1038/nature13186](https://doi.org/10.1038/nature13186), Supplementary Table 3.
- MERFISH: Zhang et al., Nature (2023), [doi:10.1038/s41586-023-06808-9](https://doi.org/10.1038/s41586-023-06808-9); [Zhuang-ABCA-1 description](https://alleninstitute.github.io/abc_atlas_access/descriptions/Zhuang-ABCA-1.html).
- Anatomy: [Allen CCF resources](https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/) and [SEU-ALLEN pylib](https://github.com/SEU-ALLEN-codebase/pylib).
- Morphology: [Zenodo record 13761460](https://doi.org/10.5281/zenodo.13761460).

These references identify provenance; this task did not verify remote availability or retrieve the original resources.

## Reproducibility status

The audit reproduces the reported 185-region counts (34,040 total, 16,989 connected, 300 strong pairs), 109-region counts (11,772 total, 6,328 connected), key Fig. 1–2 correlations, and Fig. 6 full-model and CV results to the manuscript's reported precision. All 40 original scripts retain identical ASTs after excluding docstrings; 446 Chinese comment/docstring tokens were translated across 33 files.

The updated four-dimension script was also run successfully: its standardized within-structure Logistic coefficients now support Supplementary Fig. 1a, with independent coefficient agreement within 2.95e-13. A validated existing workspace mapping is included as `validation/region_mapping_109.csv`; set both anatomy paths to None to use this explicit mapping.

See [the manuscript–code audit](docs/MANUSCRIPT_CODE_AUDIT.md) for evidence and unresolved items, including raw ontology scale, missing preprocessing provenance, morphology feature availability and manual path configuration. Static agreement is distinguished from numerical reproduction. This package should not be described as fully reproduced from raw data.

## Citation and license

Cite the manuscript above and the datasets/software relevant to your use. The manuscript lists [SEU-ALLEN-codebase/MoST-Conn](https://github.com/SEU-ALLEN-codebase/MoST-Conn) as the code repository. No publication DOI, release tag or code license was supplied; none is invented here. Before public release, authors should add their chosen code license and final citation metadata and confirm redistribution terms for the atlas files and processed data.
