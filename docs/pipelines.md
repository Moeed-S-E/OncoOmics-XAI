# Pipelines

Run every command from the repository root with `uv run python -m <module>`. Most modules resolve paths through `oncoomics.core.paths`, but the modules marked "relative paths" below must be run from the root. Dataset locations are in [`dataset_registry.md`](dataset_registry.md). Output directories are in [`reports.md`](reports.md).

Memory: the tissue modeling steps load the 485,577-probe methylation matrix (about 580 MB as float32, more during pandas transposes) and need several GB of free RAM.

## Tissue engine

### 1. Data preparation

| Order | Module | Reads | Writes |
| :--- | :--- | :--- | :--- |
| 1 | `oncoomics.data.manifests.build_manifest` | TCGA clinical matrix, RNA and methylation headers | `data/interim/tissue/sample_manifest.parquet` (297 samples) |
| 2 | `oncoomics.pipelines.tissue.preprocessing.rna` | manifest, `HiSeqV2` | `data/interim/tissue/rna_expression.parquet` |
| 3 | `oncoomics.pipelines.tissue.preprocessing.methylation` | manifest, `HumanMethylation450.gz` | `data/interim/tissue/methylation_expression.parquet` |
| 4 | `oncoomics.pipelines.tissue.preprocessing.alignment_check` | both parquet files (read-only) | stdout and exit code |

`oncoomics.pipelines.tissue.preprocessing.alignment` prints sample overlaps between the three raw TCGA files. It is an exploration step and writes nothing.

### 2. Models

| Module | What it does | Output directory |
| :--- | :--- | :--- |
| `oncoomics.pipelines.tissue.models.baseline` | 5-fold early-fusion XGBoost baseline | `reports/tissue/benchmarks/` |
| `oncoomics.pipelines.tissue.models.tabular` | 3 models (RF, XGBoost, LightGBM) x 3 modalities (`RNA_only`, `Meth_only`, `Multiomic_Fusion`). Also records selected biomarkers per fold | `reports/tissue/benchmarks/`, `reports/tissue/biomarkers/` |
| `oncoomics.pipelines.tissue.models.multimodal` | PyTorch dual-encoder late fusion | `reports/tissue/benchmarks/` |

All use 5-fold `StratifiedGroupKFold` grouped by patient. Hyperparameters come from `configs/tissue.yaml`.

### 3. Explainability and pathways

| Order | Module | Notes | Output directory |
| :--- | :--- | :--- | :--- |
| 1 | `oncoomics.explainability.shap_analysis` | Out-of-fold `TreeExplainer` SHAP for early-fusion XGBoost | `reports/tissue/explainability/` |
| 2 | `oncoomics.integration.pathways.enrichment` | CpG-to-gene mapping with `GPL16304`, then Enrichr through GSEApy. **Needs network access**, so its output cannot be reproduced offline | `reports/tissue/biomarkers/` |
| 3 | `oncoomics.evaluation.scientific_audit` | Patient-overlap and fold-coverage audit, summary of SHAP and pathway reports | `reports/tissue/audit/` |

### 4. Clinical stage stress test

```bash
uv run python -m oncoomics.pipelines.tissue.evaluation.clinical_stress_test
```

Early (I-II) vs. normal and late (III-IV) vs. early (I-II). Output: `reports/tissue/clinical_stress_tests/`.

### 5. Zero-shot external validation

Models are trained on TCGA-COAD only. Each module downloads missing inputs (matrix files, platform annotations) and caches them.

| Module | Cohort | Modality |
| :--- | :--- | :--- |
| `oncoomics.pipelines.tissue.evaluation.external_gse42752` | GSE42752 | 450K methylation |
| `oncoomics.pipelines.tissue.evaluation.external_gse48684` | GSE48684 | 450K methylation, CRC and precancerous adenoma |
| `oncoomics.pipelines.tissue.evaluation.external_gse193535` | GSE193535 | 450K methylation, paired adjacent normals |
| `oncoomics.pipelines.tissue.evaluation.external_gse44076` | GSE44076 | RNA microarray (`GPL13667`, downloaded with GEOparse) |
| `oncoomics.pipelines.tissue.evaluation.external_gse39582` | GSE39582 | RNA microarray (`GPL570` annotation) |

Output: `reports/tissue/external_validation/`. RNA microarray cohorts are z-scored per sample across shared genes to align them with RNA-seq.

### 6. Statistical controls (Phase 1B)

```bash
uv run python -m oncoomics.evaluation.permutation_tests
```

Relative paths. Runs RNA-only XGBoost with the same patient-grouped CV, then computes bootstrap 95% CIs, calibration (Brier, ECE) and 20 patient-aware label permutations. Output: `reports/tissue/` (`tissue_bootstrap_cis.csv`, `tissue_calibration_curve.csv`, `permutation_test_results.csv`, `phase1b_controls_summary.json`).

With 20 permutations the smallest possible p-value is `1/21 = 0.0476`. Raise `N_PERMUTATIONS` in the module for a finer test.

## Liquid-biopsy engine

Two workflows exist: cfRNA on `GSE174302` and cfDNA 5mC (MCTA-Seq) on `GSE124600`. Both are `internally_evaluated`, neither is externally validated. The 5hmC dataset `GSE263030` is `blocked` and has no pipeline (Phase 04 audited it only). All modules below use relative paths and run from the repository root.

| Order | Module | Reads | Writes |
| :--- | :--- | :--- | :--- |
| 1 | `oncoomics.data.manifests.inspect_liquid_biopsy` | `*_family.soft.gz` in each `data/raw/liquid_biopsy/<gse>/` | `data/manifests/dataset_manifest.csv`, `reports/liquid_biopsy/dataset_feasibility/feasibility_summary.csv` |
| 2 | `oncoomics.pipelines.liquid_biopsy.preprocessing.cfrna` | manifest, the two `GSE174302_*-available-samples.txt.gz` matrices | `data/interim/liquid_biopsy/gse174302_*` parquet files, QC plots in `reports/liquid_biopsy/preprocessing/` |
| 3 | `oncoomics.pipelines.liquid_biopsy.models.cfrna_model` | intron-spanning log1p CPM matrix | `reports/liquid_biopsy/benchmarks/` |

The benchmark compares logistic regression, random forest, XGBoost and LightGBM on three feature sets (`all_cfrna`, `mRNA_only`, `circRNA_only`) for two tasks (CRC vs. healthy, CRC vs. other cancers). It uses 5-fold `StratifiedKFold` with the top 200 features per fold and 300 bootstrap resamples for CIs. The folds are not patient-grouped because the metadata has no patient identifier.

| Order | Module | Notes | Output directory |
| :--- | :--- | :--- | :--- |
| 4 | `oncoomics.explainability.plasma_explanations` | Linear log-odds contributions per sample, calibration curve, predictive entropy for CRC vs. healthy. Reads the evidence table if it exists | `reports/liquid_biopsy/explainability/` |

### cfDNA 5mC (`GSE124600`)

Inputs are `GSE124600_sumP_20181112CRC_uploadGEO_dup1.5_6_12_C_umepm.txt.gz` and `GSE124600_family.soft.gz` in `data/raw/liquid_biopsy/gse124600/`. These two modules were not re-run in Phase 0; the committed reports were checked against the interim manifest instead.

| Order | Module | Reads | Writes |
| :--- | :--- | :--- | :--- |
| 1 | `oncoomics.pipelines.liquid_biopsy.preprocessing.cfdna_methylation` | the two raw files above | `data/interim/liquid_biopsy/gse124600_*.parquet`, QC plot in `reports/liquid_biopsy/cfdna_methylation/` |
| 2 | `oncoomics.pipelines.liquid_biopsy.models.cfdna_methylation_model` | the interim parquet files | `reports/liquid_biopsy/cfdna_methylation/gse124600_5mc_*` |

Labels come from the sample-title prefix (`Pcrc` = CRC) and agree with the SOFT `disease state` field (139 CRC, 129 healthy). The model uses 5-fold `StratifiedKFold` on samples. Variance filtering, top-200 `SelectKBest` and scaling are fitted inside each training fold. There is no donor identifier, so the folds are not donor-grouped and donor independence is not shown. Two negative controls are reported: the `_m_dup1.5` title tag (AUC `0.4947`) and locus-detection/sparsity summaries (AUC `0.7600`). The latter is a caveat on the signal. There is no external 5mC cohort.

The 5hmC (`cfdna_5hmc`), fragmentomics, generic methylation and multimodal fusion modules are zero-byte placeholders and have no commands.

## Integration

```bash
uv run python -m oncoomics.integration.cross_pipeline.tissue_plasma_comparison
```

Relative paths. Selects stable plasma mRNAs per fold and compares them with the tissue SHAP and CpG-mapped biomarker genes (Fisher exact test). It reads `reports/tissue/explainability/` or, if absent, the flat `reports/` copy. It writes plasma biomarker tables and plots to `reports/liquid_biopsy/explainability/` and the overlap summary to `reports/integration/cross_pipeline_validation/`.

Run the rest in this order. They need the tissue-engine outputs in `reports/` and the plasma biomarker table from the command above.

| Order | Module | Notes | Output directory |
| :--- | :--- | :--- | :--- |
| 2 | `oncoomics.integration.pathways.plasma_enrichment` | Enrichr (`KEGG_2021_Human`, `GO_Biological_Process_2023`) on plasma biomarkers, overlap with tissue pathways. **Needs network access** | `reports/integration/pathway_analysis/` |
| 3 | `oncoomics.integration.evidence.evidence_builder` | Merges tissue SHAP, CpG-mapped genes, plasma stability and pathway counts, scores each gene 0-100 with `evidence_scoring.score_cross_compartment_evidence`, and assigns four tiers | `reports/integration/biomarker_evidence/` |
| 4 | `oncoomics.evaluation.site_audit` | GSE174302 subgroup audit by sex, age group and collection-center tag at fixed healthy-control thresholds. Reads the uncertainty summary written by `plasma_explanations` | `reports/integration/final_validation/` |
| 5 | `oncoomics.integration.pathways.background_sensitivity` | Re-runs tissue and plasma Enrichr enrichment with a platform-matched background (RNA matrix genes, `GPL16304`-mapped genes, plasma mRNA features) and compares each term with the genome-wide result. **Needs network access** | `reports/integration/pathway_analysis/` |
| 6 | `oncoomics.evaluation.cfrna_audit_run` | `GSE174302` SOFT file, interim matrices and historical benchmark outputs. Runs in about 10 minutes and under 1 GB of memory | `reports/liquid_biopsy/cfrna/audit/*.json` (metadata, leakage, centre validation, feature confounding, summary) |
| 7 | `oncoomics.evaluation.cfrna_external_run prepare`, then commit, then `evaluate` | `GSE186587` count matrix and series record (download from GEO into `data/raw/liquid_biopsy/gse186587/`), the `GSE186607` SOFT file, `GSE174302` raw counts and Phase 02 sample metadata. Runs in under a minute each | `reports/liquid_biopsy/cfrna/external_validation/gse186587/`, `models/liquid_biopsy/cfrna/gse174302_frozen_models.json`. `evaluate` stops unless the frozen files are committed and their checksums verify |
| 8 | `oncoomics.evaluation.cfdna_audit_run 5mc`, then `5hmc`, then `summary` | `GSE124600` SOFT file and both supplementary matrices, the interim 5mC files, `GSE263030` SOFT file and count matrix, the Xena hg19 gene table. The 5mC step takes about 10 minutes and about 3 GB of memory; the 5hmC step reads labels nowhere and trains nothing | `reports/liquid_biopsy/cfdna/audit/*.json`, `gse124600_sample_table.csv`, `gse124600_stable_loci.csv` |

`plasma_explanations` reads the evidence table, so re-run it after step 3 if you want the evidence columns in its output. The research summary of these results is in [`final_report.md`](final_report.md).

## Re-running without overwriting published results

```bash
ONCOOMICS_REPORT_OUTPUT_DIR=/tmp/oncoomics_rerun uv run python -m oncoomics.pipelines.tissue.models.tabular
```

This redirects modules that use `paths.report_dir`. The relative-path modules listed above ignore it. Copy `reports/` first before re-running those.

## Streamlit portal

```bash
uv run streamlit run app.py
```

Reads precomputed files from `reports/` only. It has 8 tabs: six tissue tabs, `Liquid Biopsy (cfRNA)` and `Tissue–Plasma Integration`. See [`reports.md`](reports.md) for which files it needs.

## Tests

```bash
uv run pytest
```
