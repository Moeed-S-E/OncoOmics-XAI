# Migration Audit (Phase 1)

Audit date: 2026-12-18. Audited commit: `8dc6e77` on `main` (clean working tree).

This document records the repository state before the three-engine migration
and the decisions taken to keep scientific behaviour unchanged.

## 1. Repository state

| Item | Finding |
| :--- | :--- |
| Git | Clean tree on `main`, remote `origin` (GitHub). 7 local feature branches. |
| Python | 3.12.12 in `.venv`, managed by uv 0.9.28. |
| Packaging | `pyproject.toml` (name `bravo`) has no build system. `src/` is a flat package with `src/__init__.py`. |
| Entry points | `main.py` prints a greeting only. `app.py` is a 6-tab Streamlit dashboard reading `reports/`. |
| Tests | None. `pytest` is not installed. |
| YAML | `PyYAML` is not installed or locked; it must be added for `configs/*.yaml`. |
| Hardware | 7 GB RAM (about 2 GB free during audit), 12 CPUs. |

## 2. Source modules

All 18 scripts are run from the repository root and use relative paths
(`Path("data/...")`, `Path("reports")`). Running them from another directory
fails. None of them import each other except the two noted below.

| Script | Lines | Responsibility | Reads | Writes |
| :--- | ---: | :--- | :--- | :--- |
| `dataset_inspection.py` | 16 | TSV header readers (`read_tsv_header`, `get_sample_ids`) | raw TCGA headers | none |
| `sample_alignment.py` | 103 | Prints header stats and 3-way overlaps (exploration) | raw clinical, RNA, methylation | stdout |
| `sample_manifest.py` | 86 | Builds the 297-sample manifest | raw clinical, RNA, methylation headers | `data/interim/sample_manifest.parquet` |
| `rna_preprocessing.py` | 83 | HiSeqV2 to samples x genes float32 | manifest, `data/raw/rna/HiSeqV2` | `data/interim/rna_expression.parquet` |
| `methylation_preprocessing.py` | 154 | 450K to probes x samples float32 | manifest, `HumanMethylation450.gz` | `data/interim/methylation_expression.parquet` |
| `cross-modality-alignment.py` | 114 | Read-only check of sample order in both parquet files | interim parquet metadata | stdout, exit code |
| `baseline_xgboost.py` | 217 | 5-fold early-fusion XGBoost | interim parquet | `baseline_xgboost_*` |
| `tabular_benchmark.py` | 294 | 3 models x 3 modalities, biomarker stability | interim parquet | `tabular_benchmark_*`, `selected_biomarkers_by_fold.json` |
| `multimodal_pytorch.py` | 314 | Dual-encoder late fusion | interim parquet | `multimodal_pytorch_*` |
| `xai_shap.py` | 349 | OOF TreeExplainer SHAP for early-fusion XGBoost | interim parquet | `shap_*` |
| `pathway_enrichment.py` | 271 | GPL16304 CpG-to-gene mapping and Enrichr (network) | `selected_biomarkers_by_fold.json`, `shap_biomarker_rankings.csv`, GPL16304 | `cpg_to_gene_mapping.csv`, `gseapy_*` |
| `scientific_audit.py` | 210 | Fold patient-overlap audit, summary of SHAP and pathway reports | manifest, 3 reports | `fold_audit.csv`, `scientific_audit_*` |
| `clinical_stress_test.py` | 314 | Early vs normal, late vs early | manifest, clinical, interim parquet | `clinical_stress_test*` |
| `external_validation.py` | 225 | GSE42752 450K zero-shot | interim methylation, GEO matrix (downloads) | `external_validation_gse42752.csv` |
| `external_validation_gse48684.py` | 369 | GSE48684 450K, CRC and adenoma tasks | interim methylation, SOFT file | `external_validation_gse48684*` |
| `external_validation_gse193535.py` | 397 | GSE193535 450K paired adjacent normals | interim methylation, GEO matrix | `external_validation_gse193535.csv`, `gse193535_*` |
| `external_validation_rna.py` | 378 | GSE44076 RNA, GPL13667 via GEOparse (downloads) | interim RNA, GEO matrix | `external_validation_gse44076*` |
| `external_validation_gse39582.py` | 417 | GSE39582 RNA, GPL570 annotation (downloads) | interim RNA, GEO matrix | `external_validation_gse39582*` |

Internal imports: `sample_alignment.py` and `sample_manifest.py` import from
`dataset_inspection.py` with a `try: from .x / except ImportError: from x`
fallback so both `python -m src.x` and `python src/x.py` work.

### Duplicated code

The same logic is copied across modules with small differences:

| Logic | Copies | Differences that matter |
| :--- | :--- | :--- |
| `orient_methylation*` | 8 | Four variants. Baseline, benchmark, PyTorch and SHAP require a unique sample axis and raise otherwise. Stress test checks only `set(columns)` and falls back to transposing. External validation scripts check columns first, then index. |
| RNA and methylation fold selection | 5 | Same steps and thresholds. Return types differ (index arrays, NumPy arrays or lists). PyTorch adds `StandardScaler` after selection. |
| `sensitivity_at_specificity`, `specificity_score` | 3 | Same results. |
| Model hyperparameters | 8 | Same values everywhere: XGBoost (200, depth 4, lr 0.05, 0.8/0.8), LightGBM (same + balanced), RF (300, depth 8, balanced). Dict order differs between scripts, which changes row order in output CSVs. |
| GEO download helpers | 2 | `external_validation.py` uses `urlretrieve`; `gse39582` resumes partial downloads. `is_valid_gzip` is identical. |
| GPL gene-map loaders | 2 | GSE44076 uses GEOparse and the first column containing "symbol". GSE39582 parses the `.annot.gz` table and prefers an exact "Gene Symbol" column. These are not interchangeable. |

**Decision:** keep each module's own copy of the methylation orientation,
fold selection and model-construction code. Merging them would change
error-handling paths or output row order, and the full models cannot be
re-run on this machine to prove equivalence (see section 6). Only the code
that is identical is shared: metric helpers, `is_valid_gzip`, TSV header
readers. Model hyperparameter values move to `configs/tissue.yaml`, while
each module keeps its own dict order. A test checks that the config values
equal the original literals.

## 3. Data

Total on disk: `data/raw` 1.4 GB, `data/external` 1.1 GB, `data/interim` 789 MB.
`data/` is git-ignored. SHA-256 checksums for all 22 files were recorded
before migration (`data/manifests/pre_migration_data_sha256.txt` after Phase 4).

| Current path | Content | Used by |
| :--- | :--- | :--- |
| `data/raw/clinical/COAD_clinicalMatrix` | TCGA-COAD clinical (UCSC Xena) | manifest, alignment, stress test, notebook |
| `data/raw/rna/HiSeqV2` and `HiSeqV2.gz` | RNA-seq, plain and gzipped copy | plain: scripts; gz: notebook only |
| `data/raw/methylation/HumanMethylation450.gz` | 450K beta values | manifest, preprocessing, notebook |
| `data/raw/methylation/illuminaMethyl450_hg19_GPL16304_TCGAlegacy` | 450K probe annotation | pathway enrichment |
| `data/raw/methylation/hugo_gencode_good_hg19_V24lift37_probemap` | RNA gene probemap | unused |
| `data/interim/*.parquet` | Manifest, RNA (297 x 20,530), methylation (485,577 x 297) | all modelling scripts |
| `data/external/GSE42752/...` | 450K series matrix | **not found by the script** (see issue 1) |
| `data/external/GSE48684`, `GSE193535`, `GSE44076`, `GSE39582` | GEO cohorts | external validation |
| `data/external/GSE131013/...` | 13 KB series matrix | unused |
| `data/external/platforms/GPL570.annot.gz` | GPL570 annotation | GSE39582 |
| `data/external/platforms/GPL570.annot.gz.part` | Stale partial download (931 KB, older than the complete file) | none |
| `data/raw/external/*` | **Byte-identical second copies** of 5 cohorts (GSE131013, GSE193535, GSE39582, GSE44076, GSE48684), about 1.04 GB. Separate inodes, verified with `cmp`. | none |

## 4. Reports

43 tracked files in a flat `reports/` directory (22 PNG, 21 CSV/JSON). The
Streamlit app and three scripts (`pathway_enrichment`, `scientific_audit`,
`clinical_stress_test`) read reports by filename from `reports/`.

## 5. Notebooks and entry points

`notebooks/01_sample_alignment.ipynb` uses `../data/raw/...` paths (clinical,
`HiSeqV2.gz`, `HumanMethylation450.gz`) and imports no project code.

## 6. Existing issues found

1. **GSE42752 path mismatch.** `external_validation.py` looks for
   `data/external/GSE42752_series_matrix.txt.gz`, but the file is at
   `data/external/GSE42752/GSE42752_series_matrix.txt.gz`. A re-run would
   download it again. The migrated path points to the existing file.
2. **GPL13667 is not cached.** GSE44076 calls `GEOparse.get_GEO("GPL13667")`
   with `destdir=data/external/platforms`, which holds only GPL570. A re-run
   would download GPL13667.
3. **Duplicate GEO copies** in `data/raw/external` (about 1 GB). Not deleted
   during migration; deletion needs your confirmation.
4. **Wrong script names in `app.py` hints**: `shap_biomarkers.py`,
   `train_multimodal.py` (should be `xai_shap.py`, `multimodal_pytorch.py`).
5. **Full re-runs are not feasible here.** The modelling scripts load the
   methylation matrix (about 580 MB as float32, more during pandas
   transposes). With about 2 GB free RAM, baseline, benchmark, PyTorch, SHAP,
   stress test and 450K external validation are not re-run in this migration.
6. `pathway_enrichment.py` calls the Enrichr web service, so its enrichment
   output cannot be reproduced offline.

## 7. Migration plan and file mapping

Old scripts in `src/` become thin wrappers that call the new module's
`main()`. Their code moves with `git mv` so history is kept. Deviations from
the requested mapping are marked.

| Old file | New module | Note |
| :--- | :--- | :--- |
| `dataset_inspection.py` | `data/loaders/tcga.py` | Deviation: these are header readers, not validation. |
| `sample_alignment.py` | `pipelines/tissue/preprocessing/alignment.py` | |
| `sample_manifest.py` | `data/manifests/build_manifest.py` | |
| `rna_preprocessing.py` | `pipelines/tissue/preprocessing/rna.py` | |
| `methylation_preprocessing.py` | `pipelines/tissue/preprocessing/methylation.py` | |
| `cross-modality-alignment.py` | `pipelines/tissue/preprocessing/alignment_check.py` | Deviation: it checks TCGA RNA vs methylation sample order inside the tissue pipeline. It does not compare tissue with plasma. |
| `baseline_xgboost.py` | `pipelines/tissue/models/baseline.py` | |
| `tabular_benchmark.py` | `pipelines/tissue/models/tabular.py` | |
| `multimodal_pytorch.py` | `pipelines/tissue/models/multimodal.py` | |
| `clinical_stress_test.py` | `pipelines/tissue/evaluation/clinical_stress_test.py` | |
| `external_validation.py` | `pipelines/tissue/evaluation/external_gse42752.py` | Renamed for clarity. |
| `external_validation_gse48684.py` | `pipelines/tissue/evaluation/external_gse48684.py` | |
| `external_validation_gse193535.py` | `pipelines/tissue/evaluation/external_gse193535.py` | |
| `external_validation_rna.py` | `pipelines/tissue/evaluation/external_gse44076.py` | Renamed for clarity. |
| `external_validation_gse39582.py` | `pipelines/tissue/evaluation/external_gse39582.py` | |
| `scientific_audit.py` | `evaluation/scientific_audit.py` | |
| `xai_shap.py` | `explainability/shap_analysis.py` | |
| `pathway_enrichment.py` | `integration/pathways/enrichment.py` + `integration/biomarker_mapping/cpg_to_gene.py` | CpG mapping functions split out unchanged. |

Shared code extracted unchanged: metric helpers to `evaluation/metrics.py`,
GEO download helpers to `data/loaders/geo.py`.

### Data moves (no copies)

| From | To |
| :--- | :--- |
| `data/raw/clinical/` | `data/raw/tissue/tcga_coad/clinical/` |
| `data/raw/rna/` | `data/raw/tissue/tcga_coad/rna/` |
| `data/raw/methylation/HumanMethylation450.gz` | `data/raw/tissue/tcga_coad/methylation/` |
| `data/raw/methylation/illuminaMethyl450_hg19_GPL16304_TCGAlegacy` | `data/reference/platform_annotations/` |
| `data/raw/methylation/hugo_gencode_good_hg19_V24lift37_probemap` | `data/reference/gene_annotations/` |
| `data/external/GSE*/` | `data/raw/tissue/geo/GSE*/` (new folder: external tissue cohorts) |
| `data/external/platforms/*` | `data/reference/platform_annotations/` |
| `data/interim/*.parquet` | `data/interim/tissue/` |
| `data/raw/external/` | Left in place, flagged for deletion after your review. |

### Report moves

| Files | New directory |
| :--- | :--- |
| `baseline_xgboost_*`, `tabular_benchmark_*`, `multimodal_pytorch_*` | `reports/tissue/benchmarks/` |
| `external_validation_*`, `gse193535_*` | `reports/tissue/external_validation/` |
| `clinical_stress_test*` | `reports/tissue/clinical_stress_tests/` |
| `selected_biomarkers_by_fold.json`, `cpg_to_gene_mapping.csv`, `gseapy_*` | `reports/tissue/biomarkers/` |
| `shap_*` | `reports/tissue/explainability/` |
| `fold_audit.csv`, `scientific_audit_*` | `reports/tissue/audit/` (new folder) |

All existing results come from tissue cohorts, so they go under
`reports/tissue/`. `reports/integration/` is reserved for cross-pipeline
outputs, and none exist yet.

## 8. Verification plan

Re-running the full models is not possible here (section 6). To check
equivalence instead, the cheap steps run with outputs redirected to a
temporary directory, and their results are compared with the existing files:

- `sample_manifest` against the existing manifest parquet.
- RNA preprocessing against the existing RNA parquet.
- Alignment check (read-only).
- Scientific audit against `fold_audit.csv` and `scientific_audit_summary.json`.
- CpG-to-gene mapping against `cpg_to_gene_mapping.csv`.
- GSE39582 external validation (RNA only, all inputs cached) against
  `external_validation_gse39582.csv`.

Existing reports are never overwritten.
