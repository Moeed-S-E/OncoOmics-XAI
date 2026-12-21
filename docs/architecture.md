# Architecture

## Layout

All code is the installable package `oncoomics` in `src/oncoomics/` (built with `uv_build`, Python 3.12+). `uv sync` installs it in editable mode, so every module can be run with `uv run python -m oncoomics.<module>` from the repository root.

```text
src/oncoomics/
├── core/             config.py, paths.py, logging.py, random_state.py, exceptions.py
├── data/
│   ├── loaders/      tcga.py (header readers), geo.py (download and gzip helpers), ega.py (empty)
│   ├── manifests/    build_manifest.py (TCGA), inspect_liquid_biopsy.py (GEO plasma cohorts)
│   └── validation/   empty stubs
├── pipelines/
│   ├── tissue/       settings.py, splits.py
│   │   ├── preprocessing/   rna, methylation, alignment, alignment_check
│   │   ├── features/        empty stubs (selection logic still lives in each model module)
│   │   ├── models/          baseline, tabular, multimodal, params
│   │   └── evaluation/      clinical_stress_test, external_gse42752 / 48684 / 193535 / 44076 / 39582
│   └── liquid_biopsy/
│       ├── preprocessing/   cfrna, cfdna_methylation (implemented); cfdna_5hmc, fragmentomics (empty)
│       ├── models/          cfrna_model, cfdna_methylation_model (implemented);
│       │                    methylation_model, hydroxymethylation_model, fragmentomics_model,
│       │                    multimodal_fusion (empty)
│       ├── features/        empty stubs
│       └── evaluation/      empty stubs
├── explainability/   shap_analysis, plasma_explanations (implemented); feature_stability,
│                     patient_explanations, uncertainty (empty)
├── evaluation/       metrics, scientific_audit, confidence_intervals, calibration, permutation_tests,
│                     site_audit (GSE174302 subgroup and collection-center audit)
├── integration/
│   ├── biomarker_mapping/   cpg_to_gene (implemented); gene_mapping, genomic_regions (empty)
│   ├── pathways/            enrichment (tissue GSEApy), plasma_enrichment (plasma Enrichr, tissue-plasma pathway overlap)
│   ├── cross_pipeline/      tissue_plasma_comparison (implemented); biomarker_validation (empty)
│   ├── evidence/            evidence_builder, evidence_scoring (cross-compartment 0-100 score)
│   └── plasma_multiomics/   donor alignment, feature mapping, evidence aggregation, fusion eligibility
├── biomarker_intelligence/
│   ├── schema.py             versioned validated candidate evidence records
│   ├── discovery.py          evidence ingestion from verified historical reports
│   ├── evidence.py           cross-modality grouping and transparent ranking categories
│   └── run_biomarker_intelligence.py  deterministic report generation
├── portal/
│   ├── pages.py              Streamlit report-exploration pages
│   └── audit.py              reproducibility and final repository audits
├── liquid_biopsy_ui.py      Streamlit renderers for the liquid-biopsy and integration tabs
└── reporting/        empty stubs
```

Files listed as empty are zero-byte placeholders that mark planned work. They contain no code and are not functional pipelines. "Implemented" means code and a workflow exist; it does not mean externally validated (see [`status.md`](status.md)).

## Three engines

| Engine | Data | Status |
| :--- | :--- | :--- |
| Tissue | TCGA-COAD (RNA-seq + 450K methylation), 5 GEO tissue cohorts | Implemented |
| Liquid biopsy | Plasma cohorts in `configs/datasets.yaml` | cfRNA (`GSE174302`) and cfDNA 5mC (`GSE124600`) are `internally_evaluated`; neither is externally validated; cfDNA 5hmC (`GSE263030`) is `blocked` |
| Integration | Outputs of the other two engines | Tissue-to-plasma gene overlap, CpG-to-gene mapping, tissue and plasma pathway enrichment, and cross-compartment evidence scoring are implemented |

The liquid-biopsy modalities are kept separate on purpose. 5mC methylation, 5hmC, cfRNA and fragmentomics are different assays and must not share a feature matrix (see the comments in `configs/liquid_biopsy.yaml`).

## Configuration

| File | Content |
| :--- | :--- |
| `configs/project.yaml` | Directory names, default seed, logging, and the report directory for each engine and category |
| `configs/datasets.yaml` | Location, modality and source URL of every dataset |
| `configs/tissue.yaml` | Tissue settings: CV, preprocessing thresholds, model hyperparameters, PyTorch settings, pathway settings |
| `configs/liquid_biopsy.yaml` | Liquid-biopsy modality plan with per-modality status (vocabulary in [`status.md`](status.md)) |
| `configs/experiments/` | Reserved for per-experiment overrides. None exist yet |

The tissue values were copied from the original scripts, so changing them changes the published results. The header of `configs/tissue.yaml` mentions a test that pins them, but no such test exists in `tests/` yet. Write floats in YAML as `1.0e-4`, not `1e-4`, because PyYAML reads the latter as a string.

## Paths

`oncoomics.core.paths` builds absolute paths from the repository root, so modules work from any working directory. The root is found from, in order:

1. the `ONCOOMICS_ROOT` environment variable,
2. the location of the installed source file,
3. the current directory and its parents.

Helpers:

* `paths.report_dir(engine, category)` returns the output directory from `configs/project.yaml`.
* `paths.find_report(filename, engine="tissue")` returns an existing report from any of an engine's directories. It lets readers find reports that have not been moved out of the flat `reports/` directory.
* `paths.geo_cohort_file(accession)` and `paths.liquid_biopsy_raw_dir(dataset_id)` read `configs/datasets.yaml`.

Setting `ONCOOMICS_REPORT_OUTPUT_DIR=/some/dir` makes `report_dir` return `/some/dir/<engine>/<category>`, so a workflow can be re-run without overwriting published reports. Reading through `find_report` is unaffected.

Not every module uses these helpers yet. The cfRNA preprocessing and model, the plasma manifest builder, the tissue-plasma comparison, plasma pathway enrichment, evidence builder, plasma explanations, site audit and the Phase 1B permutation tests still use hard-coded relative paths such as `Path("reports/liquid_biopsy/benchmarks")`. Run them from the repository root, and note that `ONCOOMICS_REPORT_OUTPUT_DIR` does not redirect their output.

## Design rules

* **No leakage.** Variance filtering, imputation and `SelectKBest` run inside each training fold only. Folds use `StratifiedGroupKFold` grouped by `bcr_patient_barcode`, so no patient appears in both train and test (`pipelines/tissue/splits.py`).
* **Zero-shot external validation.** GEO cohorts are never used for training or threshold tuning.
* **Fixed seeds.** `random_state: 42` in every config.
* **Raw data is read-only.** Outputs go to `data/interim/`, `data/processed/` or `reports/`.
* **`data/` is git-ignored.** The portal needs only `reports/`.
* **Research use only.** No output is a diagnosis.

## Tests

`uv run pytest` runs 53 tests (all pass) in `tests/`: config loading, path helpers, manifest construction, and patient-group splitting. No test trains a model, because the full pipeline needs a large amount of memory.

## Known issues

* Resolved: `LogisticRegression(alpha=10.0)` in `cfrna_model.py`, `tissue_plasma_comparison.py` and `plasma_explanations.py` is valid. In scikit-learn 1.10 `alpha` replaces `C` (`alpha = 1/C`, `C` is deprecated). Verified on 2026-12-20: `alpha=10.0` and `C=0.1` give identical coefficients, so no benchmark rerun is needed. `pyproject.toml` pins `scikit-learn>=1.10.0`; older versions reject `alpha`.
* `pipelines/tissue/evaluation/external_validation.py` is an empty file. The GSE42752 validation is in `external_gse42752.py`.
