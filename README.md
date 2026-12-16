# OncoOmics XAI

Pipeline for aligning clinical, RNA expression, and DNA methylation data by
sample ID, then benchmarking tabular classifiers on tumor vs. normal tissue.

## Setup

Requires Python 3.12 or newer. Install dependencies with `uv sync`.

## Cohort

The processed cohort contains 297 samples:

- 278 Primary Tumor samples (label 1)
- 19 Solid Tissue Normal samples (label 0)

## Project status

1. Preprocessing and sample alignment: done.
2. Leakage-free XGBoost baseline on fused RNA + methylation features: done.
3. Benchmark of 3 models x 3 modalities with biomarker stability: done.
4. Explainability (XAI) analysis: not started.

## Pipeline

Run commands from the repository root:

```bash
uv run python -m src.sample_manifest
uv run python -m src.rna_preprocessing
uv run python -m src.methylation_preprocessing
```

The pipeline reads raw inputs from `data/raw/` and writes intermediate Parquet
files to `data/interim/`. The `data/` directory is git-ignored.

## Cross-modality alignment

Run this check after generating the intermediate files:

```bash
uv run python src/cross-modality-alignment.py
```

It reads only the sample-ID metadata and checks that sample IDs in both
expression matrices match the manifest's order exactly. It supports the
methylation matrix with samples on either rows or columns and does not load or
rewrite the large probe matrix.

## Modeling

Both modeling scripts load the full RNA and methylation matrices, so they need
a large amount of memory. They write results to `reports/`.

Evaluation setup shared by both scripts:

- 5-fold `StratifiedGroupKFold` (seed 42), grouped by patient so no patient
  appears in both training and validation folds.
- All feature selection runs inside each training fold only:
  - RNA: variance threshold, then the top 200 genes by ANOVA F-score.
  - Methylation: drop probes with more than 20% missing values, median
    imputation, variance threshold, then the top 200 CpG probes by ANOVA
    F-score.
- Class imbalance is handled with `scale_pos_weight` (XGBoost) or
  `class_weight="balanced"` (LightGBM, Random Forest).
- Predictions use a 0.5 threshold.

### Baseline

```bash
uv run python -m src.baseline_xgboost
```

XGBoost on early-fusion features (200 RNA genes + 200 CpG probes).

Outputs: `baseline_xgboost_folds.csv`, `baseline_xgboost_summary.json`,
`baseline_xgboost_oof_confusion_matrix.csv`.

Out-of-fold result: ROC-AUC 0.9998, PR-AUC 0.99999. Of 19 normal samples, 17
were classified correctly. All 278 tumor samples were classified correctly.

### Tabular benchmark

```bash
uv run python -m src.tabular_benchmark
```

Compares XGBoost, LightGBM, and Random Forest on three feature sets: RNA only,
methylation only, and multi-omic fusion.

Outputs:

- `tabular_benchmark_folds.csv`: per-fold metrics for every model and modality.
- `tabular_benchmark_summary.csv`: mean fold metrics and out-of-fold metrics,
  sorted by out-of-fold ROC-AUC.
- `selected_biomarkers_by_fold.json`: genes and CpG probes selected in each
  fold, plus those selected in all 5 folds.

Out-of-fold ROC-AUC ranges from 0.998 to 1.000 across all nine combinations.
Random Forest scores 1.0 on every modality. XGBoost and LightGBM reach 0.895
to 0.947 specificity at the 0.5 threshold, because they misclassify 1 to 2 of
the 19 normal samples.

Because the normal class has only 19 samples and every combination scores near
the ceiling, these metrics cannot separate the models or show that fusion helps.
Read the differences as noise.

## Repository layout

- `src/`: preprocessing, alignment check, and modeling scripts.
- `notebooks/01_sample_alignment.ipynb`: sample alignment exploration.
- `reports/`: modeling outputs (CSV and JSON).
- `data/raw/`, `data/interim/`, `data/processed/`: inputs and intermediates
  (git-ignored).
