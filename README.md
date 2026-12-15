# OncoOmics XAI

Preprocessing pipeline for aligning clinical, RNA expression, and DNA
methylation data by sample ID.

## Setup

Requires Python 3.12 or newer. Install dependencies with `uv sync`.

## Cohort

The processed cohort contains 297 samples:

- 278 Primary Tumor samples
- 19 Solid Tissue Normal samples

## Pipeline

Run commands from the repository root:

```bash
uv run python -m src.sample_manifest
uv run python -m src.rna_preprocessing
uv run python -m src.methylation_preprocessing
```

The pipeline reads raw inputs from `data/raw/` and writes intermediate Parquet
files to `data/interim/`.

## Cross-modality alignment

Run this check after generating the intermediate files:

```bash
uv run python src/cross-modality-alignment.py
```

It reads only the sample-ID metadata and checks that sample IDs in both
expression matrices match the manifest's order exactly. It supports the
methylation matrix with samples on either rows or columns and does not load or
rewrite the large probe matrix.