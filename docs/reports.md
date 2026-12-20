# Reports

Everything the project produces lands in `reports/`. The portal (`app.py`) reads only this directory, so the repository runs without `data/`.

The directory is **mid-migration**. Original tissue outputs are still flat in `reports/`. Newer outputs are in `reports/<engine>/<category>/`, as defined under `reports:` in `configs/project.yaml`. Code that reads a tissue report uses `paths.find_report(filename)`, which checks both locations.

## Layout

| Directory | Content | Written by |
| :--- | :--- | :--- |
| `reports/*.csv`, `*.json`, `*.png` (flat) | Original tissue results: tabular and PyTorch benchmarks, SHAP, GSEApy, CpG-to-gene map, clinical stress test, scientific audit, 5 GEO validations | tissue modules (see [`pipelines.md`](pipelines.md)) |
| `reports/tissue/` | Phase 1B files: `tissue_bootstrap_cis.csv`, `tissue_calibration_curve.csv`, `permutation_test_results.csv`, `phase1b_controls_summary.json` | `evaluation.permutation_tests` |
| `reports/tissue/benchmarks/` | Early-fusion XGBoost baseline | `models.baseline` |
| `reports/tissue/audit/` | `fold_audit.csv`, `scientific_audit_summary.{json,png}`, fold coverage plot | `evaluation.scientific_audit` |
| `reports/tissue/{explainability,biomarkers,clinical_stress_tests,external_validation}/` | Defined in config, currently empty (outputs are still flat) | |
| `reports/liquid_biopsy/dataset_feasibility/` | `feasibility_summary.csv` for the five plasma cohorts | `data.manifests.inspect_liquid_biopsy` |
| `reports/liquid_biopsy/preprocessing/` | cfRNA QC plots | `preprocessing.cfrna` |
| `reports/liquid_biopsy/benchmarks/` | `gse174302_cfrna_benchmark.csv`, per-task out-of-fold predictions, ROC/PR, Brier and sensitivity plots | `models.cfrna_model` |
| `reports/liquid_biopsy/explainability/` | Plasma biomarker table and plots, per-sample explanations (`gse174302_patient_explanations.json`), calibration curve, uncertainty summary | `integration.cross_pipeline.tissue_plasma_comparison`, `explainability.plasma_explanations` |
| `reports/liquid_biopsy/cfrna/external_validation/gse186587/` | `GSE186587` evaluation: readiness, independence, feature compatibility, frozen model manifest, domain shift, metrics, summary, per-sample predictions | `evaluation.cfrna_external_run` |
| `reports/liquid_biopsy/cfdna/audit/` | cfDNA audit: `gse124600_{data,confounding,biomarker}_audit.json`, `gse124600_validation_metrics.json`, `gse263030_data_audit.json`, `gse263030_5hmc_feasibility.json`, `cfdna_audit_summary.json`, sample table and stable-loci CSVs | `evaluation.cfdna_audit_run` |
| `reports/liquid_biopsy/cfrna/audit/` | `GSE174302` audit: `metadata_audit.json`, `leakage_audit.json`, `feature_confounding_audit.json`, `centre_validation_audit.json`, `cfrna_audit_summary.json`, `sample_metadata.csv`, `stable_features_confounding.csv` | `evaluation.cfrna_audit_run` |
| `reports/liquid_biopsy/external_validation/` | Defined in config, currently empty | |
| `reports/integration/cross_pipeline_validation/` | Tissue-to-plasma gene overlap table, summary JSON and plot | `integration.cross_pipeline.tissue_plasma_comparison` |
| `reports/integration/pathway_analysis/` | Plasma Enrichr results, shared tissue-plasma pathways, `pathway_convergence_summary.json` | `integration.pathways.plasma_enrichment` |
| `reports/integration/biomarker_evidence/` | `cross_compartment_biomarker_evidence.csv` (649 scored genes) and diagnostic plots | `integration.evidence.evidence_builder` |
| `reports/integration/final_validation/` | `gse174302_subgroup_audit.csv`, `gse174302_audit_summary.json` | `evaluation.site_audit` |

`reports/integration/final_validation/` is not listed under `reports:` in `configs/project.yaml`. `site_audit.py` writes there through a hard-coded path.

## Files the portal reads

All paths are relative to the repository root and are read as-is, with no `find_report` fallback.

**Tissue tabs** (flat `reports/`):

* Performance: `tabular_benchmark_summary.csv`, `multimodal_pytorch_summary.json`, `multimodal_pytorch_folds.csv`
* External validation: `external_validation_gse*.csv` and the matching `external_validation_*` and `gse193535_*` PNGs
* Stress test & audit: `clinical_stress_test.csv`, `fold_audit.csv`, `clinical_stress_test_*.png`, `scientific_audit_*.png`
* Sample explanation: `shap_patient_examples.json`
* Biomarkers: `shap_biomarker_rankings.csv`, `cpg_to_gene_mapping.csv`, `shap_*.png`
* Pathways: `gseapy_pathways.csv`, `gseapy_*.png`

**Liquid Biopsy (cfRNA) tab** (`oncoomics.liquid_biopsy_ui`):

* `reports/liquid_biopsy/benchmarks/gse174302_cfrna_benchmark.csv` and `gse174302_cfrna_roc_pr_curves.png`
* `reports/liquid_biopsy/explainability/gse174302_patient_explanations.json`, `gse174302_uncertainty_summary.csv`, `gse174302_plasma_mrna_biomarkers.csv`, `gse174302_calibration_curve.png`

**Tissue–Plasma Integration tab**:

* `reports/integration/biomarker_evidence/cross_compartment_biomarker_evidence.csv` and the tier and top-20 PNGs
* `reports/integration/cross_pipeline_validation/tissue_plasma_overlap_summary.json`
* `reports/integration/pathway_analysis/pathway_convergence_summary.json`, `gse174302_plasma_pathways.csv`

Moving a file listed here breaks the matching tab.

## Research report

[`final_report.md`](final_report.md) summarizes the liquid-biopsy, integration and audit work with its numbers and artifact index.
