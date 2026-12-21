# Documentation

| File | Content |
| :--- | :--- |
| [`architecture.md`](architecture.md) | Package layout, configuration, path handling, design rules |
| [`portal_guide.md`](portal_guide.md) | Streamlit portal startup and report-exploration scope |
| [`reproducibility.md`](reproducibility.md) | Reproducibility manifest and audit workflow |
| [`limitations.md`](limitations.md) | Clinical and scientific limitations |
| [`pipelines.md`](pipelines.md) | Ordered commands for every workflow, with inputs and outputs |
| [`reports.md`](reports.md) | Report directory layout and which files the portal reads |
| [`final_report.md`](final_report.md) | Research report: liquid-biopsy benchmark, tissue-plasma integration, evidence scoring, subgroup audit |
| [`status.md`](status.md) | Single source of truth for dataset and module status, status vocabulary, known issues, reproducibility |
| [`dataset_registry.md`](dataset_registry.md) | Every dataset, its modality, location and use |
| [`tissue_audit.md`](tissue_audit.md) | Tissue engine scientific audit (Phase 01) and the earlier Phase 1 audit |
| [`phase_reports/`](phase_reports/) | Formal per-phase reports (Phase 00, Phase 01) |
| [`cfrna_audit.md`](cfrna_audit.md) | `GSE174302` confounding and validation audit (Phase 02); corrects the earlier [`cfrna_confounding_audit.md`](cfrna_confounding_audit.md) |
| [`cfrna_external_validation.md`](cfrna_external_validation.md) | Frozen-model evaluation of the `GSE174302` cfRNA pipeline on `GSE186587` (Phase 03) |
| [`cfdna_methylation_audit.md`](cfdna_methylation_audit.md) | cfDNA methylation audit: `GSE124600` 5mC (reproduction, technical confounding, loci) and `GSE263030` 5hmC (label feasibility) (Phase 04) |
| [`migration_audit.md`](migration_audit.md) | Record of the move from flat `src/*.py` scripts to the `oncoomics` package (written before the migration, so it describes the old layout) |

The project root [`README.md`](../README.md) has the results and limitations.

OncoOmics XAI is a research prototype. It is not a clinical diagnostic device.
