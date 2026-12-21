# Biomarker intelligence

## Purpose

Phase 06 creates a traceable research evidence layer for existing tissue and plasma analyses. It separates:

- predictive features,
- statistical associations,
- candidate biomarker observations,
- independent replication,
- and clinically validated biomarkers.

The framework does not assign clinical validity.

## Evidence sources

The package reads only verified historical artifacts:

- tissue OOF SHAP rankings,
- GSE174302 plasma mRNA stability and differential reports,
- GSE124600 stable MCTA-Seq loci,
- existing cross-compartment evidence,
- existing tissue and plasma pathway reports,
- existing GSE174302 patient-explanation output.

GSE263030 remains blocked. GSE186587 has no saved per-gene discovery result in the required evidence format. GSE186575 and GSE186573 have no BH-FDR significant genes in their Phase 05 descriptive results and are not converted into candidate findings.

## Candidate status

Every observation retains the original feature identifier and dataset provenance. Candidate status is never inferred from SHAP importance or a visual rank alone.

Known high-confounding observations are categorized as `confounded`; GSE174302 plasma candidates retain the centre-confounding limitation and GSE124600 loci remain confounded by detected-locus count. Tissue SHAP rows are predictive features until separate statistical association evidence exists.

## Ranking

The ranking report uses explicit categories:

- strong research evidence,
- moderate research evidence,
- preliminary evidence,
- insufficient evidence,
- confounded or unreliable evidence.

No numerical biomarker-confidence score or clinical probability is generated. Independent replication is initially false for all observations because the existing sources do not establish independent cohort/donor replication.

## Patient explanations

Patient-level output is a research preview for GSE174302. It reports model behaviour, outcome uncertainty and model contributions, but not diagnosis, mechanism or treatment. Sample identifiers are not included in Phase 06 reports. Out-of-distribution assessment is explicitly unavailable unless an artifact provides it.

## Reports

Generated files are under `reports/biomarker_intelligence/`.
