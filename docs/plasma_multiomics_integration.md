# Plasma multiomics integration

## Scope

Phase 05 adds evidence-level integration for plasma datasets. It preserves every assay's preprocessing and feature units and does not concatenate raw matrices or infer patient matches from sample titles.

## Dataset statuses

| Dataset | Modality | Scientific status | Integration readiness |
| :--- | :--- | :--- | :--- |
| GSE186587 | Plasma cfRNA | `internally_evaluated` | `ready_for_evidence_integration` |
| GSE186575 | Plasma cfMeDIP-seq | `implemented` | `evidence_only` |
| GSE186573 | Plasma cfWGS-CNV | `implemented` | `evidence_only` |
| GSE174302 | Plasma cfRNA | `internally_evaluated` | `evidence_only` |
| GSE124600 | Plasma MCTA-Seq 5mC | `internally_evaluated` | `evidence_only` |
| GSE263030 | Plasma 5hmC-Seal | `blocked` | `blocked` |
| GSE186595 | Plasma miRNA | `deferred` | `deferred` |
| GSE211831 | Tissue RNA | `deferred` | `deferred` |
| GSE218999 | PBMC RNA | `deferred` | `deferred` |

## Modality separation

- MeDIP-seq is antibody-based DNA enrichment. CPM is not a methylation fraction and is not comparable with MCTA-Seq or 5hmC-Seal.
- cfWGS gene-body CPM and masked relative depth are coverage proxies, not segmented or called CNVs.
- MCTA-Seq 5mC remains internally evaluated only and must not be interpreted as disease-specific methylation.
- 5hmC-Seal has no verified outcome labels and is blocked.

## Donor and cohort alignment

GSE186587, GSE186575 and GSE186573 are subseries of GSE186607 and share depositor keys. The audit confirms 26 CRC and 6 non-pooled NC individuals across all three. Pooled NC samples are excluded from patient-level fusion.

The key `CRC-2384058` and `CRC-2399129` overlap belongs to GSE211831 tissue RNA, not GSE186587. No overlap was found between GSE174302 and GSE186607 plasma subseries. GSE124600 has no reliable donor mapping.

## Evidence integration

Evidence is mapped to versioned Ensembl identifiers and gene symbols only where defensible. Mapping, sample size, statistical support, cohort independence and technical confounding remain separate confidence components. Sign agreement is descriptive because these assays measure different quantities.

The generated MeDIP and cfWGS differential tests found no gene with BH q < 0.05 in the descriptive CRC-versus-NC analysis. This is reported as no detected evidence, not absence of biological effect.

## Fusion

Matched-donor fusion is not eligible. Three-way matched counts are 26 CRC and 6 NC; the two-way cfRNA-MeDIP count is also insufficient at 6 NC. Pooled controls and the quality constraints do not support patient-level cross-validation.

The implementation therefore provides cohort-level evidence integration and fusion feasibility utilities. It does not train or report a fused biomarker.

## Machine-readable outputs

The reports are written by `oncoomics.evaluation.multiomics_run` to `reports/liquid_biopsy/multiomics/`:

- `dataset_inventory.json`
- `cohort_alignment_audit.json`
- `modality_pipeline_audit.json`
- `biological_evidence_mapping.json`
- `cross_modality_evidence_report.json`
- `fusion_feasibility_audit.json`
- `multiomics_integration_summary.json`
