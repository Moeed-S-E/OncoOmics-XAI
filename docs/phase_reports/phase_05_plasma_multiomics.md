# Phase 05: Plasma multiomics integration and cross-modality evidence

* Branch: `phase-05/plasma-multiomics`
* Base: `5d79183` (`v0.6.0-phase-04`)
* Scope: evidence integration only; no patient-level fusion and no historical model changes

## Checkpoint

Phase 04 was verified present on `main` at `5d79183` with annotated tag `v0.6.0-phase-04`. GSE124600 remains `internally_evaluated`; GSE263030 remains `blocked`.

## Implemented

The Phase 05 package now separates dataset registry/status, donor alignment, feature mapping, evidence aggregation and fusion eligibility:

- `src/oncoomics/integration/plasma_multiomics/`
- `src/oncoomics/evaluation/multiomics_run.py`
- `tests/test_plasma_multiomics.py`

The report generator wrote all required machine-readable reports under `reports/liquid_biopsy/multiomics/`.

## Findings

### Dataset readiness

GSE186587 is ready for evidence integration after Phase 03; GSE186575 and GSE186573 are evidence-only; GSE174302 and GSE124600 are evidence-only due to centre/donor limitations; GSE263030 is blocked. GSE186595, GSE211831 and GSE218999 remain deferred.

### Donor alignment

GSE186587, GSE186575 and GSE186573 share GSE186607 depositor keys. The pairwise audits find 85 cfRNA-MeDIP keys, 79 cfRNA-cfWGS keys and 85 MeDIP-cfWGS keys. Three-way non-pooled data contain 26 CRC and 6 NC individuals.

No GSE174302 overlap was found for the previously noted tissue-only identifiers. GSE124600 has no reliable donor identifier.

### Biological evidence

All 58,288 MeDIP promoter rows and 58,288 cfWGS gene rows mapped directly to Ensembl-derived entity IDs. The descriptive MeDIP and cfWGS CRC-versus-NC tests found zero genes with BH q < 0.05. GSE186587 per-gene statistics were unavailable, GSE263030 mapping was blocked, and GSE124600 evidence remained the Phase 04 stable-locus audit rather than a new biomarker result.

### Fusion

Three-way fusion is ineligible: only 6 matched non-pooled NC individuals are available, below the 20-per-class feasibility floor. Two-way cfRNA-MeDIP is ineligible for the same reason. The correct output is cohort-level evidence integration, not patient-level fusion.

## Scientific limits

- GSE186607 evidence uses a single PKU1H centre and shared donors.
- Pooled NC samples are not individual donors.
- cfMeDIP enrichment is not a quantitative 5mC fraction.
- cfWGS depth is not a segmented CNV call.
- GSE174302 and GSE186587 have centre confounding and/or missing patient-level validation.
- GSE124600 remains sample-level and technical-confounded.
- GSE263030 has no public verified labels.

## Tests

The focused Phase 05 suite covers modality separation, registry guarding, donor alignment, duplicate detection, mapping, evidence disagreement, confidence preservation, fusion eligibility and patient-grouped splitting.
