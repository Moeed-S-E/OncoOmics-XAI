# Phase 07 Portal Privacy, Audit Integrity and Reproducibility

## Summary

Targeted remediation was completed on branch
`remediation/phase-07-privacy-audit`, based on commit
`9954a3af899a4eb6be5bf06bbf0124cd1e95cb6e`. The portal remains a
report-exploration interface. This work did not retrain models, reselect
features, change model metrics, remove historical reports, or claim
independent clinical validation.

## Privacy remediation

The report privacy audit parsed **129 JSON and CSV files** recursively under
`reports/`. It inspected structured keys and values using patterns for:

- TCGA participant/sample barcode forms (`TCGA-XX-XXXX`, with optional
  sample/vial/portion suffixes);
- GEO sample accessions (`GSM` plus at least five digits);
- BioSample accessions (`SAMN` plus at least five digits);
- SRA accessions (`SRR` plus at least five digits);
- project sample keys `CRC-`, `NC-`, and `STAD-` followed by at least six
  digits.

No known identifier remains in the designated presentation JSON/CSV files:

- `reports/shap_patient_examples.json`
- `reports/liquid_biopsy/explainability/gse174302_patient_explanations.json`
- `reports/liquid_biopsy/explainability/gse174302_uncertainty_summary.csv`

Their sample labels are stable redactions. The tissue true labels,
probabilities, baseline values, selected features and SHAP contributions were
preserved. The plasma patient explanation, predictions, uncertainty values and
gene contributions were preserved. The known patient-level plasma driver plot
was regenerated from the redacted explanation data; future plot generation
uses the redacted labels as well. The Streamlit sample selector reads these
same redacted keys rather than exposing source identifiers.

The scan also found **13 historical structured reports outside the portal
presentation set** with values matching the identifier patterns:

- `reports/liquid_biopsy/cfdna/audit/gse124600_sample_table.csv`
- `reports/liquid_biopsy/cfrna/audit/metadata_audit.json`
- `reports/liquid_biopsy/cfrna/audit/sample_metadata.csv`
- `reports/liquid_biopsy/cfrna/external_validation/gse186587/cohort_independence_audit.json`
- `reports/liquid_biopsy/cfrna/external_validation/gse186587/external_predictions.csv`
- `reports/liquid_biopsy/cfrna/external_validation/gse186587/overlap_by_sample.csv`
- `reports/liquid_biopsy/cfrna/external_validation/gse186587/sample_metadata.csv`
- `reports/liquid_biopsy/gse186607/gse186607_donor_modality_matrix.csv`
- `reports/liquid_biopsy/gse186607/gse186607_feasibility_summary.json`
- `reports/liquid_biopsy/gse186607/gse186607_sample_matching.csv`
- `reports/liquid_biopsy/multiomics/cohort_alignment_audit.json`
- `reports/tissue/audit/oof_predictions.csv`
- `reports/tissue/audit/sample_alignment_audit.json`

These are retained historical audit and analysis artifacts, not the
presentation files listed above. They were not rewritten; the audit records
them as a warning rather than suggesting that all distributed reports are
identifier-free. `reports/integration/pathway_analysis/tissue_plasma_shared_pathways.csv`
is empty and could not be parsed, so its identifier scan is recorded as
`not_run`.

The scan does not inspect raw/intermediate files under `data/`, OCR images, or
inspect Git history. Binary plots are not text-scanned. The known patient-level
plasma driver plot was regenerated, but the absence of OCR is a broader
limitation. See `reports/final_audit/portal_data_validation.json` for the
machine-readable scan details and exclusions.

## Audit integrity

The final audit checks actual installed distributions against declared runtime
dependencies, validates required report JSON/CSV shapes and fields, checks
referenced artifacts, and verifies SHA-256 checksums against current files.
Git commit resolution and working-tree state are recorded explicitly. Failed
checks produce `remaining_failures`; warning and unavailable checks remain
separately visible with explicit statuses.

The generated final status is **warning**, with **zero failed checks**. The
warnings are:

1. Thirteen historical structured reports retain known identifiers outside
   the portal presentation set.
2. The current working tree is uncommitted; the recorded commit is the last
   committed `HEAD`, not a snapshot of these uncommitted changes.
3. No serialized model artifact was found in the repository search locations.

The empty historical CSV identifier scan is reported as `not_run`, not as a
pass. No model artifact path is invented. The prediction interface remains
omitted because no verified serializable model and complete preprocessing
contract are available.

## Reproducibility

`reports/final_audit/reproducibility_audit.json` separates deterministic
provenance from execution metadata. It records the current commit and
working-tree state, Python version, dependency versions, configuration
hashes, dataset accessions, discovered random seeds, available model artifact
paths and SHA-256 hashes, selected preprocessing artifact references and
checksums, and report references with checksums. The execution-specific
section records the generation timestamp, executable and platform.

No raw patient identifiers are included in the manifest. The audit references
existing reports and artifacts; it does not rerun raw-data downloads,
preprocessing, training, or analysis. Provenance therefore does not establish
independent reproduction or clinical validity.

## Test results

The complete suite was run in the project `uv` environment:

```text
uv run pytest
229 passed
```

The Streamlit `AppTest` smoke test rendered all seven tabs without exceptions.
Streamlit emitted non-fatal deprecation and dataframe conversion warnings; no
environment-related test failures occurred. Portal/privacy tests cover
identifier detection and redaction preservation, missing and malformed
artifacts, installed dependency checks, actual model-file discovery and
hashing, checksum mismatches, failed-check propagation, missing Git metadata,
portal report loading, and unchanged historical metric artifacts.

## Limitations and intentionally omitted functionality

- No model retraining, feature selection, metric changes, or scientific
  conclusion changes were made.
- No prediction interface, arbitrary patient-data upload, or clinical
  decision-support flow was added.
- No independent clinical validation is claimed.
- Historical sample-level reports outside the presentation scope still match
  known identifier patterns and remain a distribution limitation.
- Raw/intermediate data, binary images and Git history are outside the
  structured privacy scan; the empty CSV could not be scanned.
- Existing cohort limitations remain: GSE174302 is centre-confounded,
  GSE124600 is technically confounded and not patient-independent, and
  GSE263030 remains blocked on unavailable labels.

## Git and review

Branch: `remediation/phase-07-privacy-audit`

The work is uncommitted on that branch. No merge, push, tag, or commit was
performed.

Recommended commit message:

```text
fix: redact portal sample IDs and make audits evidence-driven
```
