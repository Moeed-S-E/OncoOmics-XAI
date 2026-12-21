# Phase 07 Final Remediation — Distributed Artifact Privacy and Audit Reliability

## Scope and branch

> **Post-merge note (2026-12-21).** This remediation was merged into `main`
> as `045ff08` (fast-forward). The statements below describe the state at
> remediation time. Where later verification changed a claim, see
> [`phase_07_post_merge_cleanup.md`](phase_07_post_merge_cleanup.md). In
> particular, the "empty CSV is `not_run`" result is superseded: it is now
> classified `empty` and confirmed against its summary, and `v0.9.0-phase-07`
> predates this remediation.

This final remediation was developed on branch
`remediation/phase-07-distributed-privacy`, based on commit
`e29e10aa1fa8376f00088841b19fcff0afe95051`. No models were retrained,
features reselected, metrics changed, reports removed, or clinical claims
added. The portal remains report-only.

## Distributed structured-report privacy

The scanner considered **129 JSON/CSV paths** recursively under `reports/`;
128 were parsed and identifier-scanned. It inspected structured JSON keys and
values and CSV headers and cells for exact known forms of:

- TCGA participant/sample barcodes;
- GEO `GSM` sample accessions;
- BioSample `SAMN` accessions;
- SRA `SRR` accessions; and
- project-specific `CRC-<digits>`, `NC-<digits>`, and `STAD-<digits>` keys.

All **13 previously identified historical reports** were pseudonymized:

- `reports/tissue/audit/oof_predictions.csv`
- `reports/tissue/audit/sample_alignment_audit.json`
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

Identifiers are replaced only when they match a known pattern. Deterministic
SHA-256-derived pseudonyms use a versioned namespace; the same identifier
therefore receives the same pseudonym in related files. Dataset accessions
such as `GSE186587` and non-identifier scientific content were preserved.
The redaction tests compare each report with the `HEAD` version after applying
only those exact substitutions. Row counts, column names, labels, predictions,
probabilities, fold assignments, metrics, and JSON aggregates are unchanged.
The previous tissue and plasma presentation artifacts retain their own stable
redacted labels and unchanged scientific values.

The resulting scan reports **zero known identifiers** in parseable structured
reports, including portal-facing outputs. One historical file,
`reports/integration/pathway_analysis/tissue_plasma_shared_pathways.csv`, is
empty and could not be parsed at that time; its identifier check was `not_run`,
not passed. (Superseded: it is now `empty`, confirmed by
`pathway_convergence_summary.json`.)
Original raw/intermediate files under `data/` were not rewritten and are
excluded from version control by `.gitignore`. Binary reports are not OCR
scanned, and Git history is not inspected. The known patient-level plasma
driver plot is regenerated from redacted source data.

The machine-readable privacy report is
`reports/final_audit/portal_data_validation.json`. It records the scan
coverage, the 13-report redaction scope, known patterns, exclusions, and
file-level status.

## Audit status and evidence

Audit status precedence is `failed` > `warning` > `not_run` > `passed` >
`not_applicable`. Empty check sets and checks without evidence are not treated
as passed. `not_applicable` is not a failure. The generated audit records
checks in distinct verified, warning, not-run, and not-applicable lists.

The final status at remediation time was **warning** (historical; the
cleanup report has the current figures):

- **Verified: 39 checks.** Required artifact schemas and fields, actual
  dependency versions, referenced artifact availability, current SHA-256
  values, and structured identifier scans of parseable reports.
- **Warnings: 3.** One empty CSV could not be scanned; the worktree is
  uncommitted; no serialized model artifact is available.
- **Not run: 8.** The empty CSV identifier check, raw-data provenance refresh,
  data alignment, preprocessing, feature selection, evaluation, explainability
  recomputation, and biomarker-evidence recomputation.
- **Not applicable: 1.** Model training was outside this remediation.
- **Failed: 0.** No required artifact, dependency, or provenance check failed.

The model-artifact manifest reports `unavailable` and invents no artifact
paths. It records Git commit and worktree state, Python and dependency
versions, configuration hashes, dataset accessions, discovered random seeds,
available model hashes, preprocessing/report references and checksums, and
execution timestamp in separate deterministic and execution-specific
sections. It contains no raw sample identifiers.

The audit command is explicit:

```bash
uv run python -m oncoomics.portal.audit
```

Streamlit reads the latest audit reports. It does not generate or rewrite
reports on app startup, tab changes, or widget interaction. The
Reproducibility page displays the stored audit status and generation
timestamp.

## Scientific and functional limits

No prediction interface, new dataset, or clinical decision-support workflow
was added. No independent clinical validation or independent plasma
validation is claimed. Historical analyses were not rerun. GSE174302 remains
centre-confounded; GSE124600 remains technically confounded and not
patient-independent; GSE263030 remains blocked on unavailable labels.
Pseudonymization is not a claim of irreversible anonymization.

## Tests

The complete suite was run in the locked project environment:

```text
uv run pytest
239 passed in 28.61s
```

Regression coverage includes all structured report scans, zero recognized
identifiers in distributed structured reports, cross-file pseudonym
consistency, scientific-value preservation, all audit status-precedence
combinations, passed-check evidence enforcement, portal loading without audit
regeneration, seven-tab Streamlit rendering, and byte-identical historical
metric files. No environment-related failures prevented execution.

## Review state

At remediation time the worktree was uncommitted. It was later committed as
`045ff08` and merged into `main`. The 239-test result above is historical
reported evidence. It was independently re-run during the post-merge cleanup
and reproduced (239 passed on `045ff08`). See the cleanup report.

## Release readiness (post-merge assessment)

Phase 07 is **implemented, audited and tested**. It is not externally
validated and makes no clinical claim. Release readiness is
`READY_WITH_WARNINGS`; the reasons, remaining warnings and tag problems are in
[`phase_07_post_merge_cleanup.md`](phase_07_post_merge_cleanup.md).
