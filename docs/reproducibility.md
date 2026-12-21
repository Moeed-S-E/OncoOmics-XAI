# Reproducibility and audit

The portal reads existing reports and does not retrain models, reselect
features, or create replacement metrics. It does not generate or rewrite audit
reports when the app starts or when a user changes tabs. To create a current
audit explicitly, run this command from the repository root:

```bash
uv run python -m oncoomics.portal.audit
```

The command writes JSON reports under `reports/final_audit/`. The portal's
Reproducibility page displays the status and UTC generation timestamp from
those reports; it displays the last generated audit and does not refresh it.

## Status semantics

Checks use `passed`, `failed`, `warning`, `not_run`, and `not_applicable`.
Aggregation precedence is `failed` > `warning` > `not_run` > `passed` >
`not_applicable`. An empty set of checks is `not_run`. `not_applicable` is not
a failure. A check without supporting evidence cannot be reported as passed;
it is treated as `not_run`. The final failure, warning, verified-check and
not-run lists are derived from those results.

Required JSON and CSV reports are parsed and checked for expected structures
and fields. Referenced artifacts are checked for existence, and recorded
SHA-256 values are compared with current files. Dependency checks verify both
installation and declared version constraints. A Git commit and working-tree
state are recorded explicitly.

## Manifest contents and limits

`reproducibility_audit.json` separates:

- `deterministic_provenance`: Git commit and working-tree state, Python
  version, installed dependency versions, configuration hashes, dataset
  accessions, discovered random seeds, available serialized model artifacts
  and hashes, preprocessing artifact references and checksums, and report
  references and checksums.
- `execution_metadata`: audit-generation timestamp, Python executable, and
  platform details.

Model artifact paths are discovered from the repository. No serialized model
artifacts are currently available; the manifest marks them `unavailable` and
does not invent a path. No raw sample identifiers are included in the
manifest. The recorded Git commit is `HEAD`; when the working tree is dirty,
the commit alone does not identify all source changes.

The current final audit is `warning` with zero failed checks. It reports:

- **Warnings:** the empty historical CSV cannot be scanned; the working tree
  has uncommitted changes; no serialized model artifact is available.
- **Not run:** scanning that empty CSV, raw-data download/alignment,
  preprocessing, feature selection, model evaluation, explainability runs,
  and biomarker-evidence recomputation.
- **Verified:** structured artifact schemas, installed dependencies,
  provenance paths/checksums, and the known-identifier scan of parseable
  structured reports.
- **Not applicable:** model training was not part of this remediation.

Historical metrics are not a claim that the full analysis was reproduced in
this audit. The workflow does not download raw data or rerun preprocessing,
training, or analysis. No independent clinical validation or independent
plasma validation is claimed. Centre and donor confounding and blocked
datasets remain scientific limitations.

## Identifier scan and pseudonymization

The privacy audit parses every JSON and CSV beneath `reports/`, including
sample-level outputs. It checks known forms of TCGA participant/sample
barcodes, GEO GSM accessions, BioSample SAMN accessions, SRA SRR accessions,
and project-specific `CRC-<digits>`, `NC-<digits>`, and `STAD-<digits>` sample
keys. Only exact recognized identifiers are replaced; dataset accession
names and scientific values are preserved.

All 13 historical structured reports identified by the earlier audit were
pseudonymized. The same deterministic, versioned pseudonym is applied to an
identical identifier in every report, preserving joins and group membership.
The redaction covers:

- tissue out-of-fold predictions and sample-alignment audit;
- GSE124600 sample table;
- GSE174302 metadata and sample metadata;
- all listed GSE186587 independence, prediction, overlap, and sample metadata
  reports;
- GSE186607 donor-modality, feasibility, and sample-matching reports; and
- the plasma cohort-alignment audit.

The current scan found **zero known identifiers in 129 parseable JSON/CSV
reports**, including portal-facing artifacts. One empty CSV has no columns or
rows and cannot be parsed; its identifier check is `not_run`, not passed.
Detailed file-level findings are in
`reports/final_audit/portal_data_validation.json`.

The scan does not OCR binary plots, inspect raw/intermediate files under
`data/`, or inspect Git history. The known patient-level plasma driver plot is
regenerated from redacted source data, but binary images are not text-scanned.
Pseudonyms support deterministic cross-report matching; they are not a claim
of irreversible anonymization.

See [`portal_guide.md`](portal_guide.md) for portal behavior and
[`phase_reports/phase_07_portal_reproducibility.md`](phase_reports/phase_07_portal_reproducibility.md)
for the full remediation, test results, and remaining limitations.
