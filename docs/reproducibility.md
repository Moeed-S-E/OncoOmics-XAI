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
state are recorded explicitly. The recorded block also holds the branch, the list
of dirty paths (the audit output directory itself is excluded and that
exclusion is recorded) and `reproducible_from_clean_checkout`, which is `true`
only when the tree is clean. A dirty tree is reported as `warning` and is never
described as a clean checkout. To produce a clean-checkout audit, commit or
stash all changes, run the audit command, and review the regenerated reports.
Committing the regenerated reports changes only `reports/final_audit/`, which
the dirty check ignores, so the recorded commit stays the code commit.

## Manifest contents and limits

`reproducibility_audit.json` separates:

- `deterministic_provenance`: Git commit, branch, working-tree state and
  dirty paths, installed dependency versions, configuration hashes, dataset
  accessions, discovered random seeds, available serialized model artifacts
  and hashes, preprocessing artifact references and checksums, and report
  references and checksums.
- `execution_metadata`: audit-generation timestamp, Python version, Python
  executable, and platform details.

Model artifact paths are discovered from the repository. No serialized model
artifacts are currently available; the manifest marks them `unavailable` and
does not invent a path. No raw sample identifiers are included in the
manifest. The recorded Git commit is `HEAD`; when the working tree is dirty,
the commit alone does not identify all source changes.

The audit is `warning` with zero failed checks. Whether the Git check is
`passed` or `warning` depends on the tree it was generated from, and the
recorded `git` block in `final_project_status.json` is authoritative. Reports
generated while the cleanup was uncommitted record `dirty`, are not
clean-checkout provenance, and show 3 warnings. Reports regenerated from the
committed checkout show a clean tree and 2 warnings. A clean result is
claimed only after that regeneration has been run and the JSON verified. It
reports:

- **Warnings:** the working tree is dirty (only when generated from a dirty
  tree); no serialized model artifact is available; documentation and source text cite public
  cohort identifiers (9 files, see below).
- **Not run:** raw-data download/alignment, preprocessing, feature selection,
  model evaluation, explainability runs, and biomarker-evidence recomputation.
- **Verified:** structured artifact schemas, installed dependencies,
  provenance paths/checksums, the known-identifier scan of structured reports,
  and the empty-artifact check.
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

The scan assigns each file one of four states: `passed` (parsed, no known
identifier), `empty` (no content), `not_scanned` (could not be parsed; reported
as `not_run`, never clean) and `failed` (identifier in a portal-facing file).
The current scan covers 129 JSON/CSV reports: 128 `passed`, 1 `empty`, 0
`not_scanned`, 0 `failed`.

The one empty file is `reports/integration/pathway_analysis/tissue_plasma_shared_pathways.csv`
(1 byte, a newline). `plasma_enrichment.py` writes `pd.DataFrame().to_csv()`
when no pathway is significant in both compartments, and
`pathway_convergence_summary.json` records `shared_sig_pathways_count = 0`.
The scanner accepts an empty file as an expected result only when such a
registered summary confirms it (`EXPECTED_EMPTY_ARTIFACTS` in
`portal/privacy.py`). An unregistered or unconfirmed empty file is a `warning`,
and an empty portal-facing file is `failed`. Nothing in it can hold an
identifier, but the audit says `empty`, not "clean parse".

A separate text scan covers `docs/`, `README.md`, `app.py`, and portal source.
It reports counts per file and never echoes the matched strings. It currently
finds known public identifiers in 9 files (for example two donor keys in
`README.md` and `docs/cfrna_audit.md`, GEO accessions in
`docs/gse83353_feasibility.md`, TCGA barcodes in `docs/tissue_audit.md`).
Those files are documentation, not portal output, and are left unredacted
pending your decision. Raw data under `data/` may legitimately contain
identifiers, is git-ignored, and is not scanned or copied to portal outputs.

The scan does not OCR binary plots, inspect raw/intermediate files under
`data/`, or inspect Git history. The known patient-level plasma driver plot is
regenerated from redacted source data, but binary images are not text-scanned.
Pseudonyms support deterministic cross-report matching; they are not a claim
of irreversible anonymization.

See [`portal_guide.md`](portal_guide.md) for portal behavior and
[`phase_reports/phase_07_portal_reproducibility.md`](phase_reports/phase_07_portal_reproducibility.md)
for the full remediation, test results, and remaining limitations.
