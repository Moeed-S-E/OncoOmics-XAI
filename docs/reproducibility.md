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
described as a clean checkout.

### Two-commit provenance model

An audit report cannot name the commit that contains it, so provenance uses two
commits. The `git` block records:

- `source_commit`: the commit the audit ran on, which holds the code and
  documentation.
- `source_working_tree_clean`: `true` only if `git status` was empty (apart from
  `reports/final_audit/`), `false` if dirty, `null` if it could not be checked.
- `audit_artifacts_generated_after_source_commit`: always `true`.
- `audit_artifacts_committed` and `audit_artifact_commit`: always `false` and
  `null` at generation time, because the reports do not yet exist in any commit.
  Find the later commit with `git log -1 --format=%H -- reports/final_audit`.

Procedure: (1) commit code and documentation; (2) confirm `git status --short`
is empty; (3) run `uv run python -m oncoomics.portal.audit`; (4) check that the
JSON shows the expected `source_commit` and `source_working_tree_clean: true`;
(5) commit `reports/final_audit/` separately. The reports committed in step 5
still name the step 1 commit as their source. A report generated with
`source_working_tree_clean: false` is not clean-checkout provenance.

### Inventory classifications

`repository_inventory.json` separates `automatically_verified` from
`manually_assessed`. The first holds results of checks the audit ran (referenced
source, test and document paths exist; zero-byte placeholder modules; installed
dependency versions). The second holds judgements that code cannot establish
(implemented, internally evaluated, blocked, deferred, not externally
validated). Each carries `status: manually_assessed` and its source document, and
none is ever reported as `passed`. The audit does not run pytest, so
`test execution` is `not_run` in the audit. Executed test results are recorded in
the phase report.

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

The `git` block in `final_project_status.json` is authoritative for what a
report was generated from. The reports first committed in `fc385db` were
generated from `045ff08` with 8 uncommitted paths, are `warning` with zero
failed checks, and are **not** clean-checkout provenance. They predate the
inventory split above. A later regenerated set is identified only by its own
`git` block (`source_commit`, `source_working_tree_clean`); the cleanup report's
"Final provenance record" states which set is current. A
clean-tree run is expected to show 2 warnings in place of 3 (below), and a
`test execution` `not_run` entry. It reports:

- **Warnings:** the working tree is dirty (only when generated from a dirty
  tree); no serialized model artifact is available; documentation and source text cite public
  cohort identifiers (16 files in the current scan, see below).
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
A live scan of the working tree (code state after the final correction round) covers 129 JSON/CSV
reports, the same 129 found on disk: 128 `passed`, 1 `empty`, 0 `not_scanned`,
0 `failed`, 0 portal-facing identifiers.

The one empty file is `reports/integration/pathway_analysis/tissue_plasma_shared_pathways.csv`
(1 byte, a newline). `plasma_enrichment.py` writes `pd.DataFrame().to_csv()`
when no pathway is significant in both compartments, and
`pathway_convergence_summary.json` records `shared_sig_pathways_count = 0`.
The scanner accepts an empty file as an expected result only when such a
registered summary confirms it (`EXPECTED_EMPTY_ARTIFACTS` in
`portal/privacy.py`). An unregistered or unconfirmed empty file is a `warning`,
and an empty portal-facing file is `failed`. Nothing in it can hold an
identifier, but the audit says `empty`, not "clean parse".

A separate text scan covers `docs/`, `README.md`, `app.py`, and all of `src/`
(161 text files). It reports counts per file and never echoes the matched
strings. It finds known identifier patterns in 16 files: 9 documentation files
(`README.md` and `docs/` files citing donor keys, GEO accessions or TCGA
barcodes) and 7 source files under `src/oncoomics/evaluation/` and
`pipelines/liquid_biopsy/`. An earlier cleanup report said 9 files; that scan
was limited to documentation and portal source, and widening it to `src/`
added the 7 source files. These files are not portal output and are left
unredacted. Whether to redact them is an open decision. Raw data under `data/` may legitimately contain
identifiers, is git-ignored, and is not scanned or copied to portal outputs.

The scan does not OCR binary plots, inspect raw/intermediate files under
`data/`, or inspect Git history. The known patient-level plasma driver plot is
regenerated from redacted source data, but binary images are not text-scanned.
Pseudonyms support deterministic cross-report matching; they are not a claim
of irreversible anonymization.

See [`portal_guide.md`](portal_guide.md) for portal behavior and
[`phase_reports/phase_07_portal_reproducibility.md`](phase_reports/phase_07_portal_reproducibility.md)
for the full remediation, test results, and remaining limitations.
