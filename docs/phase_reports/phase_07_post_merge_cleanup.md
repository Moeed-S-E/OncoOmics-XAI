# Phase 07 post-merge cleanup

Branch `cleanup/phase-07-post-merge`, created from `main` at
`045ff0879daff68254074a38f382fe0cfdef03c9` (`phase 7 fix`). Not merged into `main` and no tag was created. No model, metric,
label, cohort or dataset was changed. Branch pushes were made by the maintainer,
not by the assistant.

This report separates what was implemented, what is committed, what the audit
reports were generated from, and what is still unverified. Statements are
dated by commit. Where a number comes from an earlier stage it is labelled so.

## Commit timeline

Verified with `git log main..HEAD`, `git show --stat` and a read-only
`git ls-remote origin` at the start of the final round. `main` is `045ff08`.
At that point the branch was 3 commits ahead and 0 behind, and the remote
branch `origin/cleanup/phase-07-post-merge` pointed at the same commit as the
local branch (`7aefbdc`). Later commits are listed under "Final provenance
record" and are `not_verified` until that section is filled.

| Commit | Time (+05:00) | Changes | Audit reports included? |
| :--- | :--- | :--- | :--- |
| `045ff08` (`main`) | before 2026-12-21 | Phase 07 remediation, branch base | Yes, from before the cleanup (recorded commit `e29e10a`, dirty) |
| `fc385db` `Clean up Phase 07 Post Merge` | 19:46:32 | Scanner and audit changes, 8 new tests, docs, this report, `limitations.md` | **Yes.** 5 of 6 `reports/final_audit/*.json`, generated at 19:45 local from `045ff08` with 8 dirty paths and `reproducible_from_clean_checkout: false` |
| `e055807` `Fix contradiction` | 19:51:05 | 4 documentation files | No |
| `7aefbdc` `fix-2:phase_07_post_merge_cleanup` | after 19:51 | Inventory split (`automatically_verified` / `manually_assessed`), two-commit provenance fields, text scan widened to `src/`, 4 new tests, documentation reconciliation | No. The six audit JSONs still reflect the earlier audit implementation |
| `534d20b` source commit of the final round | after `7aefbdc` | `scientific_status` made a structured manual judgement, contract test, this report | No |
| `737ea93` audit-artifact commit | after `534d20b` | Regenerated `reports/final_audit/*.json` only | Yes |

## Status of each step

1. **Implemented:** scanner states, verified-empty handling, git provenance fields, inventory split, widened text scan, tests, documentation.
2. **Committed on the branch:** everything up to `7aefbdc`. The final-round source commit is listed below.
3. **Audit reports in the branch before the final round:** the `fc385db` set, generated once, before that commit existed.
4. **Source commit of those reports:** `045ff08`, with 8 dirty paths. They are not clean-checkout provenance and predate the inventory schema.
5. **Final-round audit reports:** generated only after the source commit exists and the tree is clean. Their source commit and their own commit are recorded below.
6. **Unverified:** anything under "Final provenance record" that reads `not_verified`.

## Repository state at the start

| Item | Previously observed | Verified |
| :--- | :--- | :--- |
| Latest commit on `main` | `045ff08` | `045ff08` |
| Commit in audit JSON | `e29e10a`, dirty | Stale: `e29e10a` is two commits behind `main` |
| Model artifacts | Unavailable | Unavailable. No file with a model suffix under `models/`, `artifacts/`, `reports/`, `data/processed/`, `data/interim/` |
| Merge history | Portal "on separate branch" | `phase-07/portal-reproducibility`, `remediation/phase-07-privacy-audit`, `remediation/phase-07-distributed-privacy` are ancestors of `main`. Linear, no merge commit |

## Findings

1. **Stale audit provenance.** The audit named `e29e10a` because it ran before the final commit.
2. **Empty CSV.** `tissue_plasma_shared_pathways.csv` is 1 byte (a newline). `plasma_enrichment.py` writes an empty `DataFrame` when no pathway is significant in both compartments. `pathway_convergence_summary.json` has `shared_sig_pathways_count = 0`. It is an intentional empty result, not corruption. The generator was not changed, because that would rewrite a historical output. The scanner now classifies it `empty` with `expected_empty_verified: true`.
3. **13 pseudonymized reports.** Verified: all 13 `REDACTED_HISTORICAL_REPORTS` exist and contain zero known identifiers.
4. **Inventory labels were hardcoded.** `repository_inventory()` listed "implemented" and "tested" as fixed strings. Corrected in the final round (below).
5. **Identifiers in text.** See Privacy.
6. **Tags.** See Tags.
7. **Missing limitations** for GSE186587, GSE186575 and model artifacts. Added to `docs/limitations.md` in `fc385db`.

## Changes by commit

**`fc385db`**

| File | Reason |
| :--- | :--- |
| `src/oncoomics/portal/audit.py` | Git metadata records branch, dirty paths, `reproducible_from_clean_checkout`. Python version moved to execution metadata. Empty-artifact and text-scan checks added |
| `src/oncoomics/portal/privacy.py` | Four scan states, `EXPECTED_EMPTY_ARTIFACTS`, `scan_text_tree`, empty portal file fails |
| `tests/test_portal.py` | 8 new tests. Two existing assertions changed on purpose: the empty CSV is no longer "unscannable", and `python_version` is no longer in deterministic provenance |
| `reports/final_audit/*.json` (5) | Regenerated (dirty tree, source `045ff08`) |
| `docs/status.md`, `docs/reproducibility.md`, `docs/limitations.md`, `docs/phase_reports/*` | Merge state, tags, vocabulary, scan semantics, missing limitations |

**`e055807`:** removed the stale "unscannable CSV" wording from `docs/status.md`, marked old Phase 07 statements as historical, replaced the test table with executed commands.

**Final correction round (committed as `7aefbdc`, plus the source commit below)**

| File | Reason |
| :--- | :--- |
| `src/oncoomics/portal/audit.py` | `repository_inventory()` now has `automatically_verified` (path-existence checks, placeholders, dependency versions) and `manually_assessed` (each with `status: manually_assessed` and a source document). `test execution` is `not_run`. Git block gains `source_commit`, `source_working_tree_clean`, `audit_artifacts_generated_after_source_commit`, `audit_artifacts_committed`, `audit_artifact_commit` |
| `src/oncoomics/portal/privacy.py` | Text scan widened from docs and portal source to all of `src/` |
| `tests/test_portal.py` | 4 new tests (inventory separation, missing-path failure, manual documents exist, two-commit fields). One assertion added to an existing test |
| `docs/status.md`, `docs/reproducibility.md`, this report | Reconciled. `limitations.md` and the original Phase 07 report were not changed in this round |

The legacy top-level inventory keys (`blocked`, `deferred`, `placeholders`, `runtime_dependencies`, `missing_runtime_dependencies`, `scientific_status`) were kept. The old `implemented`, `tested`, `internally_evaluated` and `independently_externally_validated` lists were replaced by the `manually_assessed` structure. The conclusions in them are unchanged.

## Audit provenance

* `fc385db` reports: source `045ff08`, branch `cleanup/phase-07-post-merge`, 8 dirty paths, `reproducible_from_clean_checkout: false`, `warning`, 0 failed. Not clean-checkout provenance.
* Final-round reports follow the two-commit model:
  1. Commit source and documentation (the source commit).
  2. Confirm `git status --short` is empty.
  3. Run `uv run python -m oncoomics.portal.audit`. The JSON records `source_commit` (that SHA), `source_working_tree_clean: true`, `audit_artifacts_generated_after_source_commit: true`, `audit_artifacts_committed: false`, `audit_artifact_commit: null`.
  4. Commit `reports/final_audit/` alone. The JSON keeps naming the source commit and cannot name its own commit. Resolve it with `git log -1 --format=%H -- reports/final_audit`.
  5. A documentation-only commit then records both SHAs in this report. It does not change the audited source commit.

## Privacy

Counts below come from a live scan of the working tree in the final round. The committed `portal_data_validation.json` (from `045ff08`) shows the same 128 / 1 / 9 for structured reports and docs.

* Structured reports under `reports/`: 129 JSON/CSV on disk, 129 scanned: 128 `passed`, 1 `empty`, 0 `not_scanned`, 0 `failed`. Portal-facing files: 0 identifiers. Retained identifiers outside the presentation set: 0.
* The empty file is `reports/integration/pathway_analysis/tissue_plasma_shared_pathways.csv`. It is `empty`, not `passed`, and is confirmed by `pathway_convergence_summary.json` (`shared_sig_pathways_count = 0`). A test covers the unconfirmed case (warning) and the unparseable case (`not_scanned`, `not_run`).
* Text scan: 161 files under `docs/`, `README.md`, `app.py` and `src/`, 0 unreadable. **16** contain known identifier patterns. 9 are documentation and 7 are source files in `src/oncoomics/evaluation/` and `pipelines/liquid_biopsy/`.
* Correction: the earlier "9 files" figure came from a scan limited to docs and portal source. The same scan, widened to `src/`, finds 16. Both numbers are correct for their scope.
* The matched values are public cohort sample or donor keys and example TCGA barcodes cited as audit evidence. They are not portal output. They were not redacted, and the decision is open.
* Not scanned: binary plots, Git history, raw data under `data/`.

## Test results

Executed in this session with `uv run --frozen` (locked environment), Python 3.12, no missing dependencies, no network needed. Counts are copied from the output.

| # | Command | Tree | Exit | Result |
| :--- | :--- | :--- | :---: | :--- |
| 1 | `uv run --frozen pytest -q` | `045ff08`, before changes (earlier turn) | 0 | `239 passed in 28.20s` |
| 2 | `uv run --frozen pytest -q` | `e055807` plus then-uncommitted corrections | 0 | `247 passed` (earlier turn, before the final round) |

Rows 1 and 2 are earlier-stage results. The table below is the previous
round, not the final run. The final run is under "Final provenance record".
Results from the previous round (tree `e055807` plus changes later committed as
`7aefbdc`), all in the locked environment:

| # | Command | Exit | Result |
| :--- | :--- | :---: | :--- |
| a | `git diff --check` | 0 | no output |
| b | `python3 -m compileall -q src app.py tests` | 0 | no output |
| c | `uv run --frozen pytest -q -rs` (full suite) | 0 | `251 passed in 23.50s`, no skips listed, 0 failures, 0 collection errors |
| d | `uv run --frozen pytest -q tests/test_portal.py` (portal, audit, privacy) | 0 | `40 passed in 11.04s` |
| e | `... tests/test_portal.py -k "privacy or redaction or scan or empty or unparseable"` | 0 | `8 passed, 32 deselected` |
| f | `... tests/test_portal.py -k "audit or git or inventory or manifest or provenance or artifact or status or readiness"` | 0 | `25 passed, 15 deselected` |
| g | `python3 -m json.tool` on each of the 6 `reports/final_audit/*.json` | 0 | all 6 valid |

The earlier 247 figure was reproduced as 239 (`045ff08`) plus 8 new tests, and
the suite is now 251 after 4 more tests. The 239 in the original Phase 07
report is historical reported evidence, reproduced in row 1. The 251 was
executed in this round. The JSON files in row g are the dirty-tree reports from
`fc385db`, so they are valid but not current.

## Tags

Verified with `git tag -l` and `git rev-parse`. All eight phase tags are ancestors of `main`.

| Tag | Commit |
| :--- | :--- |
| `v0.2.0-phase-00` | `213f16b` |
| `v0.3.0-phase-01` | `af1c712` |
| `v0.4.0-phase-02` | `68d6205` |
| `v0.5.0-phase-03` | `e0bca02` |
| `v0.6.0-phase-04` | `5d79183` |
| `v0.6.0-phase-05` | `6eea49b` |
| `v0.8.0-phase-06` | `bdb6eef` |
| `v0.9.0-phase-07` | `9954a3a` |

* Phase 04 and Phase 05 both use `v0.6.0`. No `v0.7.0` exists.
* `v0.9.0-phase-07` is at `9954a3a`. It excludes `e29e10a` and `045ff08` (privacy and audit remediation) and everything on this branch.
* `pyproject.toml` is `0.1.0`. Legacy tags use another scheme, and `v0.2-tabular-benchmak` has a typo.
* Branch `feat/v2-phase7-portal-reproducibility` (`75417d4`) is not in `main`.

**Correction plan (not executed):** add `v0.7.0-phase-05` at `6eea49b` and retire `v0.6.0-phase-05` only after confirming nobody uses it. For Phase 07, prefer a new tag such as `v0.9.1-phase-07-remediation` on the final merged commit instead of moving a published tag. Align the `pyproject.toml` version. Decide about `75417d4`. No tag was created, moved or deleted.

## Scientific integrity

The branch changes, relative to `main`, are limited to `src/oncoomics/portal/`, `tests/test_portal.py`, `docs/` and `reports/final_audit/`. No metric, label, SHAP value, cohort definition, model or historical report was edited. GSE174302 (centre-confounded), GSE124600 (technical confounding, no donor independence), GSE263030 (blocked), GSE186587 (not independent validation) and GSE186575 (MeDIP-seq, not MCTA-Seq) limitations are preserved. No model artifacts exist, so the prediction interface stays disabled. SHAP is not causal evidence.

## Remaining warnings

* Clean-checkout provenance exists only if the "Final provenance record" says so. The `fc385db` reports come from a dirty tree at `045ff08`.
* No serialized model artifacts. Prediction interface stays disabled.
* 16 files (9 docs, 7 source) cite public identifiers. Redaction undecided.
* `not_run` in the audit: raw data and provenance, data alignment, preprocessing, feature selection, evaluation, explainability, biomarker evidence, test execution. Historical results are not reproduced by this audit.
* Inventory classifications are `manually_assessed`. They are not executed checks.
* Tags: Phase 04/05 version conflict, stale Phase 07 tag, `pyproject.toml` version, unmerged `75417d4`.
* Binary plots, Git history and `data/` are not scanned. Pseudonyms are not irreversible anonymization.
* A stash exists on `main` (`stash@{0}`, stray lines in `docs/status.md`). It is not part of this work and was not touched.

## Merge recommendation

Verdict before the final round: **`NOT_READY_FOR_MERGE`**. The code, tests and privacy behavior are in good shape: 251 tests pass, there are 0 failed audit checks, and 0 identifiers are found in structured or portal-facing reports. Two things block it:

Rating before the final round: the audit reports in the branch came from a dirty tree at `045ff08` and predated the inventory split and provenance fields. The final verdict is under "Final provenance record" once the clean audit exists. The warnings above (no model artifacts, identifiers in 16 text files, `not_run` stages, tag problems) would remain. Tags should be addressed after the merge, with approval.

## Final provenance record

Written in a documentation-only commit after `737ea93`. That commit changes
only this report and does not alter the audited source commit.

| Field | Value |
| :--- | :--- |
| Source commit SHA | `534d20b3073eb0a1fdae39a1b1bd7b31cb52d24c` |
| Working tree clean at generation | Yes. `git status --short` was empty before the audit ran, and the JSON records `source_working_tree_clean: true`, `dirty_paths: []`, `reproducible_from_clean_checkout: true` |
| Audit-artifact commit SHA | `737ea931dc980f5fd41638b0f9d879aff0149a48` (`git log -1 --format=%H -- reports/final_audit`). Only `reports/final_audit/` was in it |
| Provenance fields inside the JSONs | `audit_artifacts_generated_after_source_commit: true`, `audit_artifacts_committed: false`, `audit_artifact_commit: null`. They do not name their own commit |
| Branch recorded | `cleanup/phase-07-post-merge` |
| Remote branch | `not_verified` after `7aefbdc`. Pushes are made by the maintainer |

**Final tests** (locked environment, `uv run --frozen`, on the clean checkout `737ea93`, after the audit commit):

| Command | Exit | Result |
| :--- | :---: | :--- |
| `git diff --check` | 0 | no output |
| `python3 -m compileall -q src app.py tests` | 0 | no output |
| `uv run --frozen pytest -q -rs` | 0 | `252 passed in 23.56s`, 0 skipped, 0 failed, 0 collection errors |
| `uv run --frozen pytest -q tests/test_portal.py` | 0 | `41 passed in 11.06s` |

The same suite also passed before the source commit (`252 passed in 23.67s`).
The suite was 251 in the previous round and gained 1 test. The pre-source-commit
run is recorded here as not being the clean-checkout run.

**Audit JSON validation:** `python3 -m json.tool` returned valid for all 6
files. Overall status `warning`: 0 failed, 2 warnings, 8 `not_run`, 50 passed,
1 not applicable.

* Warnings: documentation and source text cite public identifiers (16 files); no serialized model artifacts (`unavailable`).
* `not_run`: test execution (the generator does not run pytest), raw data and provenance, data alignment, preprocessing, feature selection, evaluation, explainability, biomarker evidence.
* `artifact_provenance.json` was regenerated and is byte-identical to the previous version, because the referenced historical artifacts did not change.

**Privacy (in `portal_data_validation.json`):** 129 JSON/CSV reports, 128
`passed`, 1 `empty`, 0 `not_scanned`, 0 `failed`, 0 unverified empty files, 0
portal-facing identifiers. The empty file `tissue_plasma_shared_pathways.csv` is
`expected_empty_verified: true` (`shared_sig_pathways_count = 0`). Text scan:
161 files under `docs/`, `README.md`, `app.py` and `src/`, 0 unreadable, 16 with
known identifier patterns. No passed check lacks evidence.

**Inventory:** `repository_inventory.json` has `automatically_verified` and
`manually_assessed`. Every manual entry, including `scientific_status` and
`independently_externally_validated`, has `status: manually_assessed`, a
`source_document` and an assessed value. A test enforces this.

**Scientific integrity:** the audit-artifact commit touches only
`reports/final_audit/`. No metric, label, SHAP value, cohort, historical report
or model changed. No model artifacts exist, so the prediction interface stays
disabled.

**Verdict: `READY_FOR_MERGE_WITH_WARNINGS`.** A clean-checkout audit now exists,
252 tests pass, and there are 0 failed checks and 0 identifiers in
structured or portal-facing reports. The warnings above remain, along with the
tag problems (`v0.6.0-phase-04` and `v0.6.0-phase-05` share a version,
`v0.9.0-phase-07` points at `9954a3a` and excludes the remediation and this
branch) and the unmerged `75417d4`. Tags are to be corrected after merge, with
approval.
