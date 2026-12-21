# Phase 07 post-merge cleanup

Branch `cleanup/phase-07-post-merge`, created from `main` at
`045ff0879daff68254074a38f382fe0cfdef03c9` (`phase 7 fix`). Not merged, pushed
or tagged. No model, metric, label, cohort or dataset was changed.

This report separates what was implemented, what is committed, what the audit
reports were generated from, and what is still unverified. Statements are
dated by commit. Where a number comes from an earlier stage it is labelled so.

## Commit timeline

Verified with `git log main..HEAD` and `git show --stat`. `main` is `045ff08`
and the branch is 2 commits ahead and 0 behind.

| Commit | Time (+05:00) | Changes | Audit reports included? |
| :--- | :--- | :--- | :--- |
| `045ff08` (`main`) | before 2026-12-21 | Phase 07 remediation, branch base | Yes, from before the cleanup (recorded commit `e29e10a`, dirty) |
| `fc385db` `Clean up Phase 07 Post Merge` | 19:46:32 | Privacy scanner and audit changes, 8 new tests, docs, this report, `limitations.md` | **Yes.** 5 of 6 `reports/final_audit/*.json` regenerated. They record source commit `045ff08`, 8 dirty paths and `reproducible_from_clean_checkout: false`. They were generated at 14:45 UTC (19:45 local), before this commit existed |
| `e055807` `Fix contradiction` | 19:51:05 | 4 documentation files only | No |
| Final correction round | uncommitted | Inventory split, two-commit provenance fields, widened text scan, 4 new tests, documentation reconciliation | No. The committed audit reports are **not** regenerated |

## Status of each step

1. **Implemented:** scanner states (`passed`, `empty`, `not_scanned`, `failed`), verified-empty handling, git provenance fields, inventory split, text scan, tests, documentation.
2. **Committed:** the scanner, git-provenance first version, 8 tests and docs (`fc385db`, `e055807`). The inventory split, two-commit fields, text-scan widening and 4 tests from the final round are **uncommitted** at the time of writing.
3. **Audit reports generated:** once, before `fc385db`.
4. **Source commit of those reports:** `045ff08`.
5. **Was that source clean:** no. 8 paths differed from `045ff08` (3 code/test files and 5 documentation files).
6. **Are the final audit reports committed:** the dirty-tree reports are committed in `fc385db`. No report from a clean committed checkout exists.
7. **Unverified:** clean-checkout provenance. See the procedure below. Until it is run, no clean-checkout claim is made anywhere.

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

**Final correction round (uncommitted)**

| File | Reason |
| :--- | :--- |
| `src/oncoomics/portal/audit.py` | `repository_inventory()` now has `automatically_verified` (path-existence checks, placeholders, dependency versions) and `manually_assessed` (each with `status: manually_assessed` and a source document). `test execution` is `not_run`. Git block gains `source_commit`, `source_working_tree_clean`, `audit_artifacts_generated_after_source_commit`, `audit_artifacts_committed`, `audit_artifact_commit` |
| `src/oncoomics/portal/privacy.py` | Text scan widened from docs and portal source to all of `src/` |
| `tests/test_portal.py` | 4 new tests (inventory separation, missing-path failure, manual documents exist, two-commit fields). One assertion added to an existing test |
| `docs/status.md`, `docs/reproducibility.md`, this report | Reconciled. `limitations.md` and the original Phase 07 report were not changed in this round |

The legacy top-level inventory keys (`blocked`, `deferred`, `placeholders`, `runtime_dependencies`, `missing_runtime_dependencies`, `scientific_status`) were kept. The old `implemented`, `tested`, `internally_evaluated` and `independently_externally_validated` lists were replaced by the `manually_assessed` structure. The conclusions in them are unchanged.

## Audit provenance

* Committed reports (`fc385db`): source `045ff08`, branch `cleanup/phase-07-post-merge`, 8 dirty paths, `reproducible_from_clean_checkout: false`, overall `warning`, 0 failed. **Not clean-checkout provenance**, and they predate the inventory split and the two-commit fields.
* A clean-checkout audit has **not** been generated. It requires committing the final-round changes first.

**Procedure after approval**

1. Commit the final-round code and documentation. This is the source commit.
2. `git status --short` must be empty.
3. Rerun the tests, then `uv run python -m oncoomics.portal.audit`.
4. Check `final_project_status.json`: `source_commit` equals the step 1 SHA and `source_working_tree_clean` is `true`.
5. Commit `reports/final_audit/` separately. Those reports keep naming the step 1 commit as source. `audit_artifacts_committed` stays `false` inside them because they cannot reference their own commit. Resolve it with `git log -1 --format=%H -- reports/final_audit`.

Documents that cite the reports should be updated only after step 4 confirms the result.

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
| 2 | `uv run --frozen pytest -q` | `e055807` plus uncommitted corrections | 0 | `247 passed` (earlier turn, before the final round) |

Rows 1 and 2 are earlier-stage results and are not the current result.
Current-state results, from the final correction round (tree `e055807` plus
uncommitted changes), all in the locked environment:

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

* No clean-checkout audit exists yet. The committed audit reports come from a dirty tree at `045ff08`.
* No serialized model artifacts. Prediction interface stays disabled.
* 16 files (9 docs, 7 source) cite public identifiers. Redaction undecided.
* `not_run` in the audit: raw data and provenance, data alignment, preprocessing, feature selection, evaluation, explainability, biomarker evidence, test execution. Historical results are not reproduced by this audit.
* Inventory classifications are `manually_assessed`. They are not executed checks.
* Tags: Phase 04/05 version conflict, stale Phase 07 tag, `pyproject.toml` version, unmerged `75417d4`.
* Binary plots, Git history and `data/` are not scanned. Pseudonyms are not irreversible anonymization.
* A stash exists on `main` (`stash@{0}`, stray lines in `docs/status.md`). It is not part of this work and was not touched.

## Merge recommendation

**`NOT_READY_FOR_MERGE`** at the time of writing. The code, tests and privacy behavior are in good shape: 251 tests pass, there are 0 failed audit checks, and 0 identifiers are found in structured or portal-facing reports. Two things block it:

1. The final-round changes are uncommitted, so there is no commit to audit.
2. The committed audit reports come from a dirty tree at `045ff08` and predate the inventory split and provenance fields. No clean-checkout audit exists.

Once the final round is committed and `reports/final_audit/` is regenerated from the clean checkout and committed separately (procedure above), the expected rating is `READY_FOR_MERGE_WITH_WARNINGS`. The warnings above (no model artifacts, identifiers in 16 text files, `not_run` stages, tag problems) would remain. Tags should be addressed after the merge, with approval.
