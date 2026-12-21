# Phase 07 post-merge cleanup

Branch `cleanup/phase-07-post-merge`, created from `main` at
`045ff0879daff68254074a38f382fe0cfdef03c9` (`phase 7 fix`). Nothing was
committed, pushed, merged or tagged. No model, metric, label, cohort or
dataset was changed.

## Repository State

| Item | Previously observed | Verified now |
| :--- | :--- | :--- |
| Latest commit | `045ff08` | `045ff08`, working tree clean at start |
| Commit in audit JSON | `e29e10a`, dirty | Confirmed stale. The committed audit named `e29e10a`, two commits behind `main` |
| Model artifacts | Unavailable | Unavailable (no files with model suffixes under `models/`, `artifacts/`, `reports/`, `data/processed/`, `data/interim/`) |
| Merge history | Portal "on separate branch" | `phase-07/portal-reproducibility`, `remediation/phase-07-privacy-audit` and `remediation/phase-07-distributed-privacy` are ancestors of `main`. Linear fast-forward, no merge commit |

The previous audit state is preserved in Git history (`045ff08`) and a copy
was taken before regeneration.

## Findings

1. **Stale audit provenance.** The committed audit recorded `e29e10a` because it was generated before the final commit. The audit now also records branch, dirty paths and `reproducible_from_clean_checkout`.
2. **Empty CSV.** `tissue_plasma_shared_pathways.csv` is 1 byte (a newline). `plasma_enrichment.py` writes an empty `DataFrame` when no pathway is significant in both compartments. `pathway_convergence_summary.json` has `shared_sig_pathways_count = 0` and `shared_sig_pathways = []`. It is an intentional empty result with no schema, not corruption. A header-only CSV would be clearer, but changing the generator would rewrite a historical output, so it is not done here.
3. **Privacy claim of 13 reports.** Verified: all 13 `REDACTED_HISTORICAL_REPORTS` exist and contain zero known identifiers. 128 of 129 structured reports scan clean and 1 is empty.
4. **Docs still contain identifiers.** 9 documentation files cite public cohort identifiers (donor keys, GEO accessions, TCGA barcodes). They are not portal output.
5. **Tag inconsistencies** (below).
6. **Missing limitations.** `docs/limitations.md` did not mention GSE186587 or GSE186575, or the absence of model artifacts.

## Changes Made

| File | Reason |
| :--- | :--- |
| `src/oncoomics/portal/audit.py` | `git_metadata` records branch, dirty paths, `reproducible_from_clean_checkout`, and excludes the audit output directory from the dirty check (recorded). Python version moved from deterministic provenance to execution metadata. Static privacy sentence replaced with a pointer to the derived scan. Empty-artifact and text-scan checks added to portal validation |
| `src/oncoomics/portal/privacy.py` | Scan states `passed`/`empty`/`not_scanned`/`failed`. `EXPECTED_EMPTY_ARTIFACTS` confirms an empty file against its summary. New `scan_text_tree` for docs and portal source (counts only, never echoes identifiers). Empty portal-facing file fails |
| `tests/test_portal.py` | 8 new tests (empty vs clean, summary-confirmed empty, not_scanned never clean, empty presentation file fails, text scan, git clean/dirty, output dir exclusion, manifest separation). Two existing assertions changed deliberately: the empty CSV is no longer `unscannable`, and `python_version` is no longer in deterministic provenance, per the requirement to separate environment details |
| `reports/final_audit/*.json` (5 of 6) | Regenerated with `uv run python -m oncoomics.portal.audit` |
| `docs/status.md`, `docs/reproducibility.md`, `docs/limitations.md` | Merge state, tags, vocabulary, new scan semantics, missing limitations |
| `docs/phase_reports/phase_07_portal_reproducibility.md` | Post-merge notes and readiness pointer. Historical test text kept |

## Audit Results

Stage 1 (done): regenerated at `045ff08` on a dirty tree (the then-uncommitted
cleanup, later committed with these reports as `fc385db`). The Git check is `warning` and `reproducible_from_clean_checkout` is
`false`. This is not a clean-checkout result.

Stage 2 (pending approval): after the code and docs commit, regenerate from
the clean checkout and commit `reports/final_audit/` separately. Only then may
clean provenance be claimed, after verifying the recorded commit and
`working_tree`. Until it is done, the figures below describe the dirty-tree run.

* Dirty-tree run: overall `warning`; failed 0, warnings 3, not_run 7, passed 41, not_applicable 1.
* Warnings: dirty working tree (expected to drop out in the clean run, leaving 2); no serialized model artifacts; 9 docs/source files cite public identifiers.
* Privacy: 129 structured reports, 128 `passed`, 1 `empty` (confirmed), 0 `not_scanned`, 0 `failed`. Portal-facing files: 0 identifiers.
* Artifacts: model availability `unavailable`, no invented paths.
* `not_run`: raw data/provenance, data alignment, preprocessing, feature selection, evaluation, explainability, biomarker evidence.

**Stage 2 procedure:** commit this cleanup, confirm
`git status --short` is empty, rerun `uv run python -m oncoomics.portal.audit`,
and commit the regenerated `reports/final_audit/` as a separate commit. The
dirty check ignores that directory, so the recorded commit is the code commit
(the second commit is not the audited commit). Not done yet; it needs approval.

## Test Results

Environment: `uv run --frozen` (uses `uv.lock`), Python 3.12, no missing dependencies, no network needed.

All results below were executed in this session on branch `cleanup/phase-07-post-merge`. Counts are copied from the pytest output, not estimated.

| # | Command | Tree | Exit | Output (last line) |
| :--- | :--- | :--- | :---: | :--- |
| 1 | `uv run --frozen pytest -q` | unchanged `045ff08` (before edits) | 0 | `239 passed in 28.20s` |
| 2 | `uv run --frozen pytest -q` | `fc385db` + uncommitted doc corrections | 0 | `247 passed in 23.75s` |
| 3 | `uv run --frozen pytest -q tests/test_portal.py` | `fc385db` + uncommitted doc corrections | 0 | `36 passed in 10.81s` |
| 4 | `python3 -m compileall -q src app.py tests` | `fc385db` + uncommitted doc corrections | 0 | no output |
| 5 | `git diff --check` | `fc385db` + uncommitted doc corrections | 0 | no output |

Run 2 used `-rs` and listed no skips, so skipped is 0. There were 0 failures and 0 collection errors. 247 = 239 + 8 new tests. Runs 2 to 5 were executed after the final documentation edits. The tests will be rerun once more on the committed checkout before stage 2.

Tests were not weakened to pass. The two modified assertions encode the new,
requested behavior.

## Tags

| Tag | Commit | In `main` |
| :--- | :--- | :--- |
| `v0.2.0-phase-00` | `213f16b` | yes |
| `v0.3.0-phase-01` | `af1c712` | yes |
| `v0.4.0-phase-02` | `68d6205` | yes |
| `v0.5.0-phase-03` | `e0bca02` | yes |
| `v0.6.0-phase-04` | `5d79183` | yes |
| `v0.6.0-phase-05` | `6eea49b` | yes |
| `v0.8.0-phase-06` | `bdb6eef` | yes |
| `v0.9.0-phase-07` | `9954a3a` | yes |

Problems: Phase 05 duplicates the `v0.6.0` number (proposed `v0.7.0-phase-05`, so `v0.7.0` is missing). `v0.9.0-phase-07` is two commits behind `main` and excludes `e29e10a` and `045ff08`, the privacy fix and audit remediation. `pyproject.toml` version is `0.1.0`. Legacy tags (`v1.0`, `v2.0-final-delivery`, `v0.6-external-validation` and others) use another scheme, and `v0.2-tabular-benchmak` has a typo.

**Correction plan (for you to run, not done):** create `v0.7.0-phase-05` at `6eea49b` and delete `v0.6.0-phase-05` locally and remotely only after confirming nobody uses it. Move or replace `v0.9.0-phase-07` to the final Phase 07 commit (after this cleanup is merged), or leave it and add `v0.9.1-phase-07-remediation`, which avoids rewriting a published tag. Align `pyproject.toml` version. Also decide on branch `feat/v2-phase7-portal-reproducibility` (`75417d4`, still not in `main`).

## Scientific Integrity

`git diff --stat -- reports` shows changes only under `reports/final_audit/`.
No metric, label, SHAP value, cohort definition or historical report was
edited. Scientific limitations were kept, and three missing ones were added.
The prediction interface remains disabled and no model artifacts exist.

## Remaining Warnings

* Dirty tree at audit generation. Pending the stage 2 clean regeneration; not yet resolved.
* No serialized model artifacts. Prediction interface stays disabled.
* 9 docs cite public identifiers. Decide whether to redact (for example `README.md` and `docs/cfrna_audit.md` donor keys).
* Seven `not_run` stages: historical analyses were not recomputed. Historical results are *not reproduced* by this audit.
* The empty CSV has no header. Optional generator change would rewrite a historical output.
* Binary plots are not text-scanned. Git history is not scanned. Raw data under `data/` is not scanned.
* Tag problems above. `75417d4` unmerged.
* Pseudonyms are deterministic and not irreversible anonymization.

## Release Readiness

**`READY_WITH_WARNINGS`.** Evidence: 247 tests pass (run 2 above), no failed audit checks, privacy scan has zero identifiers in portal-facing and structured reports, limitations are intact. It is not `READY_FOR_RELEASE` because the clean-checkout audit has not been produced, the Phase 07 tag excludes the remediation commits, the Phase 05 tag number is duplicated, and docs still cite identifiers. Do not tag until the cleanup is committed, the audit is regenerated on a clean tree, and the tag plan is decided.
