# Phase 00: Repository and scientific consistency freeze

* Branch: `phase-00/repository-consistency`
* Starting commit: `044a351` (`main`, equal to `origin/main`, working tree clean, no fast-forward needed)
* Status commit: `9b4d9b0` (`docs: synchronize dataset registry and research status`)
* Suggested merge: `merge: phase 00 repository consistency`; suggested tag: `v0.2.0-phase-00` (no existing tag conflicts; `pyproject.toml` is `0.1.0`; existing tags run `v0.2-tabular-benchmak` to `v2.0-final-delivery`, so the owner should confirm that `v0.2.0-phase-00` is acceptable next to those)

## Files changed

Modified: `README.md`, `configs/datasets.yaml`, `configs/liquid_biopsy.yaml`, `docs/architecture.md`, `docs/cfrna_confounding_audit.md`, `docs/dataset_registry.md`, `docs/final_report.md`, `docs/pipelines.md`. Created: `docs/status.md`, this report. No Python, report artifact or data file was changed.

## Dataset status decisions

| Dataset | Decision | Evidence |
| :--- | :--- | :--- |
| `GSE174302` | `implemented` (kept) | `cfrna.py` and `cfrna_model.py` are non-empty; confounding audit shows prefix-only AUC 1.0 and within-centre 0.5238; no external cohort |
| `GSE124600` | `blocked` to `implemented` | See below. Not `validated` |
| `GSE263030` | `blocked` (kept) | NCI CDAS withholds labels; `cfdna_5hmc.py` is zero bytes |
| `GSE186607` | `metadata_audited` (kept) | `gse186607_feasibility.md`; subseries recorded as candidates in YAML and registry |
| `GSE83353` | `dropped` (kept); README said `planned`, fixed | `gse83353_feasibility.md` |
| `EGAD00001008999` | `dropped` (kept); removed from the active fragmentomics list | Now listed under `dropped_datasets`; fragmentomics is `planned` with `datasets: []` |

### GSE124600 evidence

* Both modules are non-empty (5,759 and 10,715 bytes). Raw `dup1.5` matrix, SOFT file and interim parquet files exist locally.
* Interim manifest: 268 samples, 139 CRC and 129 normal, all plasma, no duplicate IDs. The `Pcrc` title-prefix label matches the SOFT `disease state` field in all 268 samples (139 CRC, 129 healthy). Stages: 30 I, 63 II, 41 III, 5 IV.
* Benchmark CSV and summary JSON agree with each other and with `docs/cfdna_blockers_audit.md` (AUC 0.8295 and 0.8351, negative controls 0.4947 and 0.7600).
* Folds: ordinary `StratifiedKFold` on samples, not grouped. The metadata has no donor identifier, so donor independence is not claimed. Variance filter, `SelectKBest(200)` and scaling are fitted inside each training fold. The `log1p` transform is applied globally but is not learned from labels.
* `LogisticRegression(alpha=10.0)` is valid on the installed scikit-learn 1.10.0 (`alpha` is in the signature).
* Reproducibility: inputs and code are present, but the pipeline was not re-run, because the script would overwrite committed benchmark artifacts. Reproducibility is therefore supported by consistency of artifacts, not by a fresh run.

## Contradictions resolved

* `GSE124600` `blocked` in `datasets.yaml`, `liquid_biopsy.yaml`, registry, final report, README versus implemented in the audit and code.
* `GSE83353` `planned` in README and final report versus `dropped` in the config.
* `EGA_FRAGMENTOMICS` (dropped) listed as the active dataset of fragmentomics; fragmentomics marked `dropped` rather than a future capability.
* `group_column: title` in `liquid_biopsy.yaml` implied grouped CV; set to `null` (no loader reads it; only `tissue.yaml` is used for grouping).
* `architecture.md` and `pipelines.md` described only cfRNA as implemented and omitted `cfdna_methylation`.
* `docs/status.md` was referenced but missing; created.
* `cfrna_confounding_audit.md` named `GSE83353` as the pending validation cohort.

## Checks

| Check | Result |
| :--- | :--- |
| Parse all four YAML files | Pass |
| Local Markdown links in README and docs | Pass, 0 broken |
| `docs/status.md` exists | Pass |
| No dropped dataset in an active `datasets` list | Pass |
| Grep for contradictory statuses | Remaining hits are intentional historical wording (final report Phase 0 table, audit title "Unblocked") |
| `uv run pytest` | 53 passed |
| `py_compile` of liquid_biopsy modules | Pass |
| `git diff --check` | Pass |

Not executed: re-run of the GSE124600 pipeline (overwrites artifacts), Streamlit app launch (no code changed), any download.

## Deferred

* `src/oncoomics/__init__.py` docstring still says liquid biopsy is "planned" (code file, out of scope).
* GSE124600 has no donor identifier; confirm from GEO sample titles/metadata whether repeated donors exist (Phase 04).
* The final report's "274 plasma GSMs" (Phase 0 wording) differs from 268 analysed samples; the 6-sample gap is not resolved in the repository.
* Branch `feat/v2-phase7-portal-reproducibility` has one commit (`75417d4`) not in `main`; not merged.
* Pre-existing branches named `feat/v2-phase*` overlap the roadmap's phase names; no branches were deleted.
