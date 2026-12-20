# Phase 01: Tissue engine scientific audit and validation

* Branch: `phase-01/tissue-engine-audit`
* Starting commit: `213f16b` (`merge: phase 00 repository consistency`, tag `v0.2.0-phase-00`). Working tree clean at start; branch verified as a descendant of `213f16b`.
* Phase commits: `a98acec` (fix), `ea5ad9d` (audit docs, tooling, artifacts), `ae8fac8` (tests), plus the commit that adds this report.
* Scope: audit and targeted correction only. No model was tuned or replaced, no dataset added, no liquid-biopsy code, Streamlit code or historical artifact changed or deleted.

## 1. Methodology

Each claim was checked at the strongest level the environment allowed. Raw TCGA and GEO data were present, so full reproduction was possible for the internal benchmark.

| Level | Meaning |
| :--- | :--- |
| Reproduced | Experiment rerun, numbers compared with the published artifact |
| Artifact | Saved outputs recomputed or cross-checked |
| Source | Code read, behaviour tested on synthetic data |
| Metadata | GEO series headers parsed |

Memory: the previous run was killed for RAM. Phase 01 loaded the 485,577-probe matrix once as float32 (0.58 GB) in column chunks, ran header-only checks for alignment, streamed GEO files line by line with a 5,000-probe subset, and capped virtual memory with `ulimit -v`. System use peaked near 5.6 GB of 7.3 GB. No run was killed.

## 2. Files inspected

Docs: `tissue_audit.md`, `final_report.md`, `architecture.md`, `dataset_registry.md`, `status.md`, `phase_reports/phase_00_repository_consistency.md`, `mapping_provenance_audit.md`. `docs/methodology.md` does not exist.

Code: everything under `src/oncoomics/pipelines/tissue/` (`splits.py`, `settings.py`, `preprocessing/*`, `models/{baseline,tabular,multimodal,params}.py`, `evaluation/clinical_stress_test.py`, `evaluation/external_gse{193535,39582,42752,44076,48684}.py`), `src/oncoomics/evaluation/{metrics,calibration,confidence_intervals,permutation_tests,tissue_audit,scientific_audit}.py`, `src/oncoomics/explainability/{shap_analysis,uncertainty}.py`, `src/oncoomics/integration/{biomarker_mapping,pathways}/`, `src/oncoomics/data/manifests/build_manifest.py`, `configs/{tissue,datasets}.yaml`. Not present: `features/selection.py`, `features/transformation.py`, `evaluation/external_validation.py`, `explainability/feature_stability.py`, `explainability/patient_explanations.py`; the top-level `src/*.py` scripts were already migrated into the package.

Artifacts: `reports/*.csv|json` (flat tissue results), `reports/tissue/`, `data/manifests/dataset_manifest.csv` (liquid-biopsy only, not used for tissue), `data/interim/tissue/*.parquet`, raw Xena files, five GEO files. `experiments/tissue/` and `models/tissue/` are empty (no saved models).

## 3. Findings by audit category

| ID | Category | Severity | Finding | Resolution |
| :--- | :--- | :---: | :--- | :--- |
| A | Sample alignment | None | 551 clinical, 329 RNA, 337 methylation, 299 in all three (278 tumour, 19 normal, 1 recurrent, 1 metastatic). Manifest 297 rebuilt identically. 0 duplicates. 16 paired donors confirmed, 3 normal-only donors | Documented |
| A | Donor integrity | None | 0 donors shared between train and validation in all 5 folds, no paired donor split, folds hold 3 or 4 normals | Test added |
| B | Leakage, all experiments | None | Selection, imputation, filtering and scaling are fold-internal everywhere. No tuning, early stopping or checkpointing | Tests added |
| F01 | Confidence intervals | Medium | Bootstrap resamples samples, not donors; Phase 1 CI `[1,1]` degenerate | Fixed (donor bootstrap) |
| F02 | Permutation | Medium | Donor-structured null centred at 0.715; 20-permutation floor p = 0.0476 | Fixed (global null, 200 permutations) |
| F03 | External reporting | Medium | Best of 3 models picked by external AUC | Requalified |
| F04 | External GSE39582 | Medium | Normals perfectly confounded with RNA extraction method | Documented |
| F05 | Internal benchmark | Medium | Saturated, 19 normals | Documented |
| F06 | Multimodal | Medium | No fusion gain | Documented |
| F07 | Stress test | Medium | No per-stage or late-vs-normal comparison | CIs added, gap documented |
| F08 | External pairing | Medium | Paired cohorts lack donor-level CIs | Documented |
| F09 | Documentation | Low | Model unnamed, scaler claim wrong in old audit text | Fixed |
| F10 | Config | Low | Data paths vs actual layout | Documented |
| F11-F14 | Misc | Low | Single-seed network, duplicated Phase 1B code, no batch correction, participant overlap unprovable | Documented |

Severity totals: Critical 0, High 0, Medium 8, Low 6. Full evidence is in `reports/tissue/audit/tissue_audit_summary.json`, `leakage_audit.json`, `external_validation_audit.json` and in `docs/tissue_audit.md`.

## 4. Changes implemented

Code fix (`a98acec`): in `evaluation/confidence_intervals.py`, `compute_full_metrics`, `resample_clusters` and `cluster_bootstrap_metric_cis`; in `evaluation/permutation_tests.py`, `permute_labels_global`. Existing functions are untouched, so historical outputs remain reproducible.

Audit tooling and docs (`ea5ad9d`): `evaluation/tissue_sample_audit.py`, `external_cohort_audit.py`, `tissue_cv_reproduction.py`, `tissue_permutation_controls.py`, `tissue_oof_analysis.py`, `tissue_audit_artifacts.py`; `reports/tissue/audit/*` (new files only); `docs/tissue_audit.md` (extended, historical text kept with two marked corrections); `docs/status.md`; `README.md` (external table requalified, permutation and CI notes, fusion note, stress-test takeaway).

Tests (`ae8fac8`): `tests/test_tissue_audit.py`, 21 tests.

No hyperparameter, model, threshold or cohort definition was changed.

## 5. Tests executed

`uv run pytest tests`: **74 passed** in 11 s (53 existing, 21 new). No failures before or after, so there are no pre-existing failures. The new tests use synthetic fixtures only and need no TCGA or GEO files.

## 6. Experiments reproduced

* TCGA manifest rebuild from raw headers and clinical matrix: identical.
* Tabular benchmark, RF and XGBoost, RNA/methylation/fusion, seed 42: OOF AUC and specificity differ from published by 0.0000. Per-fold selected genes and CpGs identical.
* Same plus logistic regression for seeds 43 and 44 (new splits).
* Phase 1B observed AUC (XGBoost RNA, 0.99981) reproduced; permutation tests rerun with 200 permutations under two nulls.

## 7. Not reproduced, and why

| Experiment | Reason | Evidence level |
| :--- | :--- | :--- |
| Five external cohort evaluations | Per-sample predictions were never saved, and the 450K runs stream a 621 MB SOFT file and hold the full matrix, which is the likely cause of the earlier RAM kill. Not needed to establish the audit findings | Source + metadata + duplicate check |
| PyTorch late fusion | Single-seed model whose results already match the tree models; out of scope for a no-new-model phase | Source |
| LightGBM rows | Not part of the rerun set | Artifact |
| Clinical stress test | Rerun not required; labels rebuilt and CIs computed from the saved OOF file | Artifact |
| SHAP, enrichment | Not rerun; selected-feature sets were reproduced, which are their inputs | Source + artifact |
| Stage I/II/III/IV vs normal | Never run. Adding it would be new experimentation | Gap documented |

## 8. Before and after

| Quantity | Before | After (Phase 01) |
| :--- | :--- | :--- |
| Permutation null, XGBoost RNA | 20 perms, mean 0.716, p ≥ 0.0476 | 200 perms: donor-structured mean 0.715 (max 0.867); global mean 0.495 (max 0.785); 0/200 ≥ observed 0.9998; p = 0.00498 for both |
| RNA XGBoost specificity CI | Sample-level (0.579 to 0.947 on 0.7895 in the Phase 1B table) | Donor-level: 0.8947, CI 0.7368 to 1.0 (seed 42, 17/19) |
| Late vs Early RF AUC | 0.7226, no CI | 0.7226, donor CI 0.6567 to 0.7773 |
| XGBoost RNA OOF AUC | 0.9998 | 0.9998 (reproduced); seeds 43, 44: 0.9998, 0.9985 |
| Fusion minus RNA ΔAUC (XGBoost) | not computed | 0.0000, CI -0.0000 to 0.0000 |
| External headline model | Top by external AUC | All three models and ranges |

The Phase 1B specificity of 0.7895 in `tissue_bootstrap_cis.csv` is a different split protocol (no shuffle, no seed) from the 0.8947 of the main CV. Both come from the same XGBoost RNA model and are kept as separate historical records.

## 9. Remaining blockers

None block Phase 02. Open items (not fixed in this phase): external per-sample predictions and donor-level external CIs, per-stage normal comparisons, PyTorch multi-seed and single-modality baselines, covariate and batch analysis, GSE39582 confound sensitivity, and the config path mismatch.

## 10. Scientific interpretation

The tissue engine is leakage-free and reproducible as implemented. Its near-perfect scores are real in the sense that they survive fold isolation, new seeds, donor-level resampling and a chance-level permutation null. They show that bulk resected tumour tissue differs strongly from normal mucosa in RNA and methylation, in TCGA-COAD and in five external tissue cohorts. They do not show that fusion adds value, that any model is better than another (the benchmark is saturated), that the threshold transfers between cohorts (GSE193535 specificity 3.7% to 81.5%), that GSE39582's perfect specificity is free of technical confounding, or that anything works for screening or in blood. SHAP and pathway outputs are predictive and associative, not causal.

## 11. Requalification of reported metrics

No metric is withdrawn: every published number reproduced or was confirmed against source. These are requalified:

* External per-cohort "best model" results: selection optimism, show all models.
* GSE39582 100% specificity: confounded, n=19, lower bound 83.2%.
* "Zero-shot" for GSE44076 and GSE39582: after unsupervised per-sample harmonisation.
* Sample-level CIs and sensitivities in Phase 1 and 1B, and sample-level Wilson intervals on paired external cohorts: sample-level, not donor-level.
* 20-permutation p = 0.0476: resolution-limited and superseded. Permutation p values are floors (`1/201`).
* "Early-stage vs normal AUC 1.0": holds for Stage I-II only (150 vs 19), not per stage and not for Stage III-IV.
* Multimodal "best" claims: not supported; fusion is not better.

## 12. Git commit hashes

| Commit | Subject |
| :--- | :--- |
| `213f16b` | start: `merge: phase 00 repository consistency` |
| `a98acec` | `fix: add donor-level bootstrap CIs, full metrics and chance-level permutation helper` |
| `ea5ad9d` | `docs: document tissue engine scientific audit` |
| `ae8fac8` | `test: add tissue leakage and reproducibility checks` |
| next | `docs: add Phase 01 report` (this file; its own hash is shown by `git log`) |

The code fix precedes the audit commit because the audit tooling imports the new helpers, so every commit passes the test suite. Nothing was pushed, merged or tagged.
