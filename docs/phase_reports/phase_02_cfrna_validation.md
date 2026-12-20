# Phase 02: cfRNA confounding audit and model validation (GSE174302)

* Branch: `phase-02/cfrna-validation`, created from `main` at `af1c712` (`merge: phase 01 tissue engine audit`, tag `v0.3.0-phase-01`, annotated). Working tree was clean.
* Checkpoint: the Phase 01 merge commit, its annotated tag and the Phase 01 deliverables were present on `main` before work started.
* Commits: `b287dcd` (fix: helpers), `d356033` (test), plus the commit that adds this report, the audit outputs and the documentation.
* Scope: `GSE174302` only. No model was tuned, no sample removed, no dataset added, and the tissue engine and the cfDNA pipelines were not touched. Historical outputs under `reports/liquid_biopsy/` are unchanged.
* Full analysis: [`../cfrna_audit.md`](../cfrna_audit.md). Machine-readable outputs: `reports/liquid_biopsy/cfrna/audit/`.

## 1. Answer to the research question

CRC and healthy samples in GSE174302 can be separated at AUC 0.95 only when centre is allowed to help. With centre held constant (the single hospital holding both classes), the AUC is 0.81 with a wide interval (0.67 to 0.93), and age, which differs by about 10 years between the groups, is not excluded as part of that. No analysis in this dataset can show that the signal generalises to a new centre. The reported 0.9513 is not evidence of a validated CRC biomarker.

## 2. Methodology

* Metadata read from the raw GEO SOFT file, not from interim files. Centre taken only from the `Provided by <hospital>` phrase in each description (230 of 230 present); nothing was inferred.
* Every learned step (variance filter, `SelectKBest(200)`, scaler, logistic regression) fitted inside each training fold. All validation is sample-level `StratifiedKFold(5)` because no donor identifier exists. Intervals are sample-level percentile bootstraps (1,000), seed spread uses 11 CV seeds, and permutation nulls use 200 label permutations that repeat the whole pipeline.
* Memory: the mRNA matrix is 230 × 14,709 (about 14 MB). The full audit runs in about 10 minutes and stayed under the 5 GB virtual-memory cap I set.

## 3. Dataset inventory

230 plasma samples: 54 CRC, 46 healthy, 37 stomach, 35 lung, 31 esophagus, 27 liver. Six providing hospitals. All 54 CRC samples come from Peking University First Affiliated Hospital (PKU1H); healthy samples come from PKU1H (19), Southwest Hospital (24) and Second Military Medical University (3). Disease labels agree across characteristics, description and title prefix for all 230. No donor identifier, batch, run date, stage or RIN. 13 of 100 CRC/healthy samples used a non-standard library kit. Age differs (CRC 65.4, healthy 55.4, p = 7.6e-5; p = 0.005 within PKU1H); sex does not.

## 4. Historical against reproduced

| Quantity | Historical | Reproduced (this phase) |
| :--- | ---: | ---: |
| CRC vs healthy, mRNA logistic regression, AUC | 0.9513 | 0.9513 (difference < 1e-6), CI 0.910 to 0.982 |
| Same over 11 CV seeds | not reported | mean 0.931, range 0.917 to 0.951 |
| Prefix / centre-tag only | 1.0000 | 1.0000, but it is the label written in the title |
| Healthy-only centre (ChQ vs PKU) | 1.0000 | 1.0000 (permutation null max 0.72, p = 0.005) |
| "Within-centre" | 0.5238 | 0.5238 exactly, but liver cancer vs healthy (8 vs 21), CI 0.26 to 0.78 |
| Stable biomarkers, 5 of 5 folds | 110 | 110, identical set |

## 5. Results by experiment

**B. Metadata-only (CRC vs healthy, n = 100).** Title tag 1.000 and title prefix 1.000 (identifier leakage); identifier digit length 0.860; provider 0.761; age and sex 0.698; depth 0.666; library kit 0.515; all non-expression metadata combined 0.864. Metadata alone gets most of the way to the expression result.

**C. Healthy-only centre prediction.** PKU1H vs SWH (19 vs 24) and PKU vs ChQ (19 vs 21): AUC 1.000 in all 11 seeds. Library kit, age and sex predict centre at 0.42 to 0.47. 6,295 of 14,709 features differ at FDR below 0.05.

**D. Within-centre.** PKU1H is the only centre with both classes. CRC vs healthy (54 vs 19): AUC 0.809 (CI 0.672 to 0.932), seed mean 0.81, null mean 0.50 (max 0.70), p = 0.005. At 0.5: sensitivity 0.889 (48/54), specificity 0.632 (12/19), balanced accuracy 0.76. Standard-library-only 0.784; healthy limited to 7-digit IDs 0.761. Non-expression controls on the same 73 samples reach 0.51 to 0.68 (age alone 0.683; all combined 0.677). Esophageal cancer vs the same 19 healthy: 0.858.

**E. Leave-one-centre-out.** Not feasible. Holding out PKU1H leaves no CRC for training; holding out any other centre leaves no CRC for testing. No substitute split was run.

**F. Evaluation designs.** Sample-level stratified 0.951; stratified on disease × centre 0.945; baseline predictions scored only against same-centre healthy 0.883 (CI 0.796 to 0.952); against SWH healthy 0.999; trained within PKU1H 0.809. Donor-grouped and centre-held-out validation are unavailable.

## 6. Leakage and evaluation findings (severity)

| Finding | Severity | Action |
| :--- | :---: | :--- |
| Selection, scaling and model fitting are fold-isolated; rerun matches | None detected | Tests added |
| Title encodes the disease; "prefix/centre-tag" control is a label channel and not a centre | Medium (interpretation) | Controls rebuilt with explicit provider |
| The 0.5238 "within-centre" check is liver cancer | Medium | Documented, CRC within-centre computed |
| Headline is the maximum of 12 configurations scored on the same folds, and seed 42 is the best seed | Medium | Requalified |
| Biomarker table p-values use all samples, unadjusted, post-selection; table feeds pathway and evidence work | Medium | Documented; centre-aware FDR tests added |
| No donor identifier; related samples across folds cannot be excluded | Medium | Marked unresolved |
| No batch, centre or age adjustment | Medium | Documented |
| Historical sensitivity at 95% specificity uses a percentile shortcut that reaches 93.5% specificity with 46 negatives. Changes XGBoost (0.667 to 0.574 at 90%) and LightGBM (0.574 to 0.519 at 95%); logistic regression unchanged (0.796) | Low | Strict function added; historical CSVs kept |
| Sparse-feature filter (≥ 10% non-zero) uses all 230 samples; label-free | Low | Documented |
| Evidence tiers shown beside explanations come from the all-sample table | Low | Documented |

No Critical or High defect was found.

## 7. Feature findings

All 110 five-fold-stable features are centre-associated (q < 0.05; 43% of all features are). CRC-vs-healthy effect sizes correlate with the centre effect at Spearman 0.84; the within-centre CRC effects correlate with it at 0.01. 47% of absolute held-out log-odds contribution comes from features associated with centre only, 49% from features associated with both, 4% from disease-within-centre only. The stable sets from the baseline (110) and the within-centre model (61) share no features. Top stable genes (`ALB`, `MT-ND1`, `MT-ND2`, `JAM3`, `PDE5A`) have centre effects of 3.1 to 3.7 log units and within-centre CRC effects of 0.03 to 0.8. Four stable genes keep within-centre FDR below 0.05 (`SLC2A1`, `CCL14`, `DEFA1B`, `SPTA1`) but move in the same direction as the centre effect. Annotation: 56 mRNA features share a symbol, 384 have clone-based names, 4 of the 110 stable features are flagged. No biomarker or causal claim is made.

## 8. Changes implemented

* `evaluation/cfrna_audit.py`: provider parsing (no inference), label provenance, duplicate report, fold-isolated centre-aware OOF evaluation, strict sensitivity at specificity, leave-one-centre-out feasibility, permutation null, BH-FDR, annotation flags.
* `evaluation/cfrna_audit_run.py`: runs the audit and writes the five JSON reports plus two CSVs.
* `tests/test_cfrna_audit.py`: 30 tests.
* Documentation and configuration: `docs/cfrna_audit.md` (new), this report, `docs/status.md` (status vocabulary extended with `internally_evaluated`, `externally_validated`, `deferred`), `docs/dataset_registry.md`, `docs/final_report.md`, `docs/cfrna_confounding_audit.md` (correction note, text kept), `docs/README.md`, `docs/reports.md`, `docs/pipelines.md`, `configs/datasets.yaml`, `configs/liquid_biopsy.yaml`, and the `README.md` statements that were inaccurate or unqualified (one overstated headline, one centre claim, one subgroup bullet, one prefix note, plus a Phase 02 callout).
* `liquid_biopsy_ui.py`: one caption under the plasma biomarker table stating that the features are predictive and centre-associated, not validated biomarkers. No other portal change.
* Not changed: `cfrna_model.py`, `cfrna.py`, `cfrna_confounding_audit.py`, `plasma_explanations.py` and all historical reports. The old sensitivity function and its CSVs stay as the historical record; the strict version is new and was applied to the saved out-of-fold predictions.

## 9. Tests

`uv run pytest tests -q`: 104 passed (74 from before, 30 new). No failures and no environment-related failures. One new test initially failed because my expected value was wrong, not the code; I corrected the test.

## 10. Reproduced and not reproduced

Reproduced: baseline AUC, stable-biomarker set, healthy-only centre effect, the 0.5238 check, all new analyses. Not rerun: the other three models and the all-reads and circRNA feature sets (their saved predictions were used only for the sensitivity-definition check), and plasma explanations and pathway outputs (source read only).

## 11. Scientific status: `internally_evaluated`

A valid internal evaluation exists (within-centre, above a permutation null) with severe documented limitations. Not `externally_validated`, and not `blocked` because a defensible within-centre estimate could be made. Clinical screening readiness is not claimed.

## 12. Remaining limitations

One centre holds all CRC; only 19 same-centre controls; age not adjusted; unexplained structure within the 19 controls (D4, p = 0.09); no donor identifier, so sample-level intervals assume independence; no batch information; permutation p floor 0.005. An independent cohort with CRC at several centres is required.

## 13. Acceptance criteria

All thirteen criteria in the Phase 02 brief are met as stated, with these qualifications: donor-level independence is marked unresolved (criterion 2), and leave-one-centre-out is documented as infeasible, not completed (criterion 7, "where feasible").

## 14. Note on naming

This file name follows your Phase 02 brief. Earlier you asked for no phase tags in file names; I used the requested name here and left `docs/phase_reports/` as is. I can rename it in a separate commit.
