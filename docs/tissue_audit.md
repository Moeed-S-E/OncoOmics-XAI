# Tissue Engine Audit (`TCGA-COAD` + external GEO)

This document has two layers. Part I is the Phase 01 scientific audit (2026-12-20, branch `phase-01/tissue-engine-audit`, start commit `213f16b`). Part II keeps the earlier Phase 1 robustness audit for traceability, with two inaccuracies corrected and marked.

Structured outputs are in `reports/tissue/audit/`. The formal report is [`phase_reports/phase_01_tissue_engine_audit.md`](phase_reports/phase_01_tissue_engine_audit.md).

Verification levels used below: **reproduced** (experiment rerun, numbers compared), **artifact** (saved outputs recomputed or cross-checked), **source** (code read, behaviour tested on synthetic data), **metadata** (GEO headers inspected).

---

# Part I. Phase 01 audit

## 1. Audit scope

TCGA-COAD development cohort (297 samples), its tabular and PyTorch benchmarks, Phase 1B statistical controls, the clinical stress test, SHAP and enrichment, and five zero-shot GEO cohorts. Liquid-biopsy code was not touched. No model was tuned or replaced, and no dataset was added.

## 2. Existing tissue architecture

`data/raw` (UCSC Xena files) -> `build_manifest` (clinical ∩ RNA ∩ methylation, Primary Tumor or Solid Tissue Normal) -> `data/interim/tissue/*.parquet` -> per-fold selection and models (`tabular.py`, `baseline.py`, `multimodal.py`, `clinical_stress_test.py`, `shap_analysis.py`) -> `external_gse*.py` (TCGA-fitted, applied once to each GEO cohort). The fold-safe selection code is duplicated across five modules by design (see `migration_audit.md`). `features/` is a docstring only. Files named in the Phase 01 brief that do not exist: `features/selection.py`, `features/transformation.py`, `evaluation/external_validation.py`, `explainability/feature_stability.py`, `explainability/patient_explanations.py`, `docs/methodology.md`. Their logic lives in the modules above (patient examples are in `shap_analysis.py`).

## 3. Sample alignment findings (Audit A, source + artifact, manifest rebuilt)

| Question | Result |
| :--- | :--- |
| Clinical records | 551 (551 unique IDs) |
| RNA samples | 329 (329 unique) |
| Methylation samples | 337 (337 unique) |
| RNA ∩ methylation | 299 |
| Clinical ∩ RNA ∩ methylation | 299 (278 Primary Tumor, 19 Solid Tissue Normal, 1 Recurrent Tumor, 1 Metastatic) |
| Manifest | 297 = 278 tumour (label 1) + 19 normal (label 0) |
| Recurrent and metastatic | Excluded by the `sample_types` filter (1 each); manifest contains only the two binary classes |
| ID normalisation | All 297 IDs are 15-character Xena sample IDs matched by exact string across the three files |
| Duplicates | 0 duplicate IDs in clinical, RNA header, methylation header or manifest; 0 repeated (donor, sample type) rows. Xena IDs are sample-level, so vial or aliquot duplicates cannot be separated further |
| Manifest reproducible | Yes. Rebuilding from the raw headers and clinical matrix gives an identical manifest |

The config paths (`data/raw/tissue/tcga_coad/...`) point at empty folders on this machine while the files are in `data/raw/{clinical,rna,methylation}`. The Phase 01 audit modules fall back to the legacy locations; the config was not changed because the data directory is user-owned and git-ignored.

## 4. Donor-level integrity (source + artifact)

* 281 donors for 297 samples. **16 paired tumour/normal donors, confirmed** (IDs listed in `sample_alignment_audit.json`). 19 donors contribute a normal sample, 3 of them without a tumour partner.
* 3 rows lack `bcr_patient_barcode` (`TCGA-5M-AAT5-01`, `TCGA-5M-AATA-01`, `TCGA-F4-6857-01`). The first-12-character fallback is used. No barcode disagrees with its sample-ID prefix, and no prefix maps to two groups.
* All tissue CV uses `StratifiedGroupKFold(5, shuffle, seed 42)` grouped by donor. Across the five folds: 0 donors shared between train and validation, every sample validated once, 0 paired donors split across folds. Validation folds contain only 3 or 4 normals each (59 to 61 samples).
* No sample-level splitting is used anywhere, so no donor-level defect exists in the splits.

## 5. Preprocessing leakage audit (Audit B)

| Experiment | Potential leakage | Evidence | Severity | Action |
| :--- | :--- | :--- | :---: | :--- |
| Tabular benchmark | Selection/imputation before the split | Selection and probe filtering run inside the fold loop on train indices. Seed-42 rerun reproduced the published OOF AUC and specificity with 0 difference, and per-fold selected genes and CpGs were identical to `selected_biomarkers_by_fold.json` | None detected | Test added |
| Baseline XGBoost | Same | Same fold-internal code, no tuning, threshold 0.5 | None detected | None |
| PyTorch late fusion | Early stopping, checkpoint choice, scaler on all data | No validation split, no early stopping, no checkpointing. Fixed 60 epochs; selection and `StandardScaler` fitted on train rows. Seed reset to 42 in every fold | None detected | Test added; single-seed limit noted |
| Clinical stress test | Stage/ID as feature; donor overlap | Stage defines labels only. Groups are donors. Task frames rebuilt from the OOF file matched labels exactly | None detected | CIs added |
| SHAP | Explaining training data | `TreeExplainer` on each fold's `X_val` | None detected | None |
| Phase 1 / 1B controls | Selection before CV | Selection and fitting rerun inside every fold and permutation. Phase 1B uses unshuffled, unseeded CV and hard-coded hyperparameters, unlike the main protocol | Low | Documented |
| External 450K (3 cohorts) | External labels or values in fitting | Missingness filter, imputer, variance filter, `SelectKBest` and models fitted on TCGA only, threshold 0.5. Probe set limited to probes present externally (label-free) | None detected | Test added |
| External RNA (2 cohorts) | Cohort statistics in normalisation | Per-sample z-score uses no cohort statistic. Gene set is the label-free intersection | None detected | Wording corrected |
| External model reporting | Best of 3 models chosen on external AUC | CSVs sorted by external AUC; README lists the top model | **Medium** | Requalified |
| Hyperparameters | Tuning on test folds | No search code. Fixed values copied from the original scripts | None detected | Noted as untuned |
| Batch correction | Technical batch | None applied (TCGA plate/site, GEO batch) | Low | Limitation |

Operation timing for every model path: imputation, variance filter, `SelectKBest` and (for the network and logistic regression) scaling all occur after the split and on training rows only. Tree models are not scaled. There is no dimensionality reduction. Methylation probe filtering (missingness above 20%) uses training rows only.

## 6. Cross-validation audit (Audit C)

Split method for every tissue benchmark: `StratifiedGroupKFold`, 5 folds, shuffled, `random_state=42`, groups = donor, stratified on tumour/normal. Class balance per validation fold: 55 to 57 tumours and 3 to 4 normals.

**Reproduction (full experimental).** `phase01_reproduction.py` repeated RF, XGBoost and logistic regression on RNA, methylation and early fusion for seeds 42, 43 and 44, saving every OOF probability. Seed 42 matches `reports/tabular_benchmark_summary.csv` (RF and XGBoost, all modalities) with 0.0000 absolute difference in OOF AUC and specificity.

Seed-42 OOF results at threshold 0.5 (TCGA-COAD, 278 tumours and 19 normals, 5-fold donor-grouped CV). Confusion counts are TN, FP, FN, TP.

| Modality | Model | TN/FP/FN/TP | Sens. | Spec. | Precision | Bal. acc. | ROC-AUC | PR-AUC | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RNA | RF | 19/0/0/278 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0020 |
| RNA | XGBoost | 17/2/0/278 | 1.0000 | 0.8947 | 0.9929 | 0.9474 | 0.9998 | 1.0000 | 0.0096 |
| RNA | Logistic reg. | 19/0/1/277 | 0.9964 | 1.0000 | 1.0000 | 0.9982 | 1.0000 | 1.0000 | 0.0023 |
| Methylation | RF | 19/0/0/278 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0023 |
| Methylation | XGBoost | 18/1/3/275 | 0.9892 | 0.9474 | 0.9964 | 0.9683 | 0.9989 | 0.9999 | 0.0136 |
| Methylation | Logistic reg. | 19/0/1/277 | 0.9964 | 1.0000 | 1.0000 | 0.9982 | 1.0000 | 1.0000 | 0.0015 |
| Fusion | RF | 19/0/0/278 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0019 |
| Fusion | XGBoost | 17/2/0/278 | 1.0000 | 0.8947 | 0.9929 | 0.9474 | 0.9998 | 1.0000 | 0.0100 |
| Fusion | Logistic reg. | 19/0/0/278 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0002 |

Recall equals sensitivity. LightGBM and the PyTorch model are in the historical tables (`tabular_benchmark_summary.csv`, `multimodal_pytorch_summary.json`: confusion `[[19,0],[2,276]]`); they were not rerun. Donor-level 95% CIs for every cell are in `model_evaluation_cluster_ci_phase01.csv` (for example XGBoost RNA specificity 0.8947, CI 0.7368 to 1.0; the RF and logistic-regression AUC CIs are 1.0 to 1.0).

**The benchmark is saturated.** Several models reach AUC 1.0 with 19 normals. It confirms there is no leakage-driven inflation that disappears under fold isolation, but it cannot rank models or modalities, and one normal moves specificity by 5.3 points.

**Confidence intervals.** `bootstrap_metric_cis` (Phase 1B) and `tissue_audit.py` resample individual samples, so the two samples of a paired donor are treated as independent. Only 32 of 297 samples are in pairs, so the effect is small, but the method is wrong in principle and the Phase 1 CI of `[1.0, 1.0]` is degenerate. **Corrected:** `cluster_bootstrap_metric_cis` resamples donors (1,000 replicates, replicates with one class discarded and counted). Historical CSVs are preserved.

**Permutation test.** 200 permutations, XGBoost on RNA, selection and fitting repeated inside each permutation, same seeded CV as the observed run (observed OOF AUC 0.99981).

| Null | Null AUC mean ± sd (max) | Permutations ≥ observed | p |
| :--- | :---: | :---: | :---: |
| Donor-structured (historical scheme) | 0.715 ± 0.070 (0.867) | 0/200 | 0.00498 |
| Global label permutation (new, chance-level) | 0.495 ± 0.096 (0.785) | 0/200 | 0.00498 |

The donor-structured null is a valid test under restricted exchangeability, but about half of the 16 paired normals keep their true label, so it is not centred on 0.5 and a p-value from it must not be read as "AUC above chance". The global null is centred on 0.5. Both p-values sit at the floor `1/201`, so the resolution is 0.005 and the only supported statement is "no null AUC reached the observed value". The earlier 20-permutation run (p = 0.0476) is resolution-limited and is superseded.

**Seed and fold stability (seeds 42, 43, 44).** RF and logistic regression: AUC 1.0000 and specificity 1.0 for every modality and seed (fusion and RNA logistic regression included). XGBoost: AUC 0.9985 to 0.9998, specificity 0.8947 (RNA, fusion) or 0.9474 (methylation) in all three seeds, so it misclassifies 1 to 2 of the same 19 normals regardless of split.

## 7. External validation audit (Audit D, source + metadata + duplicate check, not rerun)

| GEO cohort | Samples | Platform | Label quality | Overlap audit | Validation type | Status |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| GSE42752 | 63 | GPL13534 (450K) | 22 tumour, 41 normal (22 patient-matched, 19 cancer-free). Paired | No TCGA strings; no near-duplicate beta vectors | Zero-shot | Independent by checks done |
| GSE48684 | 147 | GPL13534 (450K) | 64 CRC (I 3, II 18, III 19, IV 24), 42 adenoma, 41 normal | No TCGA strings; no near-duplicates | Zero-shot | Independent by checks done |
| GSE193535 | 108 | GPL13534 (450K) | 54 CRC + 54 paired adjacent normal | No TCGA strings; no near-duplicates | Zero-shot | Independent; threshold does not transfer |
| GSE44076 | 246 | GPL13667 (Affy U219) | 98 tumour (IIA 90, IIB 8), 98 distant normal (same donors), 50 healthy | No TCGA strings; healthy donors disjoint from tumour donors | Zero-shot after unsupervised per-sample z-score | Independent; narrow spectrum |
| GSE39582 | 585 | GPL570 (Affy U133+2) | 566 tumour (stage 0:4, 1:33, 2:264, 3:205, 4:60), 19 non-tumoral | No TCGA strings | Zero-shot after unsupervised per-sample z-score | Independent; normals confounded by extraction method |

Frozen workflow, verified in code: TCGA fits all imputation, filtering and selection and every model; the external cohort is only transformed and scored once; threshold is fixed at 0.5. There is no model adaptation or external retraining. The two RNA cohorts use per-sample z-scoring and probe-to-gene median collapse, which are unsupervised and use no cohort statistic, so they are zero-shot **after harmonisation** and should not be called plain zero-shot. The methylation cohorts have no harmonisation at all.

Overlap: GEO metadata contains no TCGA identifiers. For the four 450K datasets, 5,000 random probes were compared for every cross-cohort sample pair. The closest cross-cohort pair differs by a mean 0.044 beta (TCGA vs GSE48684), against 0.022 to 0.032 for the closest distinct samples inside one cohort, and no pair falls under the 0.005 duplicate threshold. This rules out re-deposited identical data. It cannot prove that no participant appears in two studies, because TCGA and GEO share no identifier. The RNA cohorts (different array platform from TCGA RNA-seq) were checked by metadata and study provenance only.

Findings that change interpretation:

* **Model choice on external labels.** Each external CSV is sorted by external AUC and the README showed the top model. Ranges over the three models (fixed threshold 0.5): GSE42752 AUC 0.980 to 0.992 (specificity 82.9% to 95.1%); GSE48684 CRC 0.987 to 0.995 and adenoma 0.975 to 0.987; GSE193535 AUC 0.877 to 0.917 with specificity **3.7% to 81.5%**; GSE44076 0.998 to 1.000; GSE39582 0.998 to 0.9996 (specificity 94.7% to 100%).
* **GSE39582 normals** all used RNA extraction 'E3' (17) or blank (2), and no tumour did, so label is perfectly confounded with extraction method. Specificity 19/19 has a Wilson lower bound of 83.2%.
* **GSE44076** contains only stage II microsatellite-stable tumours; healthy donors are younger (62.5 vs 70.5 years) and more often female (46% vs 28%).
* **Pairing.** GSE44076 (98), GSE193535 (54) and GSE42752 (22) are paired designs. Per-sample predictions were never saved, so donor-level CIs cannot be produced without a rerun. Sample-level Wilson intervals in `external_validation_audit.json` are labelled as such.
* **High AUC.** AUC near 1.0 on GSE44076 and GSE39582 is plausible for frozen bulk tumour against mucosa and no leakage path was found. It is a tissue-level result, not evidence of screening performance.

## 8. Multimodal model audit (Audit E, reproduced)

* Modalities are aligned by exact sample ID in manifest order, so the same samples and donors are used in every modality. No sample has a missing modality because the manifest requires both, and no imputation across modalities exists.
* Selection is modality-specific (200 genes, 200 CpGs per fold). Fusion is early (concatenation) for the tree models and logistic regression, and late (two encoders) for the network. Scaling is per feature, so each modality is scaled independently.
* Single-modality baselines exist for all tabular models. The PyTorch model has no single-modality counterpart.
* **Fusion gives no measurable gain** (paired donor-bootstrap, seed 42): XGBoost fusion minus RNA ΔAUC 0.0000 (CI -0.0000 to 0.0000), minus methylation +0.0009 (CI -0.0007 to 0.0038). RF and logistic regression ΔAUC 0.0000. Seeds 43 and 44 give ΔAUC between -0.0011 and +0.0006. Fusion XGBoost has lower balanced accuracy than methylation-only by 0.017 to 0.028 because it misclassifies more normals. RNA-only is the simpler model with equal or better performance, so fusion is not supported as an improvement.
* Feature stability: RNA 152, 152 and 151 genes were chosen in all five folds for seeds 42, 43, 44 (141 in every seed), mean pairwise fold Jaccard 0.74 to 0.76. CpGs: 130, 140, 137 (123 in every seed), Jaccard 0.66 to 0.70. The published counts (152 genes, 130 CpGs) reproduce.

## 9. Clinical stress-test audit (Audit F, artifact; not rerun)

* Stage groups come from `pathologic_stage`: 150 early (I-II) and 116 late (III-IV) tumours, 12 unknown (9 missing, 3 `[Discrepancy]`) excluded. Raw counts: I 43, II 107, III 78, IV 38. Grouping by donor, stage not used as a feature, and the label reconstruction matched the saved OOF file exactly.
* Threshold fixed at 0.5. Hyperparameters fixed.
* Donor-level CIs (new): Early vs Normal, RF: AUC 1.0 (CI 1.0 to 1.0), 19/19 normals, 150/150 tumours. XGBoost: specificity 18/19 = 0.9474 (CI 0.8234 to 1.0). Late vs Early, RF: AUC 0.7226 (CI 0.6567 to 0.7773), sensitivity 75/116, specificity 103/150, balanced accuracy 0.667. XGBoost: AUC 0.7022 (CI 0.6380 to 0.7604).
* **Not evaluated:** Stage I, II, III or IV against normal separately, and any Stage III-IV tumour against normal. The statement "tumour-vs-normal separation holds" is supported for Stage I-II only. The 19 normals are shared across tasks and appear 3 to 4 per validation fold.
* Paired tumour/normal samples are always in the same fold. All tasks are retrospective, enriched case-control comparisons of resected bulk tissue and are **not population-screening validation**. No clinical covariates (age, sex, MSI, site) are modelled or adjusted for.

## 10. XAI audit (Audit G, source + artifact)

| Check | Result |
| :--- | :--- |
| SHAP on held-out data | Yes. `TreeExplainer` on each fold's validation rows, fixed hyperparameters, no preceding model selection |
| Stability | 152 genes and 130 CpGs selected in all five folds; reproduced (Section 8). Rankings average SHAP only over folds that selected the feature |
| Feature mapping | CpG to gene via Xena `illuminaMethyl450_hg19_GPL16304_TCGAlegacy` (hg19). Build is in a docstring and the provenance audit (`mapping_provenance_audit.md`), not in output files |
| Correlated features | Features come from univariate F-tests and are not decorrelated. SHAP splits credit among correlated features, so single-gene rankings are not independent effects |
| Pathway background | Main run uses the default Enrichr genome-wide background. A platform-matched background rerun (Phase 6) kept 3/3 tissue terms, so the result is not an artifact of background choice |
| Multiple testing | Enrichr Benjamini-Hochberg adjusted P; only RNA stable genes gave FDR < 0.05 (3 terms) |
| Patient-level explanations | `shap_patient_examples.json` holds one tumour and one normal from fold 1, with a probability and no uncertainty estimate |

Meaning of each quantity: SHAP is **predictive feature importance** for a specific model. Selection by F-test is a **statistical association** with tumour vs normal tissue. Pathway terms are a **biological interpretation** of those gene lists, driven by tissue composition (epithelium vs stroma, tumour purity). None of it is causal evidence that a gene or CpG drives CRC.

## 11. Critical scientific issues

No Critical or High defect was found: no leakage path, no donor overlap, no sample-level split. Eight Medium findings affect how results may be described:

1. Sample-level bootstrap (fixed with donor bootstrap).
2. Non-chance donor-structured permutation null, and a 20-permutation p floor (fixed with global null, 200 permutations).
3. External best-model reporting on external labels (requalified).
4. GSE39582 normals perfectly confounded with extraction method.
5. Saturated internal benchmark.
6. No evidence that fusion helps.
7. Stress test lacks per-stage and late-stage-vs-normal comparisons.
8. No donor-level CI for paired external cohorts.

Low findings: unnamed model and wrong scaler statement in the old audit text (fixed here), config paths versus actual data layout, single-seed network, duplicated Phase 1B code, no batch correction, participant-level overlap not provable.

## 12. Corrective actions

* Added `cluster_bootstrap_metric_cis`, `compute_full_metrics`, `resample_clusters` (`evaluation/confidence_intervals.py`) and `permute_labels_global` (`evaluation/permutation_tests.py`). Old functions are unchanged.
* Added audit tooling: `evaluation/tissue_sample_audit.py`, `external_cohort_audit.py`, `phase01_reproduction.py`, `phase01_permutation.py`, `phase01_analysis.py`, `phase01_audit_artifacts.py`.
* Added 21 regression tests (`tests/test_tissue_phase01_audit.py`).
* Corrected README and this document (see Part II annotations).

## 13. Remaining limitations

* 19 normals (16 paired donors) in TCGA-COAD; external normals are small or confounded.
* No external rerun, no donor-level external CIs, no external-cohort calibration analysis.
* PyTorch model was not rerun, uses one seed and has no single-modality baseline.
* No stage-specific normal comparisons, no covariate adjustment, no batch correction.
* Bulk tissue only. Nothing here supports a blood-based or screening claim.
* Hyperparameters are untuned defaults of unknown origin.
* Participant-level overlap between GEO cohorts and TCGA cannot be excluded from identifiers.

## 14. Revised status

Tissue engine: `implemented`, audited, **not `validated`**. Appropriate independent validation exists only as retrospective tissue evaluation with the limits above.

---

# Part II. Historical Phase 1 audit (kept for traceability)

Original text (Phase 1, `reports/tissue/phase1_audit_summary.json`), with two corrections.

## 1. Split integrity and paired-donor audit
- **Cohort:** `TCGA-COAD` (`297` samples: `278` tumour, `19` normal; `281` unique donors).
- **Paired donors:** All `16` paired tumour/normal donors are grouped by `bcr_patient_barcode` under 5-fold `StratifiedGroupKFold` (`fold_donor_overlap_count = 0`). *Verified in Phase 01.*
- **Fold isolation:** `SimpleImputer`, `VarianceThreshold` and `SelectKBest` are fitted strictly inside each training fold across `baseline.py`, `tabular.py`, `multimodal.py` (PyTorch) and `clinical_stress_test.py`. *[Corrected in Phase 01: the original text also listed `StandardScaler` for all four modules. A scaler exists only in `multimodal.py` and in the logistic regression of `tissue_audit.py`; the tree models are not scaled. Fold isolation itself was verified.]*

## 2. Calibration, specificity uncertainty and permutation testing
- **Internal OOF RNA ROC-AUC:** `1.0` (`95%` bootstrap CI `[1.0, 1.0]`). *[Corrected in Phase 01: this is RNA-only logistic regression from `tissue_audit.py`, not the XGBoost of Phase 1B (AUC 0.9992). The CI resamples samples and is degenerate, see Section 6.]*
- **Calibration:** `Brier = 0.0023`, `ECE = 0.0050` (`n = 297`).
- **Specificity uncertainty:** `19/19` (`100%`, Wilson `95%` CI `[0.8318, 1.0]`). Each error shifts specificity by `5.26%`.
- **Patient-aware permutation (`N = 200`):** observed `1.0` cleared all `200` permutations (`max_null_auc = 0.8537`, `p = 0.00498`). *[Requalified in Phase 01: the null is the donor-structured scheme, whose mean AUC is about 0.72, not 0.5. p is at the `1/201` floor. See Section 6.]*

## 3. External GEO cohort independence
All five cohorts were evaluated with preprocessing fitted on `TCGA-COAD` and a fixed threshold of `0.5`. *Verified in Phase 01 (Section 7). The RNA cohorts are zero-shot after unsupervised per-sample z-scoring.*

## 4. Scope and transferability limitations
- **Tumour vs normal tissue is not population screening.**
- **Tissue-to-blood divergence:** comparison against `GSE174302` plasma cfRNA showed no stable overlapping genes (Fisher `p = 0.857`) and no shared FDR-significant pathways. Tissue biomarkers should not be assumed to transfer to liquid biopsy.
