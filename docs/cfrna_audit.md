# cfRNA audit: GSE174302 confounding and validation

Branch `phase-02/cfrna-validation`, base commit `af1c712`. Machine-readable outputs are in `reports/liquid_biopsy/cfrna/audit/`. The formal report is [`phase_reports/phase_02_cfrna_validation.md`](phase_reports/phase_02_cfrna_validation.md). The earlier audit ([`cfrna_confounding_audit.md`](cfrna_confounding_audit.md)) is kept as history and is corrected here.

**Verdict.** The historical CRC-vs-healthy AUC of 0.9513 reproduces exactly, but it is not evidence of a disease signal. Most of it comes from separating CRC samples from healthy samples collected at other hospitals. Against healthy samples from the same hospital the AUC is 0.81, with a wide interval, and age and other metadata are not excluded as explanations. No centre-held-out or donor-grouped validation is possible in this dataset. Status: `internally_evaluated`.

Evidence levels: **reproduced** (rerun and compared), **parsed** (source files read directly), **source** (code read and tested on synthetic data).

## 1. Cohort and metadata (parsed)

230 plasma samples, GPL20795, HiSeq X Ten, hg38 and GENCODE v27, one extraction protocol. Disease is stated in three places (sample characteristics, description text, title prefix) and all three agree for 230 of 230 samples. This shows consistency, not clinical correctness: no diagnosis date, histology, stage or screening status is given.

Centre is not a field. It appears only in the free-text description as `Provided by <hospital>`, present for all 230 samples. This is the only source used. Nothing was inferred.

| Disease | PKU1H | SWH | SMMU | EHBSH | NCLC | CAMS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Colorectal cancer | **54** | 0 | 0 | 0 | 0 | 0 |
| Healthy donor | 19 | 24 | 3 | 0 | 0 | 0 |
| Esophagus | 23 | 0 | 0 | 0 | 0 | 8 |
| Liver | 0 | 8 | 0 | 3 | 16 | 0 |
| Lung | 35 | 0 | 0 | 0 | 0 | 0 |
| Stomach | 37 | 0 | 0 | 0 | 0 | 0 |

PKU1H is Peking University First Affiliated Hospital and SWH is Southwest Hospital. **All 54 CRC samples come from one centre, and 19 of the 46 healthy samples come from the same centre.** The earlier statement that CRC and healthy samples come from different centres is partly wrong, and the statement that centre and disease "cannot be disentangled" overstated the problem. They can be disentangled only within PKU1H.

Other metadata findings:

* **Title tags are not centres.** The title tag is missing for 128 PKU1H samples including all 54 CRC, and the tag `ShH` maps to two different providers. The title prefix encodes the disease itself (`CRC-`, `NC_`).
* **Library kit.** 13 of 100 CRC and healthy samples used a non-standard library method (3 CRC, 10 healthy).
* **Age.** CRC mean 65.4, healthy 55.4 (p = 7.6e-5). Within PKU1H alone the difference persists (p = 0.005). Sex does not differ (Fisher p = 0.31).
* **Identifier format.** All CRC titles have a 7-digit number. Healthy PKU1H samples are 11 with 7 digits and 8 with 2 digits. Batch is not documented, so this is an unexplained subgroup.
* **Donors.** No donor or patient identifier exists. BioSample, SRA experiment, GSM and title are all unique, and no prefix-tag-number triple repeats. This cannot show that no patient contributed two samples. Two CRC titles (`CRC-2384058`, `CRC-2399129`) also occur in GSE186607, which suggests CRC numbers are hospital patient identifiers shared across studies. They were not used to infer donors. **Donor-level independence is unresolved.**
* Interim manifest, matrices and SOFT file agree on the sample set and disease labels.

## 2. Baseline reproduction (A, reproduced)

mRNA-only logistic regression, 5-fold sample-level `StratifiedKFold`, seed 42, n = 100 (54 CRC, 46 healthy). The AUC matches the published value to better than 1e-6.

| Metric (threshold 0.5) | Value | 95% CI (sample-level bootstrap) |
| :--- | ---: | :--- |
| ROC-AUC | 0.9513 | 0.910 to 0.982 |
| PR-AUC | 0.962 | 0.927 to 0.986 |
| Sensitivity | 0.926 (50/54) | 0.855 to 0.983 |
| Specificity | 0.804 (37/46) | 0.676 to 0.913 |
| Precision | 0.847 | 0.746 to 0.935 |
| Balanced accuracy | 0.865 | 0.789 to 0.928 |
| F1 | 0.885 | 0.815 to 0.941 |
| Brier | 0.096 | 0.065 to 0.130 |

Confusion matrix [TN, FP, FN, TP] = [37, 9, 4, 50]. The split is sample-level, not donor-grouped and not centre-independent.

Two qualifiers on the headline:

* **Seed.** Over 11 CV seeds the AUC is 0.931 mean (0.917 to 0.951). Seed 42 is the best of them.
* **Configuration choice.** 12 model and feature-set combinations were scored on the same folds. AUC ranges from 0.761 to 0.951 (median 0.895), and the headline is the maximum.

## 3. Metadata-only negative controls (B, reproduced)

Logistic regression on non-expression information only, CRC vs healthy, n = 100, same folds.

| Control | AUC | 95% CI |
| :--- | ---: | :--- |
| Title has tag (historical "prefix/centre-tag") | 1.000 | 1.0 to 1.0 |
| Title prefix (CRC vs NC) | 1.000 | 1.0 to 1.0 |
| Identifier digit length | 0.860 | 0.766 to 0.937 |
| Centre (explicit provider) | 0.761 | 0.655 to 0.857 |
| Age and sex | 0.698 | 0.593 to 0.793 |
| Sequencing depth (library size, mRNA fraction) | 0.666 | 0.541 to 0.780 |
| Library kit | 0.515 | 0.390 to 0.631 |
| Centre + library + age + sex | 0.864 | 0.783 to 0.927 |
| Expression technical summary (historical) | 0.679 | 0.553 to 0.795 |

* The 1.0 results are **identifier leakage**: the title encodes the label. They are not a centre effect. The expression model never receives titles, prefixes or manifest columns.
* Metadata alone reaches AUC 0.86, against 0.93 to 0.95 for expression. A large part of the apparent signal is available without any expression data.
* Centre alone gives 0.76. This is the expected score for a rule "PKU1H means CRC" given 19 of 46 healthy samples share that centre.

## 4. Healthy-only centre prediction (C, reproduced)

Healthy samples only, expression only, no disease involved.

| Task | n (positive / negative) | AUC | Permutation null (mean, max; 200) | p |
| :--- | :--- | ---: | :--- | ---: |
| PKU vs ChQ (title tags, historical) | 19 / 21 | 1.000 | 0.49, 0.72 | 0.005 |
| PKU1H vs SWH (provider) | 19 / 24 | 1.000 | 0.51, 0.73 | 0.005 |

The expression matrix identifies the collection centre perfectly in both definitions, in every one of 11 seeds. Library kit, age and sex cannot predict it (AUC 0.42 and 0.47), so the effect is not the library kit. 6,295 of 14,709 mRNA features differ between these two healthy groups at FDR below 0.05. p = 0.005 is the floor for 200 permutations.

## 5. Within-centre disease classification (D, reproduced)

| Task | n (pos / neg) | AUC (seed 42) | 95% CI | Over 11 seeds | Null mean, max | p |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: |
| **D1 PKU1H, CRC vs healthy** | 54 / 19 | **0.809** | 0.672 to 0.932 | 0.81 (0.78 to 0.83) | 0.50, 0.70 | 0.005 |
| D2 same, standard library kit only | 51 / 15 | 0.784 | 0.617 to 0.924 | 0.78 | 0.49, 0.73 | 0.005 |
| D3 same, healthy limited to 7-digit IDs | 54 / 11 | 0.761 | 0.591 to 0.921 | 0.75 | 0.48, 0.74 | 0.005 |
| D4 healthy PKU1H, 7-digit vs 2-digit IDs | 11 / 8 | 0.750 | 0.500 to 0.989 | 0.74 | 0.50, 0.92 | 0.090 |
| D5 historical: **liver** cancer vs healthy, ChQ | 8 / 21 | 0.524 | 0.258 to 0.780 | 0.54 | 0.48, 0.82 | 0.378 |
| D6 liver cancer vs healthy, provider SWH | 8 / 24 | 0.563 | 0.333 to 0.771 | 0.52 | 0.49, 0.76 | 0.373 |
| D7 context: esophageal cancer vs healthy, PKU1H | 23 / 19 | 0.858 | 0.711 to 0.977 | 0.88 | 0.49, 0.76 | 0.005 |

* **D1 is the only valid CRC-vs-healthy comparison with centre held constant**, and PKU1H is the only centre eligible (54 CRC, 19 healthy). At threshold 0.5: sensitivity 0.889 (48/54, CI 0.79 to 0.96), specificity 0.632 (12/19, CI 0.40 to 0.86), balanced accuracy 0.76. At 95% specificity, strict sensitivity is 0.09.
* **The historical 0.5238 is reproduced exactly (D5) but it is liver cancer, not CRC.** It has 8 positives and a CI of 0.26 to 0.78. It is uninformative about CRC and does not show that disease signal is absent.
* D1 stays above chance in the permutation test and in sensitivity analyses D2 and D3, but the sample is small and the controls are few.
* D4 hints at structure inside the 19 healthy PKU1H samples that tracks identifier format (AUC 0.75, p = 0.09). It is not significant, but it means these controls may not be homogeneous.
* D7: esophageal cancer also separates from the same 19 healthy samples (0.86). A generic cancer-vs-control difference, or a systematic difference between the PKU1H controls and patients, would give this result as well. The data cannot distinguish them.
* **Age is not excluded.** Inside PKU1H, non-expression controls on the same 73 samples reach AUC 0.683 (age alone, CI 0.54 to 0.82), 0.644 (age and sex), 0.603 (identifier digit length), 0.540 (library kit), 0.510 (depth), and 0.677 (all of these together, seed-average 0.725). Expression (0.81) is higher, but the intervals overlap and no age-adjusted model was fitted.

## 6. Leave-one-centre-out (E): not feasible

Holding out PKU1H leaves zero CRC samples to train on. Holding out any other centre leaves zero CRC samples to test on. The same holds under the title-tag definition (all CRC share the value "none"). Zero of six folds can be evaluated. No random or sample-level split was substituted.

## 7. Centre-aware evaluation designs (F, reproduced)

| Design | AUC | Valid claim |
| :--- | ---: | :--- |
| Sample-level `StratifiedKFold` on disease (historical) | 0.951 | Internal, sample-level. Not donor-grouped, not centre-independent |
| Stratified on disease × centre | 0.945 (over seeds 0.936) | Same, folds keep the centre mix |
| Same baseline OOF, CRC vs **same-centre** healthy (PKU1H, 19) | 0.883 (0.796 to 0.952) | Centre-controlled, trained with all centres |
| Same baseline OOF, CRC vs healthy at SWH (24) | 0.999 (0.995 to 1.0) | Centre effect plus disease |
| Same baseline OOF, CRC vs healthy at SMMU (3) | 1.000 | n = 3 |
| Train and test within PKU1H only | 0.809 | Centre held constant |
| Donor-grouped | not available | no donor identifier |
| Centre-held-out | not available | section 6 |

The model separates CRC from other-centre healthy samples almost perfectly and from same-centre healthy samples much less well. The gap between 0.999 and 0.883 (or 0.809 when trained within the centre) is the centre contribution.

## 8. Leakage and evaluation audit

Full table in `leakage_audit.json`. Summary:

| Check | Result | Severity |
| :--- | :--- | :--- |
| Selection, scaling, model fitted inside folds | Yes (`cfrna_model.run_cv_task`); rerun matches to 1e-6; tests added | None detected |
| Normalisation | Per-sample log1p CPM; no cross-sample parameter | None detected |
| Sparse-feature filter (≥ 10% non-zero) | Computed on all 230 samples, label-free | Low |
| Hyperparameter tuning | None exists | None detected |
| Disease label leaking through identifiers | Title encodes label (AUC 1.0); not used by the model | None for the model |
| Headline chosen among 12 configurations and the best seed | Selection optimism | Medium |
| Negative-control naming | "Prefix/centre-tag" is a label channel, and the 0.5238 check was liver cancer | Medium |
| Biomarker table statistics | Mann-Whitney p-values on all samples, unadjusted, post-selection; table feeds pathway and evidence work | Medium |
| Donor or duplicate samples across folds | Cannot be excluded; no donor identifier | Medium |
| Batch, centre, age adjustment | None | Medium |
| Sensitivity at 95% specificity | Historical percentile shortcut reaches only 93.5% specificity with 46 negatives. Values change for XGBoost (0.90 target: 0.667 vs strict 0.574) and LightGBM (0.95 target: 0.574 vs 0.519); logistic regression is unchanged at 0.796 | Low |
| Plasma explanations | Held-out data, but evidence tiers beside them come from the all-sample table | Low |

Corrective actions: a strict ROC-based sensitivity function, provider-based centre assignment, fold-isolated centre-aware evaluation, and 30 regression tests including a control showing that selection before CV inflates a noise AUC by more than 0.15. Historical code and results are unchanged.

## 9. Feature interpretation (reproduced, descriptive)

Tests: Mann-Whitney on log1p CPM with Benjamini-Hochberg FDR across 14,709 mRNA features, on all available samples. These are not fold-internal and are low powered (19 and 24 healthy samples), so "not centre-associated" does not mean unaffected.

| Contrast | Features with q < 0.05 |
| :--- | ---: |
| CRC vs all healthy | 7,020 |
| CRC vs healthy at PKU1H (centre held constant) | 1,951 |
| Healthy PKU1H vs SWH (centre effect) | 6,295 |

* The CRC-vs-all-healthy effect sizes correlate with the centre effect at Spearman **0.84**. The within-PKU1H CRC effect correlates with the centre effect at **0.01**.
* **All 110 features selected in all five folds are centre-associated** (q < 0.05), against 43% of all features. Only 65% of them are disease-associated within PKU1H.
* Share of absolute held-out log-odds contribution: 47% centre-associated only, 49% associated with both, 4% disease-within-centre only, 0% neither.
* The 110 stable features and the 61 features stable in a within-PKU1H model share **zero** features. The top stable genes by effect size (`ALB`, `MT-ND1`, `MT-ND2`, `JAM3`, `PDE5A`) have centre effects of 3.1 to 3.7 log units, against within-centre CRC effects of 0.03 to 0.8 log units (q from 0.07 to 0.78, none significant). Four stable genes stay associated within centre at q < 0.05 (`SLC2A1`, `CCL14`, `DEFA1B`, `SPTA1`); their within-centre effects are about 0.8 to 1.1 log units, in the same direction as their centre effects (1.4 to 1.8 log units), so they are not cleanly separable from centre either. All rows are in `stable_features_confounding.csv`.
* Stability: 100 to 116 features are selected in all five folds per seed, and 85 in every one of 11 seeds. The set is stable, which is consistent with a stable technical signal and does not argue for biology.
* Annotation: symbols come from GENCODE v27 shipped with the matrix. 56 mRNA features share a symbol with another feature and 384 are clone-based names. Of the 110 stable features, 4 have unreliable symbols. No re-annotation was attempted.

None of this supports calling any feature a CRC biomarker. Coefficient or SHAP importance describes one regularised model. The top-ranked features are dominated by centre differences, and no causal statement is supported.

## 10. Scientific status: `internally_evaluated`

Basis: a valid sample-level internal evaluation exists, namely the within-centre analysis (AUC 0.81, interval 0.67 to 0.93, above a 200-permutation null). Limitations are severe and documented: one centre holds all CRC, the controls at that centre number 19, age and identifier-format differences are unresolved, no donor identifier exists, centre-held-out validation is impossible, and nothing external has been run.

Not claimed: `externally_validated`, a validated CRC biomarker, screening or clinical readiness. The 0.9513 is a reproducible, centre-inflated internal figure.

## 11. Remaining limitations and blockers

* Disease and centre cannot be separated beyond a single centre and 19 controls. A different cohort with CRC at several centres is required (candidate `GSE186587`, outside this phase).
* Donor-level independence cannot be established; all intervals and permutation p-values are sample-level and assume exchangeability.
* No age-adjusted model, no batch correction, no batch field.
* Permutation p-values are floored at 0.005.
* All results are retrospective, unadjusted and from one study; none supports screening claims.
