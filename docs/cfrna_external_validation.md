# cfRNA external validation: GSE186587

Branch `phase-03/cfrna-external-validation`, base commit `68d6205` (tag `v0.4.0-phase-02`). Machine-readable outputs are in `reports/liquid_biopsy/cfrna/external_validation/gse186587/`. The formal report is [`phase_reports/phase_03_cfrna_external_validation.md`](phase_reports/phase_03_cfrna_external_validation.md).

**Outcome: partial generalisation, not established as independent validation.** A model trained only on GSE174302 keeps discrimination on GSE186587 (AUC 0.75, 95% CI 0.65 to 0.84), but the result does not clearly exceed age alone, the external cohort comes from the same hospital as the discovery CRC samples, and disease label is almost fully confounded with an undocumented title group. No claim of screening readiness or a validated biomarker follows.

Evidence levels: **read** (source files parsed directly), **run** (experiment executed and checked).

## 1. What GSE186587 is (read)

* A subseries of SuperSeries GSE186607. Matrix: `GSE186587_multi_omics_longRNA_featurecount_intron_spanning.txt.gz`, 121,351 features × 127 samples, integer counts, no missing values. The series record carries no sample entries, so sample metadata come from the parent SuperSeries SOFT file.
* **It is plasma cfRNA:** total RNA, RNA-Seq, plasma, SMARTer Stranded Total RNA-Seq Pico kit, HiSeq X Ten, hg38 with GENCODE v27 and featureCounts. Sibling subseries (MeDIP-seq, DNA-CNV, miRNA, tissue RNA, PBMC RNA) are different assays and were not used.
* 127 samples: **41 CRC, 50 healthy, 36 stomach cancer**. Disease is stated in the title and the free-text description, and they agree for 127 of 127. Stomach samples are outside the CRC-vs-healthy question and were excluded. All samples come from Peking University First Affiliated Hospital.
* **The series text disagrees with the records.** It says 44 CRC, 36 stomach and 81 healthy. The records and matrix hold 41, 36 and 50. The records were used. The difference is unexplained.
* No patient identifier exists. Titles are serial numbers (`CRC-PKU-10-pico`). 47 of the 91 CRC and healthy samples carry `mix` in the title (3 CRC, 44 healthy). Each has its own age and sex, so they are not treated as pooled samples, but the meaning of `mix` is undocumented.
* No batch, collection date or quality field exists.

Readiness decision: **ready for a frozen-model evaluation**, with these limitations. It cannot test generalisation across centres.

## 2. Independence from GSE174302 (run)

* **Historical note corrected.** `CRC-2384058` and `CRC-2399129` were recorded as overlapping donors to exclude from GSE186587. They appear in the SuperSeries as tissue samples (`CRC-2384058-T`, `-N`; subseries GSE211831), not in GSE186587. No GSE186587 sample is removed by that note.
* Repository accessions: 0 shared GSM, BioSample, SRA or title.
* Identifier schemes do not link: GSE174302 CRC titles carry 7-digit hospital numbers, GSE186587 titles carry serial numbers. Identifier matching cannot show or exclude shared patients.
* Data-level check on 14,709 shared features: the best raw-count match between any external and discovery sample is 10% of features (median of best 6%). A re-deposited library would match near 100%.
* Tiers: **0 confirmed, 0 probable, 1 possible** (best cross-cohort correlation 0.9963, just above the 0.9924 ceiling set by distinct samples inside either cohort), 126 none identified. The possible sample was removed only in a sensitivity analysis.
* Age and sex coincide with some discovery sample for 18 of 41 external CRC (44%) and 30 of 50 healthy (60%), against chance proxies of 57% and 37% among different discovery people. This is not evidence of overlap.

Conclusion: independent by accession and by the duplicate check. **Patient-level independence is unresolved**, and the cohorts are not independent by centre: same hospital, laboratory, kit and pipeline.

## 3. Feature compatibility (run)

* All 14,709 discovery mRNA features (the historical best feature set) match an external row by versioned Ensembl ID. 0 unmapped, 0 duplicates, 0 lost. Discovery circRNA, lncRNA and other retained classes (23,386 features) are not used by design.
* **Same ID does not mean same measurement.** The reported feature length is identical for only 1,390 of 14,709 genes. The external length is larger for most (median ratio 1.28, 90th percentile 1.95, Spearman 0.91). The counted region differs.
* Despite that, gene-mean expression agrees: Pearson 0.998 across genes, mean offset +0.12 log units, median mRNA counts per sample 1.33 M vs 1.86 M, and the mRNA share of total counts is 0.94 in both.
* **Normalisation.** The historical discovery normalisation divides by a library size summed over all 38,095 retained features. That cannot be reproduced externally, so both cohorts use one new rule: log1p(CPM) with library size summed over the shared mRNA genes of that sample. No cohort statistic enters. The frozen models are trained on discovery data under this rule. Their discovery estimates are 0.951 (all-centre) and 0.808 (within-centre), essentially the historical 0.951 and 0.809.
* No batch correction and no transformation fitted on combined data.

## 4. The frozen pipeline (run, committed before any external prediction)

Commit `9bce5f8`. Architecture for both models: variance filter (1e-4), `SelectKBest(f_classif, k=200)`, standard scaler, logistic regression (alpha 10, balanced class weights), seed 42. Parameters are stored as plain JSON (`models/liquid_biopsy/cfrna/gse174302_frozen_models.json`, sha256 in the manifest) and predictions look features up by identifier.

| Model | Training samples | Role |
| :--- | :--- | :--- |
| `within_centre_PKU1H` | 54 CRC + 19 healthy from PKU1H | **Primary**, designated from Phase 02 evidence before any external prediction |
| `all_centre_baseline` | 54 CRC + 46 healthy, all centres | Secondary, pre-specified |

The primary was chosen because the all-centre model's signal is mostly a centre effect (Phase 02) and every external sample comes from the CRC hospital. Both are evaluated once and both are reported. Decision threshold: **fixed 0.5**, the repository default, not tuned. A secondary threshold from discovery out-of-fold predictions at 95% specificity is also reported.

The external cohort contributed only its list of feature identifiers. The evaluation stage was executed three times with the same frozen files. The first run produced the results below. Two reruns added descriptive controls and the summary file, and reproduced the predictions and the primary and secondary metrics exactly (compared programmatically). The evaluation stage verifies the artifact, parameter and configuration checksums and requires the frozen files to be committed and unchanged, otherwise it stops.

## 5. External results (run, n = 91: 41 CRC, 50 healthy)

Sample-level 95% bootstrap intervals (no donor identifier exists, so each sample is its own cluster by assumption). Threshold 0.5.

| Metric | Primary (within-centre) | Secondary (all-centre) |
| :--- | :--- | :--- |
| ROC-AUC | **0.748** (0.645 to 0.844) | 0.827 (0.746 to 0.911) |
| PR-AUC | 0.666 (0.525 to 0.822) | 0.802 (0.684 to 0.908) |
| Sensitivity | 0.732, 30/41 (0.581 to 0.865) | 0.829, 34/41 (0.711 to 0.943) |
| Specificity | 0.680, 34/50 (0.556 to 0.808) | 0.580, 29/50 (0.432 to 0.729) |
| Precision | 0.652 | 0.618 |
| Balanced accuracy | 0.706 (0.613 to 0.802) | 0.705 (0.613 to 0.796) |
| F1 | 0.690 | 0.708 |
| Brier / ECE | 0.234 / 0.176 | 0.189 / 0.179 |
| Confusion [TN, FP, FN, TP] | [34, 16, 11, 30] | [29, 21, 7, 34] |
| Discovery internal AUC (same pipeline) | 0.808 | 0.951 |

* The primary result is the left column. The secondary model scoring higher on AUC does not change the designation, which was fixed before any prediction.
* **Discovery to external drop:** primary 0.808 to 0.748 (the intervals overlap); all-centre 0.951 to 0.827, a larger drop that agrees with the Phase 02 finding that its internal figure was inflated by centre.
* Calibration is poor for both (ECE about 0.18). 32% (primary) and 42% (secondary) of external healthy samples are predicted positive at 0.5.
* **Alternative threshold from discovery out-of-fold predictions at 95% specificity.** For the primary model it is 0.9996, which calls no external sample positive (sensitivity 0, specificity 1). For the all-centre model it is 0.703: sensitivity 0.707, specificity 0.760. Both thresholds were derived on discovery data only.
* Sensitivity analyses (secondary): excluding the one possible-overlap sample changes nothing (AUC 0.746 and 0.825). Excluding `mix` titles leaves 38 CRC and 6 healthy and cannot be interpreted (AUC 0.50 and 0.55).

## 6. Controls that limit the interpretation (run)

* **Age.** Age used directly as a score gives AUC 0.699 (0.580 to 0.804). The primary model's gain over age is 0.049, paired interval −0.110 to +0.209. A gain over age is not shown.
* **`mix` titles and disease label.** 44 of 50 healthy samples have a `mix` title, against 3 of 41 CRC (Fisher p ≈ 9e-16). If `mix` marks a different batch or collection group, label and group are almost fully confounded, and the 6 healthy samples without it cannot test that.
* **Single hospital.** Centre effects cannot be tested at all.

## 7. Domain shift (run)

* **Technical.** Healthy discovery PKU1H vs healthy external samples are separable from the selected features (cross-validated AUC 0.87), while CRC vs CRC are barely separable (0.60). The shift therefore does not come from disease. It is concentrated in healthy samples and coincides with the `mix` group, so it may be a batch or collection effect.
* Size of the shift: median absolute standardised mean shift about 0.15 to 0.18 SD, with almost no feature beyond 1 SD. Median library size is equal (1.90 M vs 1.87 M).
* **Measurement.** Per-gene shift in mean expression correlates only weakly with the length difference (Spearman 0.12), so the feature-length mismatch is not the main source of shift.
* **Population.** Age: discovery CRC 65.4, external CRC 62.0; discovery healthy 57.1, external healthy 55.5. External CRC stage: 16 stage 1, 14 stage 2, 11 stage 3, none stage 4. External class balance is 45% CRC against 74% in primary training, which affects probabilities.
* **Label definition.** Neither cohort states diagnostic criteria or the screening status of healthy controls.
* **Unsupervised adaptation (not validation, secondary).** Standardising external features with the external cohort's own mean and SD gives AUC 0.759 (primary) and 0.820 (all-centre), so mean offsets are not the main problem.

## 8. Interpretation

| Category | Applies? |
| :--- | :--- |
| Successful external discrimination | No. Not independent by centre and not shown to exceed age |
| **Partial generalisation** | **Yes.** AUC interval excludes 0.5 and contains the discovery estimate, with poor calibration and specificity about 0.68 |
| Poor external generalisation | No for the primary, but the all-centre model fell sharply |
| Technical incompatibility | Partly: counted regions differ, but features map exactly and profiles agree |
| Insufficient sample size | Partly: 41 and 50 samples give wide intervals |
| Uncertain cohort independence | **Yes** |
| Missing metadata | **Yes** (patient identifier, batch, `mix` meaning) |

Not supported: screening readiness, a validated CRC biomarker, or any causal reading of coefficients.

## 9. Status

GSE174302 stays **`internally_evaluated`**. It is not `externally_validated`, because the external cohort is not independent by centre, patient-level independence is unresolved, disease is confounded with an unexplained group, and the result does not exceed age. GSE186587 is `implemented` as an evaluation cohort. An independent cohort with CRC and controls from other hospitals, and a documented patient identifier, is still required.

## 10. Limitations

Sample-level intervals only; one evaluation of two frozen models; no centre generalisation test; calibration shift; age not adjusted for in the model; no explanation for the `mix` grouping; a normalisation rule that differs from the historical one; feature-length mismatch between matrices.
