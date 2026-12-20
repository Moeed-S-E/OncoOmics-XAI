# cfDNA methylation audit: GSE124600 (5mC) and GSE263030 (5hmC)

Branch `phase-04/cfdna-methylation-audit`, base commit `e0bca02` (tag `v0.5.0-phase-03`). Machine-readable outputs are in `reports/liquid_biopsy/cfdna/audit/`. The formal report is [`phase_reports/phase_04_cfdna_methylation_audit.md`](phase_reports/phase_04_cfdna_methylation_audit.md). The two datasets were audited separately. No 5mC and 5hmC data were combined, aligned or transferred.

**Verdict.** The 5mC pipeline is correct and reproducible: every historical number reproduces exactly and there is no preprocessing leakage. The result is **not evidence of disease-specific methylation**. A model built only from technical variables matches it, and every locus the classifier relies on tracks the number of detected loci. 5hmC stays **blocked**: the dataset has no outcome labels.

| Dataset | Status |
| :--- | :--- |
| GSE124600, cfDNA 5mC | `internally_evaluated` (not `externally_validated`, not patient-independent) |
| GSE263030, cfDNA 5hmC | `blocked` (no verified labels; no model trained) |

Evidence levels: **reproduced** (rerun and compared), **read** (source files parsed directly).

---

# Track A: GSE124600, cfDNA 5mC

## 1. What the data are (read)

* MCTA-Seq (methylated CpG tandems amplification and sequencing): bisulfite-based, hg19, from plasma cell-free DNA (QIAamp DNA Blood Midi Kit). GEO also holds 33 tumour and 33 adjacent tissue samples, which are not in the plasma matrix.
* **A value is uMePM:** UMI-deduplicated fully methylated reads that extend from a `CGCGCGG` anchor to a CpG, per million uniquely mapped reads. It is processed and normalised per sample; no raw reads are in GEO.
* **A row is a CpG reached from one anchor.** `cgcgcgg_num` indexes the anchor within a CpG island (1 to 54), `cg_num` counts 1 to 10 CpGs after the anchor, and `CGI_num` is an island ID. The same CpG reached from two anchors is two rows.
* Cases are "Colorectal cancer patient" and controls "Healthy individual". Nothing further defines the controls (no colonoscopy or screening status). Stage is given for CRC (30 / 63 / 41 / 5 for I to IV).
* **GEO holds 274 plasma records (142 CRC, 132 normal), matching the series text after the authors' QC. The pipeline uses 268 (139 CRC, 129 normal).** The two supplementary matrices are complementary: `dup1.5` has 268 samples and `nodup1.5` has the other 6 (3 CRC, 3 normal), with no overlap. The 6 are dropped by file membership and were processed differently. The earlier notes treated `nodup1.5` as an unusable alternative.
* **No donor identifier.** Titles are serial numbers (`Pcrc12`, `Pn204`). All 268 base IDs are unique after removing `_m` and `_dup1.5` suffixes, and BioSample, SRA and GSM identifiers are unique, but repeated patients cannot be excluded. 21 samples carry an undocumented `_m` tag. **Donor-level independence is unresolved.**
* Matrix: 205,250 rows × 268 samples, no missing values, 91% zeros; detected loci per sample range from 4,338 to 42,905 (median 17,421).

## 2. Sample and label alignment (reproduced)

* All 268 matrix columns have a SOFT record. The title prefix (`Pcrc` or `Pn`) agrees with the GEO disease state for all 268.
* The interim manifest has the same sample order and labels as the matrix, and the interim log1p matrix **equals a fresh rebuild from the raw file** to 1e-6.
* Counts reproduce: 139 CRC and 129 normal; stage I to II vs normal is 93 vs 129.

## 3. Historical results reproduced (reproduced)

Re-running the repository's own functions on the saved interim data gives **identical** values to four decimals. Method: 5-fold sample-level `StratifiedKFold`, seed 42, variance filter 1e-4, `SelectKBest(f_classif, k=200)`, standard scaler, logistic regression (alpha 10, balanced), threshold 0.5, 300 bootstrap resamples.

| Quantity | Historical | Rerun |
| :--- | ---: | ---: |
| CRC vs normal ROC-AUC | 0.8295 | 0.8295 |
| 95% CI | 0.7766 to 0.8827 | 0.7766 to 0.8827 |
| Stage I-II vs normal ROC-AUC | 0.8351 | 0.8351 |
| Sensitivity | 0.7338 | 0.7338 |
| Specificity | 0.7984 | 0.7984 |
| Brier | 0.1721 | 0.1721 |
| Technical-summary negative control | 0.7600 | 0.7600 |
| `_m` tag negative control | 0.4947 (saved) | 0.4947 |

Full metrics for CRC vs normal (seed 42, sample-level 95% CIs from 1,000 resamples): AUC 0.830 (0.777 to 0.877), PR-AUC 0.871, sensitivity 0.734 (102/139; 0.662 to 0.806), specificity 0.798 (103/129; 0.724 to 0.864), precision 0.797, F1 0.764, balanced accuracy 0.766 (0.710 to 0.814), Brier 0.172 (0.140 to 0.207). Confusion [TN, FP, FN, TP] = [103, 26, 37, 102]. Over 11 CV seeds the AUC is 0.822 ± 0.010 (0.806 to 0.839); seed 42 is near the top.

## 4. Leakage and preprocessing audit (read and reproduced)

| Step | Finding | Severity |
| :--- | :--- | :---: |
| Imputation | none; no missing values | None detected |
| Scaling | fitted per training fold | None detected |
| Normalisation | uMePM is per sample (authors); log1p is a fixed transform | None detected |
| Locus filtering | variance filter per fold; 'keep first' de-duplication uses no labels | None detected |
| Feature selection | `SelectKBest` per fold; rerun matches | None detected |
| Differential methylation | not used to build the model | None detected |
| Batch correction, dimensionality reduction | none applied | None detected |
| Hyperparameters, threshold | fixed, no search; origin undocumented | Low |
| Splits | sample-level; no donor ID, so not patient-independent | **Medium** |
| Sample identifiers | model uses loci only, but the serial number alone gives AUC 0.71 | **Medium** |
| Cohort | 268 of 274 by file membership | Low |

No preprocessing leakage was found. Patient-grouped splitting is not possible without donor identifiers, so no result here is patient-independent validation.

## 5. Technical confounding (reproduced)

CRC samples have more detected loci than normal samples (median 20,110 vs 15,717; AUC as a score 0.761, 95% CI 0.705 to 0.814, p = 2e-13).

| Model (no loci, no feature selection) | AUC (95% CI) | Primary minus this (paired 95% CI) |
| :--- | :--- | :--- |
| Detected loci only | 0.755 (0.700 to 0.809) | +0.074 (0.029 to 0.125) |
| Historical 4-feature technical summary | 0.760 (0.704 to 0.813) | +0.069 (0.021 to 0.122) |
| Serial number only | 0.712 (0.653 to 0.766) | +0.117 (0.038 to 0.202) |
| Total uMePM only | 0.588 (0.519 to 0.656) | +0.241 |
| `_m` tag only | 0.495 (0.434 to 0.557) | +0.335 |
| **All technical variables together** | **0.827 (0.780 to 0.873)** | **+0.003 (−0.053 to +0.055)** |

* Technical variables together reproduce the loci classifier (0.827 vs 0.830). The 0.76 control is therefore a lower bound on what technical information gives.
* **Serial number as a batch proxy.** CRC serials run 1 to 183 (median 94) and normal 40 to 207 (median 134). Within a class, detection drift with serial number is weak and opposite in sign (CRC +0.11, normal −0.20), so this is a processing-order marker, not a demonstrated drift.
* **Within strata the classifier keeps some discrimination.** AUC by tertile of detected loci is 0.63, 0.77, 0.89, against 0.53, 0.59, 0.73 for the technical summary. By serial-number tertile it is 0.79, 0.82, 0.91. Class balance is very uneven inside strata (for example 74 CRC vs 15 normal in the highest depth tertile).
* **Incremental value of loci.** Adding loci to all technical covariates raises AUC from 0.827 to 0.868 (seed average 0.865, range 0.852 to 0.884); the paired difference is +0.041 (−0.004 to +0.085). That is suggestive, not conclusive.

How to read this. The number of detected loci can reflect depth and input amount (technical) and also tumour-derived methylated DNA (biology). The data cannot separate the two. What can be said: most of the classifier's accuracy is available from detection-depth and processing-order variables, and any additional locus-specific signal is small and not shown beyond doubt. Technical variables were not removed to raise AUC.

## 6. Locus and biomarker audit (reproduced)

* **Coordinates.** All 205,250 rows are valid: 24 chromosomes, strands `+/-`, 1-bp intervals (`end = start + 1`, BED-style), every position inside the hg19 chromosome length. The coordinate convention is not stated in the files and was not checked against a reference genome.
* **Duplicate loci (defect).** The pipeline's locus ID `chr:start-end:strand` collides for **4,570 rows** (4,520 groups), and 2,869 of those groups hold different values (the rows differ in anchor). `keep first` discarded distinct measurements. Adding the anchor index makes all 205,250 keys unique. The corrected feature set gives the same AUC (0.8295; seed average 0.8212 vs 0.8215; stage I-II 0.8366 vs 0.8351), so **the defect does not change the result**.
* **Annotation (defect in earlier text).** `CGI_num` ranges 4 to 27,417 and is an island ID, `cg_num` is a 1 to 10 ordinal. The earlier "100% overlap with CpG islands (`CGI_num > 0`)" and "median 5 CpGs per locus" are artifacts of treating them as counts.
* **Gene overlap** uses the Xena GENCODE V24lift37 hg19 gene table, gene body or promoter (TSS −2,000 to +500): 89.3% of positions map, 21,377 do not. Of 53 stable loci, 11 are unmapped. Overlap is positional only.
* **Differential methylation** (all samples, Mann-Whitney, BH-FDR over 205,250 tests, descriptive): 22,162 loci have q < 0.05 (10.8% of all), 3,817 pass Bonferroni. Correction is required; 34,522 loci have uncorrected p < 0.05. A signal this widespread points to a global shift, not a few markers.
* **Stability.** 39 to 61 loci are selected in all five folds per seed (53 at seed 42); 16 loci in every one of 11 seeds. Mean pairwise fold Jaccard is 0.34 to 0.38.
* **Technical association.** 10.2% of all loci have |Spearman| > 0.3 with the number of detected loci. **All 53 stable loci do** (median |ρ| 0.54, against 0 overall), and they carry **99.5%** of the model's absolute contribution on held-out folds.

No locus is called a biomarker. High model importance, differential association and gene overlap do not support that claim, and no causal reading is supported.

## 7. Status decision: `internally_evaluated`

The implementation is defensible (no leakage, exact reproduction, verified alignment) and its internal estimate is a fair measure of what this pipeline predicts in this cohort. It is not evidence of disease-specific methylation, it is sample-level, and nothing external exists. It is therefore `internally_evaluated` with those limits, not `externally_validated`, and not patient-independent.

---

# Track B: GSE263030, cfDNA 5hmC

## 8. What the data are (read)

* 5hmC-Seal: selective chemical labelling and enrichment of 5-hydroxymethylcytosine from 3 to 8 ng plasma cfDNA, hg19, gene-body counts. **It measures 5hmC enrichment per gene, not a per-CpG methylation fraction, and is a different quantity from MCTA-Seq.**
* 602 plasma records, a 19,100-gene × 602 matrix, all values integer, library totals 5.5 M to 51.7 M (9.4-fold range). The series text says the file holds DESeq2-normalised counts, but the values look like raw counts. That conflict is unresolved.
* Study design (PLCO trial, PMID 39393034): cases diagnosed within 36 months of the blood draw (201), controls cancer-free (402), matched 1:2 on age, sex and race. The text lists 603 subjects; 602 records exist.
* **GEO contains no outcome information.** The only sample characteristics are `tissue` and `dna source`. There is no case/control field, no time to diagnosis, no age, sex, race, stage or matching set. The series states that NCI's Cancer Data Access System (CDAS) forbids releasing them and that users must request them from CDAS.
* Identifiers: each title carries a masked NCI PLCO participant ID (602 unique), each description a label `PLCO-###`, and each matrix column a name `PLCO###`. All 602 description numbers are found among the matrix columns. These link records to the matrix, not to outcomes.

## 9. Feasibility decision: `blocked`

* No label was inferred. The design (1:2 matching) does not tell which sample is a case, and sample names, IDs, column order and file order were not used.
* **Supervised case/control classification:** blocked, no verified labels.
* **Time-to-diagnosis analysis:** blocked, no timing and no defined index date.
* No 5hmC model was trained. A guard in the code refuses supervised training unless each label row has `verified:<source>` provenance, and no label file exists.
* After an approved CDAS request the dataset would support a matched case-control analysis, a time-to-diagnosis analysis (0 to 12, 12 to 24, 24 to 36 months from blood collection), and participant-grouped evaluation using the masked IDs. Until then it stays `blocked`. A completed feasibility audit does not make the 5hmC model implemented.

---

## 10. Modality separation

Different assays, feature spaces and preprocessing: 5mC is 205,250 CpG-anchored loci from bisulfite-based MCTA-Seq; 5hmC is 19,100 gene-body counts from chemical enrichment. Nothing was concatenated, aligned or transferred, and neither dataset validates the other. `require_same_modality` raises an error if their feature sets are combined, and tests cover it.

## 11. Remaining limitations

* 5mC: no donor identifier; sample-level intervals; technical and biological contributions to the detection signal are inseparable here; one cohort; 6 plasma records excluded by file; hyperparameters untuned and of unknown origin; the `_m` tag and the serial-number scheme are undocumented.
* 5hmC: no labels, no timing, no clinical variables; normalisation status unclear.
* A new independent plasma 5mC cohort with documented donors and batch information is needed before any validation claim.
