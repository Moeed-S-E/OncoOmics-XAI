# Phase 04: cfDNA methylation research audit and validation

* Branch: `phase-04/cfdna-methylation-audit`, created from `main` at `e0bca02` (`docs: document GSE186587 external validation and update statuses`, annotated tag `v0.5.0-phase-03`). Working tree was clean.
* Checkpoint: Phase 03 was merged into `main` (tip equals the Phase 03 branch tip), `v0.5.0-phase-03` is an annotated tag on that commit, and the Phase 03 report, `docs/cfrna_external_validation.md` and the updated `docs/status.md` were present.
* Commits: `100c818` (audit tooling and tests) and the commit that adds this report, the audit outputs and the documentation.
* Scope: audit and targeted documentation correction only. No model was tuned, no 5hmC classifier was trained, no 5mC and 5hmC data were combined, and the tissue and cfRNA engines were not touched. Historical code and outputs are unchanged.
* Full analysis: [`../cfdna_methylation_audit.md`](../cfdna_methylation_audit.md).

## 1. Results in brief

| Dataset | Result | Status |
| :--- | :--- | :--- |
| GSE124600, 5mC | All historical numbers reproduce exactly. No preprocessing leakage. Technical-only models reach AUC 0.827, equal to the locus model (0.830). All 53 stable loci track the number of detected loci. Not patient-independent. | `internally_evaluated` |
| GSE263030, 5hmC | GEO holds no outcome labels, timing or clinical fields. No label was inferred and no model trained. | `blocked` |

## 2. Methodology

Source files were parsed directly (both SOFT files, both 5mC matrices, the 5hmC matrix, interim files, saved results). The 5mC pipeline's own functions were re-run on the saved interim data for the reproduction; new experiments used one fold-isolated evaluation (variance filter, `SelectKBest` 200, scaler, logistic regression, seed 42, 11 seeds, sample-level bootstrap CIs with 1,000 resamples). Memory stayed under the 7 GB cap I set. 5mC and 5hmC code paths share no data and are separated by guards that raise an error.

## 3. GSE124600 findings

| ID | Severity | Finding | Action |
| :--- | :---: | :--- | :--- |
| F01 | High | Technical-only models (detected loci, depth, serial number, tag) reproduce the classifier's AUC: 0.827 (0.780 to 0.873) vs 0.830, paired difference +0.003 (−0.053 to +0.055). The internal AUC cannot be read as disease-specific methylation | Documented; status `internally_evaluated` with that limit |
| F02 | High | All 53 stable loci have |Spearman| > 0.3 with detected loci (median 0.54) and carry 99.5% of the absolute contribution; 10.2% of all loci reach that level | Documented; no locus called a biomarker |
| F03 | Medium | No donor identifier: sample-level folds and intervals, donor independence unresolved | Documented |
| F04 | Medium | Sample serial number alone gives AUC 0.712; CRC and normal were numbered in different ranges (median 94 vs 134). Within-class drift is weak (+0.11, −0.20) | Documented as processing-order proxy |
| F05 | Medium | Locus key `chr:start-end:strand` collides for 4,570 rows (2,869 groups with different values); 'keep first' drops distinct measurements | Anchored key added in the audit; corrected AUC identical (0.8295). Historical pipeline unchanged |
| F06 | Medium | Earlier provenance text misread `CGI_num` and `cg_num` (indices) as counts: '100% CpG-island overlap' and 'median 5 CpGs' are artifacts | Correction notes added to two earlier audits |
| F07 | Low | 268 of 274 plasma records used by file membership; the 6 others are in the differently processed `nodup1.5` file | Documented; earlier note corrected |
| F08 | Low | Historical bootstrap used 300 resamples and treats samples as independent | Documented |
| F09 | Low | `_m` tag and uMePM variant naming undocumented; the tag is unrelated to the label (AUC 0.49) | Documented |

Severity totals: Critical 0, High 2, Medium 4, Low 3. **Leakage:** none found in imputation, scaling, normalisation, locus filtering, feature selection, dimensionality reduction, batch correction, hyperparameters or threshold (see `cfdna_audit_summary.json`).

**Incremental value of loci.** Adding loci to the technical covariates raises AUC from 0.827 to 0.868; the paired difference is +0.041 (−0.004 to +0.085). Within strata of detected-loci depth and of serial number the classifier keeps AUC 0.63 to 0.91, above the technical summary in every depth stratum. So the loci may add some information, but it is not shown beyond doubt, and the detection signal itself can be technical (depth, input, batch) or biological (tumour-derived DNA).

**Annotation.** All 205,250 rows have valid hg19 coordinates; 89.3% of positions overlap a gene body or promoter (Xena GENCODE V24lift37), 21,377 do not; 11 of 53 stable loci are unmapped. 22,162 loci have BH q < 0.05, so differential testing at this scale needs correction and signals a global shift.

## 4. GSE263030 findings

* Assay: 5hmC-Seal on plasma cfDNA, hg19, gene-body counts. Not comparable with MCTA-Seq.
* 602 records, 19,100 genes × 602 samples, integer values, library totals varying 9.4-fold, so the values look like raw counts although the series text says normalised. Unresolved.
* GEO contains no case/control, timing, age, sex, race, stage or matching field. CDAS withholds them. The design (201 cases, 402 controls, 1:2 matching) does not identify cases, and nothing in sample names, masked IDs, column order or file order was used as evidence.
* All three identifier schemes (title participant ID, description label, matrix column) are internally consistent: 602 unique IDs and all 602 description numbers found in the matrix.
* **Recommendation: keep `blocked`.** Supervised classification and time-to-diagnosis analysis both need CDAS labels and timing. A code guard rejects training without `verified:` provenance, and no label file exists.

## 5. Changes implemented

* `src/oncoomics/evaluation/cfdna_audit.py` and `cfdna_audit_run.py`: parsing, anchored key, duplicate and coordinate checks, annotation, technical controls, incremental-value test, modality and label guards, and the report writers.
* `tests/test_cfdna_audit.py`: 33 tests.
* Documentation: `docs/cfdna_methylation_audit.md` (new), this report, status updates in `docs/status.md`, `docs/dataset_registry.md`, `docs/final_report.md`, `docs/architecture.md`, `docs/pipelines.md`, `docs/reports.md`, `docs/README.md`, `configs/datasets.yaml`, `configs/liquid_biopsy.yaml`, `README.md`, and correction notes on `docs/cfdna_blockers_audit.md` and `docs/mapping_provenance_audit.md`.
* Not changed: the 5mC preprocessing and model modules, and every historical report.
* Statuses changed: `GSE124600` from `implemented` to `internally_evaluated`. `GSE263030` stays `blocked`. Two older statements outside this phase were also brought into line: `GSE174302` is `internally_evaluated` (Phase 02) and `GSE186587` has been evaluated (Phase 03).

## 6. Tests

`uv run pytest tests -q`: **165 passed** (132 earlier, 33 new). No failures; none attributable to the environment. Two process notes: one new test initially asserted a threshold that regularisation makes unreachable (0.9 where the correct model gives 0.865), and I corrected the test, not the code. My first annotation function contained draft remnants and an inefficient scan; I replaced it with a vectorised version before running anything.

## 7. Reproduced and not reproduced

Reproduced: every historical 5mC metric, sample and label alignment, the interim matrix from raw, all new analyses. Not done: any 5hmC model (blocked), external 5mC validation (no cohort), donor-grouped evaluation (no donor IDs), verification of the BED-style coordinate convention against a reference genome (no genome file).

## 8. Remaining limitations and blockers

* 5mC: no donor identifier; technical and biological sources of the detection signal cannot be separated; single cohort; 6 plasma records excluded by file; untuned hyperparameters of unknown origin.
* 5hmC: outcome labels, timing, clinical variables and matching sets require an approved NCI CDAS request.
* A new independent plasma 5mC cohort with documented donors and batch information is required before any validation claim.

## 9. Acceptance criteria

All 14 are met. Criterion 3 and 4 carry a qualification each: donor independence is explicitly unresolved, and the historical results are reproduced exactly but their interpretation is limited by the technical-control findings.
