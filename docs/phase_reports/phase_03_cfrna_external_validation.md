# Phase 03: independent cfRNA external validation (GSE186587)

* Branch: `phase-03/cfrna-external-validation`, created from `main` at `68d6205` (`docs: document cfRNA confounding audit...`, annotated tag `v0.4.0-phase-02`). Working tree was clean.
* Checkpoint: Phase 02 was merged into `main` (fast-forward), `v0.4.0-phase-02` is an annotated tag on that commit, the Phase 02 report, audit documents and all five machine-readable audit reports were present, and `GSE174302` was `internally_evaluated`, not `blocked`. The discovery pipeline can produce predictions, so the evaluation was run.
* Commits: `9bce5f8` (freeze, before any external prediction), `bba9be3` (evaluation), plus the commit that adds this report and the documentation.
* Scope: one evaluation of two pre-frozen models on `GSE186587`. No discovery model was tuned or refitted after seeing external data, no other dataset was added, and the tissue engine was not touched.
* Full analysis: [`../cfrna_external_validation.md`](../cfrna_external_validation.md).

## 1. Result in one paragraph

A within-centre model trained only on GSE174302 reaches **AUC 0.748 (95% CI 0.645 to 0.844)** on 41 CRC and 50 healthy GSE186587 samples at a fixed 0.5 threshold (sensitivity 0.73, specificity 0.68). Its discovery estimate was 0.808. That is partial generalisation. It is not independent validation: every external sample comes from the same hospital as the discovery CRC samples, patient-level independence cannot be shown, age alone scores AUC 0.699 (the model's gain over age is 0.049, paired interval −0.110 to +0.209), and 44 of 50 healthy samples carry an undocumented `mix` title against 3 of 41 CRC.

## 2. Data download

Only the parent `GSE186607` SOFT file was on disk. The subseries series record and the 4.1 MB count matrix were downloaded from NCBI GEO into `data/raw/liquid_biopsy/gse186587/` (git-ignored, sha256 in `data_readiness_audit.json`). The first transfer timed out and was resumed; both files pass `gzip -t`.

## 3. Readiness, independence, compatibility

| Item | Finding |
| :--- | :--- |
| Modality | Plasma cfRNA: total RNA, RNA-Seq, SMARTer Pico kit, HiSeq X Ten, GENCODE v27, intron-spanning featureCounts |
| Samples | 127: 41 CRC, 50 healthy, 36 stomach (excluded). Title and description labels agree for 127 of 127 |
| Series text | Says 44 CRC and 81 healthy. Records hold 41 and 50. Unexplained |
| Centre | All 127 from PKU1H, the discovery CRC hospital |
| Donor identifiers | None. Titles are serial numbers. 0 shared GSM, BioSample, SRA or title with GSE174302 |
| The two "overlapping donors" | Tissue samples of `GSE211831`, not in `GSE186587`. Historical note corrected |
| Overlap tiers | 0 confirmed, 0 probable, 1 possible, 126 none identified. Best raw-count match 10% (re-deposit would be about 100%) |
| Features | 14,709 of 14,709 mRNA features match by versioned Ensembl ID; 0 lost |
| Measurement | Feature length equal for 1,390 of 14,709; external median 1.28 times larger. Gene means still correlate at 0.998 |
| Normalisation | New common rule: log1p CPM with library size over the shared mRNA genes. Models retrained on discovery data under it: 0.951 and 0.808, matching the historical 0.951 and 0.809 |

Decision: ready for a frozen evaluation; centre generalisation cannot be tested; patient independence unresolved.

## 4. The freeze

Committed in `9bce5f8` with checksums, before any external prediction existed. Two models, same architecture (variance filter, `SelectKBest` 200, scaler, logistic regression, seed 42), plain-JSON parameters.

* **Primary: `within_centre_PKU1H`** (54 CRC, 19 healthy from PKU1H). Chosen from Phase 02 evidence: the all-centre model's signal is mostly a centre effect, and all external samples come from the CRC hospital.
* **Secondary, pre-specified: `all_centre_baseline`** (54 CRC, 46 healthy).
* Threshold: fixed 0.5. A second threshold from discovery out-of-fold predictions at 95% specificity is also reported.

The evaluation stage verifies the artifact, parameter and configuration checksums and that the frozen files are committed unchanged, and stops otherwise. The external cohort contributed only its feature identifiers. Tests assert that the freezing function accepts no external values or labels.

## 5. Results (n = 91; threshold 0.5)

| | Primary | Secondary |
| :--- | :--- | :--- |
| ROC-AUC | 0.748 (0.645 to 0.844) | 0.827 (0.746 to 0.911) |
| PR-AUC | 0.666 | 0.802 |
| Sensitivity | 0.732 (30/41) | 0.829 (34/41) |
| Specificity | 0.680 (34/50) | 0.580 (29/50) |
| Balanced accuracy | 0.706 | 0.705 |
| F1 / Brier / ECE | 0.690 / 0.234 / 0.176 | 0.708 / 0.189 / 0.179 |
| Discovery internal AUC | 0.808 | 0.951 |

The primary result is the left column and it was not changed after seeing the right. The secondary model scoring higher on AUC does not alter the designation. The discovery-derived 95%-specificity threshold gives sensitivity 0 for the primary model (threshold 0.9996) and sensitivity 0.71 at specificity 0.76 for the all-centre model. Excluding the one possible-overlap sample changes nothing. Excluding `mix` titles leaves 6 healthy samples and cannot be interpreted.

The evaluation stage ran three times against the same frozen files. The first run produced these numbers; two reruns added descriptive controls and the summary file and reproduced the predictions and both models' metrics exactly.

## 6. Domain shift

Healthy discovery vs healthy external samples are separable from the selected features (AUC 0.87); CRC vs CRC are not (0.60), so the shift is not due to disease and is concentrated in healthy samples, which coincide with the `mix` group. Median shift is about 0.15 to 0.18 SD with almost no feature beyond 1 SD, library sizes match (1.90 M vs 1.87 M), and the gene-level shift correlates only weakly with the feature-length difference (0.12). Unsupervised standardisation on the external cohort gives AUC 0.759 and 0.820, so it does not rescue or explain the result. Centre effects cannot be tested.

## 7. Interpretation

Outcome category: **partial generalisation**, with uncertain independence and missing metadata. Not supported: successful external discrimination, screening readiness, a validated CRC biomarker, causal readings of coefficients.

## 8. Status

* `GSE174302`: **`internally_evaluated`** (unchanged). Not `externally_validated`.
* `GSE186587`: `implemented` as an evaluation cohort.
* Remaining need: a cohort with CRC and controls from several hospitals and a documented patient identifier.

## 9. Tests

`uv run pytest tests -q`: **132 passed** (104 earlier, 28 new in `tests/test_cfrna_external.py`). No failures, and none attributable to the environment. One new test initially failed on a 8e-8 float32 rounding difference in the test's own reference; the tolerance was set to 1e-6. A flawed chance baseline in my first overlap code (shuffling ages within sex cannot change the set of age-sex pairs) was found from its output, replaced with a within-discovery leave-one-out rate, and the preparation stage rerun before freezing.

## 10. Files

Created: `src/oncoomics/evaluation/cfrna_external.py`, `cfrna_external_run.py`, `tests/test_cfrna_external.py`, `models/liquid_biopsy/cfrna/gse174302_frozen_models.json`, ten files in `reports/liquid_biopsy/cfrna/external_validation/gse186587/` (seven JSON reports, `external_predictions.csv`, `overlap_by_sample.csv`, `sample_metadata.csv`), `docs/cfrna_external_validation.md`, this report. Modified: `docs/status.md`, `docs/dataset_registry.md`, `docs/README.md`, `docs/reports.md`, `docs/pipelines.md`, `docs/gse186607_feasibility.md` (correction note), `configs/datasets.yaml`, `configs/liquid_biopsy.yaml`, `README.md` (one paragraph that was inaccurate).

## 11. Limitations and blockers

* Same hospital as the discovery CRC samples; no centre generalisation test.
* Patient-level independence unresolved; intervals are sample-level.
* Label confounded with an unexplained title group; age not excluded as an explanation.
* The normalisation rule differs from the historical one, and the matrices count slightly different regions per gene.
* Re-running `evaluate` now fails its configuration checksum, because `configs/datasets.yaml` and `configs/liquid_biopsy.yaml` were edited for status after the freeze. To reproduce, check out `bba9be3`.

## 12. Acceptance criteria

All 13 are met. Two carry qualifications: criterion 5 (no confirmed overlap existed to exclude) and criterion 9 (uncertainty is sample-level only because no patient identifier exists).
