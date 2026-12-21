# Project status

Last updated: 2026-12-21 (Phase 07 post-merge cleanup, branch `cleanup/phase-07-post-merge`).

OncoOmics XAI is a research prototype, not a clinical diagnostic device. Dataset detail is in [`dataset_registry.md`](dataset_registry.md). `configs/datasets.yaml` and `configs/liquid_biopsy.yaml` carry the same status values.

## Status vocabulary

| Status | Meaning |
| :--- | :--- |
| `planned` | Not yet implemented or audited |
| `metadata_audited` | Metadata inspected, no full pipeline implemented |
| `blocked` | A material data or label blocker remains |
| `implemented` | Code and workflow exist. Says nothing about evaluation quality |
| `internally_evaluated` | A valid internal evaluation was completed and its limitations are documented. Says nothing about external validity |
| `externally_validated` | Appropriate independent external validation was completed under a stated protocol. `validated` is the older name for this status |
| `validated` | Older name for `externally_validated`, kept where it already appears |
| `deferred` | Intentionally postponed |
| `dropped` | Intentionally excluded |

## 1. Current milestone

Phase 07 (report-only portal, privacy audit and reproducibility audit) is **merged into `main`**. `main` contains `9954a3a` (portal), `e29e10a` and `045ff08` (privacy and audit remediation) as a linear fast-forward history with no merge commit. Branches `phase-07/portal-reproducibility`, `remediation/phase-07-privacy-audit` and `remediation/phase-07-distributed-privacy` are all ancestors of `main`.

Tags follow the phase order except for one duplicate and one gap: Phase 04 is `v0.6.0-phase-04`, Phase 05 is also `v0.6.0-phase-05` (no `v0.7.0` exists), Phase 06 is `v0.8.0-phase-06`. `v0.9.0-phase-07` points at `9954a3a`, which is two commits *before* the Phase 07 remediation (`e29e10a`, `045ff08`), so that tag does not contain the final privacy and audit work. `pyproject.toml` still says `0.1.0`. No tag was changed. See [`phase_reports/phase_07_post_merge_cleanup.md`](phase_reports/phase_07_post_merge_cleanup.md) for the correction plan.

Terms used in this project, which are not interchangeable: *implemented* (code exists), *audited* (reviewed against stated checks), *tested* (a pytest test passes), *reproduced* (a result was regenerated and matched), *externally validated* (independent cohort under a stated protocol), *blocked*, *deferred*, and *not yet verified*. Phase 07 is implemented, audited and tested. Historical scientific results were not reproduced by Phase 07, and nothing in this project is clinically validated.

## 2. Tissue engine

`implemented`, audited in Phase 01, **not `validated`**. TCGA-COAD development cohort (297 samples, 281 donors, 16 paired, donor-grouped 5-fold CV) with five GEO cohorts evaluated with a frozen TCGA-fitted workflow (1,149 samples). Audit result (details in [`tissue_audit.md`](tissue_audit.md)):

* No leakage, donor overlap or sample-level split was found. The seed-42 benchmark reproduced exactly; seeds 43 and 44 agree.
* 0 Critical and 0 High findings; 8 Medium and 6 Low. The Medium findings concern reporting and interpretation: sample-level CIs, a non-chance permutation null, best-of-three external model choice, the GSE39582 extraction confound, a saturated 19-normal benchmark, no fusion gain, missing per-stage stress tests, and no donor-level external CIs.
* The two RNA cohorts are zero-shot after unsupervised per-sample z-scoring, not plain zero-shot. External models and the PyTorch network were not rerun.
* Results are retrospective bulk-tissue evaluations. They are not screening validation and say nothing about blood.

## 3. Liquid-biopsy modalities

| Modality | Dataset | Status | Evaluation done | Notes |
| :--- | :--- | :--- | :--- | :--- |
| cfRNA | `GSE174302` | `internally_evaluated` | Internal 5-fold CV, a within-centre evaluation and one frozen-model evaluation on `GSE186587` | Baseline AUC 0.9513 reproduced but mostly centre-driven. All 54 CRC samples are from one hospital (PKU1H); CRC vs healthy at that hospital gives AUC 0.81 (CI 0.67 to 0.93, 19 healthy). Centre-held-out validation is impossible, and no donor identifier exists. Not a validated biomarker ([`cfrna_audit.md`](cfrna_audit.md)) |
| cfRNA evaluation cohort | `GSE186587` | `implemented` | One frozen-model evaluation (Phase 03) | 127 samples from one hospital (41 CRC, 50 healthy, 36 stomach). Frozen-model evaluation on `GSE186587` (91 samples): primary within-centre model AUC 0.748 (CI 0.645 to 0.844); not clearly above age alone (AUC 0.699), cohort from the same hospital, label confounded with an undocumented title group. Partial generalisation only ([`cfrna_external_validation.md`](cfrna_external_validation.md)) |
| cfDNA 5mC (MCTA-Seq) | `GSE124600` | `internally_evaluated` | Internal 5-fold CV, reproduced exactly in Phase 04 | 268 of 274 plasma records (139 CRC, 129 normal). CRC vs. normal AUC 0.8295, stage I-II vs. normal 0.8351. Sample-level folds, no donor identifier. **Technical-only models reach AUC 0.827, equal to the loci model**, and all 53 stable loci track the number of detected loci, so the result is not evidence of disease-specific methylation. No external 5mC cohort ([`cfdna_methylation_audit.md`](cfdna_methylation_audit.md)) |
| cfDNA 5hmC | `GSE263030` | `blocked` | Data and label audit only; no model trained | 602 samples, 19,100 genes, 5hmC-Seal gene-body counts. No case/control, timing or clinical fields in GEO; NCI CDAS withholds them. Phase 04 confirmed the blocker and inferred no labels |
| Plasma multiomics | `GSE186607` | `metadata_audited` | None | 404 GSMs, 144 donors. Subseries are candidates only (below) |
| cfRNA | `GSE83353` | `dropped` | None | n=10, empty matrix, CEL-only |
| Plasma WGS | `EGAD00001008999` | `dropped` | None | Controlled access, stage IV only, ~109.9 GB |
| Fragmentomics | none | `planned` | None | Future capability. Modules are zero-byte placeholders |

GSE186607 subseries: `GSE186587` cfRNA (used in Phase 03 as an evaluation cohort, `implemented`; see the table row below), `GSE186575` MeDIP-seq (GO candidate, distinct from MCTA-Seq), `GSE186573` DNA-CNV (secondary GO), `GSE186595` miRNA (deferred), `GSE211831` tissue RNA (deferred), `GSE218999` PBMC RNA (deferred). None is `implemented` or `validated`. Donors `CRC-2384058` and `CRC-2399129` appear in `GSE174302` and in the tissue subseries `GSE211831`; they are not in `GSE186587`.

Zero-byte placeholders (not pipelines): `cfdna_5hmc.py`, `fragmentomics.py` (preprocessing); `methylation_model.py`, `hydroxymethylation_model.py`, `fragmentomics_model.py`, `multimodal_fusion.py` (models); the `features/` and `evaluation/` modules of `liquid_biopsy`.

## 4. Integration and XAI

`implemented`: out-of-fold SHAP, CpG-to-gene mapping (`GPL16304`), tissue and plasma pathway enrichment, tissue-to-plasma gene overlap, and a 0-100 cross-compartment evidence score. The score is a heuristic. Tissue biomarkers did not transfer to plasma in this analysis (`CA1` and `HSP90AB1` overlap only). Measured, mapped and exploratory evidence stay separate. Tissue and plasma samples are not matched and are not fused.

Phase 06 adds a separate biomarker-intelligence evidence schema and report generator under `src/oncoomics/biomarker_intelligence/`. It does not replace the historical 0-100 score or claim clinical or independent-replication status. GSE174302 and GSE124600 observations remain confounded; GSE263030 remains blocked.

## 5. Dataset registry summary

| Accession | Status |
| :--- | :--- |
| TCGA-COAD, `GSE42752`, `GSE48684`, `GSE193535`, `GSE44076`, `GSE39582` | Tissue; see section 2 |
| `GSE174302` | `internally_evaluated` |
| `GSE124600` | `internally_evaluated` |
| `GSE263030` | `blocked` |
| `GSE186607` | `metadata_audited` |
| `GSE83353` | `dropped` |
| `EGAD00001008999` | `dropped` |

No plasma dataset is `validated`.

## 6. Known scientific limitations

* Plasma results are retrospective case-control benchmarks. They are not screening validation, and no early-detection claim is supported.
* `GSE174302`: the headline AUC 0.9513 is mostly a centre effect (CRC vs healthy from the other hospital 0.999, from the same hospital 0.88, trained within that hospital 0.81). The within-centre result rests on 54 CRC and 19 healthy samples, is not adjusted for age (CRC are about 10 years older), and has sample-level intervals only.
* `GSE124600` folds are sample-level, and technical variables (detected loci, depth, sample serial number) reproduce the whole internal AUC. Adding loci to them gives +0.041 AUC (paired CI -0.004 to +0.085). The result is not patient-independent and not disease-specific evidence.
* `GSE124600` 'keep first' locus de-duplication dropped 4,570 distinct rows; it does not change the result.
* Tissue biomarkers are not assumed to be blood biomarkers.
* 5mC and 5hmC matrices must not be combined.
* TCGA-COAD has 19 normals, so specificity estimates are coarse.
* The Phase 1B tissue permutation test used 20 permutations (minimum p = 0.0476). Phase 01 reran it with 200 permutations (minimum p = 0.005); no null AUC reached the observed value under either a donor-structured or a global null.
* Earlier tissue CIs resampled samples. Donor-level CIs are in `reports/tissue/audit/`.
* Tissue stage analysis covers Stage I-II vs normal and Late vs Early only. Stage III-IV vs normal was never evaluated.

## 7. Completed work

Tissue pipeline, benchmarks, SHAP and enrichment; Phase 01 tissue audit; Phase 04 cfDNA 5mC and 5hmC audit; five GEO external cohorts; bootstrap, calibration and permutation controls; cfRNA benchmark, explanations and confounding audit; cfDNA 5mC benchmark with negative controls; feasibility audits for `GSE83353`, `GSE263030`, `GSE186607`; tissue-plasma integration; Streamlit portal.

## 8. Current blockers

* `GSE263030`: labels require approved NCI CDAS access.
* No independent plasma cohort has been evaluated for cfDNA 5mC. cfRNA has one same-hospital evaluation cohort (Phase 03).
* No donor identifier in `GSE174302` or `GSE124600` metadata.
* `GSE263030` stays `blocked` until approved NCI CDAS labels, timing and matching sets are available.
* `GSE174302` cannot be centre-held-out: all CRC samples share one centre. A cohort with CRC at several centres is needed.

## 9. Next recommended phase

Review of Phase 03, then a cfRNA cohort with CRC and controls from several hospitals and a documented patient identifier. Without one, `GSE174302` cannot move beyond `internally_evaluated`.

Open point: branch `feat/v2-phase7-portal-reproducibility` holds one commit (`75417d4`) that is still not in `main` (verified 2026-12-21). It is superseded by `phase-07/portal-reproducibility` and was not merged.

## 10. Portal privacy and reproducibility remediation

The final remediation (`remediation/phase-07-distributed-privacy`, commit `045ff08`) is merged into `main`.
All 13 historical JSON/CSV reports previously identified with sample
identifiers have been pseudonymized using deterministic labels, consistently
across files. Row counts, labels, predictions, probabilities, fold assignments,
metrics and other scientific values were preserved. A recursive scan of 129
structured reports finds zero known identifiers in the 128 non-empty files. One
CSV is empty; the post-merge cleanup now classifies it as `empty` and confirms
it against its upstream summary (see below). It is not counted as a clean parse. Scan exclusions and file
coverage are documented in [`reproducibility.md`](reproducibility.md).

Audit status uses evidence-based precedence: `failed`, `warning`, `not_run`,
`passed`, then `not_applicable`. Passed checks require supporting evidence.
At remediation time the warnings were the uncommitted working tree, unavailable
serialized model artifacts, and one empty CSV that could not be parsed. The
empty CSV is now classified `empty` and verified (section 11), so it is no
longer a warning or `not_run`. There were no failed checks.
Analysis stages not rerun by this remediation remain `not_run`, and retraining
is `not_applicable`.

The portal reads the latest audit reports without regenerating them on
startup, tab changes or widget interaction. Its Reproducibility page shows the
stored status and generation timestamp. There is still no prediction
interface. The portal and this remediation make no independent clinical or
plasma validation claim and do not change historical scientific metrics. See
[`phase_reports/phase_07_portal_reproducibility.md`](phase_reports/phase_07_portal_reproducibility.md)
for exact checks, test results and limitations.

## 11. Phase 07 post-merge cleanup

Branch `cleanup/phase-07-post-merge`, based on `main` at `045ff08`, not merged. Commits on the branch: `fc385db` (cleanup, code, docs and a first audit regeneration), `e055807` and `7aefbdc` (corrections), then the final-round source and audit-artifact commits listed in the cleanup report. The audit now records the source commit, branch, dirty paths, a `source_working_tree_clean` flag and a two-commit provenance model, and keeps the Python version and timestamp in execution metadata. The privacy scan separates `passed`, `empty`, `not_scanned` and `failed`. `tissue_plasma_shared_pathways.csv` is an intentionally empty result (`shared_sig_pathways_count = 0`), confirmed from `pathway_convergence_summary.json` instead of assumed. Documentation and source text are scanned separately and report public cohort identifiers as warnings (16 files in the current scan). `repository_inventory.json` separates automatically verified checks from `manually_assessed` classifications. The audit reports committed in `fc385db` were generated from `045ff08` on a dirty tree and are not clean-checkout provenance. Whether a clean-checkout audit exists is recorded in the cleanup report's "Final provenance record". Details: [`phase_reports/phase_07_post_merge_cleanup.md`](phase_reports/phase_07_post_merge_cleanup.md).
