# Phase 1 — Tissue Engine Robustness & Leakage Audit (`TCGA-COAD` + External GEO)

## 1. Split Integrity & Paired-Donor Audit
- **Cohort:** `TCGA-COAD` (`297` samples: `278` tumour, `19` normal; `281` unique donors).
- **Paired Donors:** All `16` paired tumour/normal donors are grouped by `bcr_patient_barcode` under 5-fold `StratifiedGroupKFold` (`fold_donor_overlap_count = 0`).
- **Fold Isolation:** `SimpleImputer`, `VarianceThreshold`, `SelectKBest`, and `StandardScaler` are fitted strictly inside each training fold across `baseline.py`, `tabular.py`, `multimodal.py` (PyTorch), and `clinical_stress_test.py`.

## 2. Calibration, Specificity Uncertainty & Permutation Testing
- **Internal OOF RNA ROC-AUC:** `1.0` (`95%` bootstrap CI: `[1.0, 1.0]`).
- **Calibration:** `Brier score = 0.0023`, `ECE = 0.0050` (`n = 297`).
- **Specificity Uncertainty:** `19/19` (`100%`, Wilson `95%` CI: `[0.8318, 1.0]`). Because `TCGA-COAD` has only `19` normal samples, each error shifts specificity by `5.26%`; external GEO cohorts with larger normal denominators are tracked in `reports/tissue/phase1_specificity_cis.csv`.
- **Patient-Aware Permutation (`N = 200`):** Observed `1.0` AUC cleared all `200` donor-level label permutations (`max_null_auc = 0.8537`, `p = 0.00498`).

## 3. External GEO Cohort Independence
- All five external cohorts (`GSE193535`, `GSE39582`, `GSE42752`, `GSE44076`, `GSE48684`) were evaluated zero-shot with preprocessing (`imputer`, `VarianceThreshold`, `SelectKBest`) fitted exclusively on `TCGA-COAD` and a fixed decision threshold (`0.5`). No external cohort was used for feature selection, hyperparameter tuning, or threshold calibration.

## 4. Scope & Transferability Limitations
- **Tumour vs. Normal Tissue != Population Screening:** High internal and external tissue ROC-AUC reflects strong histological and transcriptional contrast between bulk resected tumour and normal colon epithelium, not early-stage average-risk blood screening performance.
- **Tissue-to-Blood Divergence:** Direct comparison against `GSE174302` plasma cfRNA showed `0` stable (`>=4/5` fold) overlapping genes (Fisher `p = 0.857`) and `0` shared FDR-significant pathways (Fisher `p = 1.0`). Tissue-derived biomarkers should not be assumed to transfer to liquid biopsy without independent blood-based validation.
