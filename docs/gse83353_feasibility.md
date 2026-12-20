# Phase 3 — GSE83353 Independent cfRNA Validation Feasibility

**Decision:** **Rejected / `dropped` from external cfRNA validation**

## 1. Dataset & File Audit
- **Cohort (`n = 10`):** `3` healthy colonoscopy-normal (`GSM2200153`–`GSM2200155`, all Female, ages `50, 51, 56`), `4` advanced adenoma (`GSM2200156`–`GSM2200159`), and `3` CRC (`GSM2200160`–`GSM2200162`, ages `52, 72, 72`).
- **Series Matrix (`GSE83353_series_matrix.txt.gz`):** `!Sample_data_row_count = "0"` for all 10 samples (empty expression table).
- **Raw Archive (`GSE83353_RAW.tar`):** Contains 10 Affymetrix `.CEL.gz` files (`GSM2200153_BC12_HuST.CEL.gz`–`GSM2200162_BC22_HuST.CEL.gz`) on `GPL10739` (GeneChip Human Gene 1.0 ST Array), with study metadata noting exon-level analysis without probeset summarization.

## 2. Reasons for Rejection
1. **Insufficient Sample Size:** `3` CRC vs. `3` healthy samples (`33.3%` metric step per sample) cannot support statistically meaningful external ROC-AUC or specificity estimation.
2. **Demographic Confounding:** All `3` healthy controls are younger females (`50–56`), confounding sex and age with disease status.
3. **Platform & Analyte Incompatibility:** Affymetrix `GPL10739` microarray intensities (`.CEL.gz`) are not directly comparable to `GSE174302` stranded total RNA-seq (`log1p(CPM)`).
