# OncoOmics XAI

**Multiomic Early Colorectal Cancer Detection, Explainable Biomarker Discovery & Zero-Shot Cross-Cohort Validation**

> **Research Prototype Disclaimer:** OncoOmics XAI is an academic research and engineering prototype built on public tissue cohorts. It is **not** a clinical diagnostic device and must not be used for medical decision-making.

---

## Overview

**OncoOmics XAI** is an end-to-end, leakage-free multiomic machine learning pipeline for colorectal adenocarcinoma (**TCGA-COAD**) that integrates **RNA-seq gene expression** and **Illumina 450K DNA methylation** to distinguish tumor from normal colon tissue, explain predictions via out-of-fold **SHAP** attributions and **GSEApy** pathway enrichment, and validate generalization zero-shot across **5 independent NCBI GEO cohorts (1,149 unseen samples)**.

### Key Highlights
* **Leakage-Free Patient-Grouped CV:** 5-fold `StratifiedGroupKFold` grouped by `bcr_patient_barcode` across **297 aligned TCGA-COAD samples** (**281 unique patients**, 16 paired tumor/normal donors, **0 patient overlap** across folds).
* **Multi-Modal Deep Learning & Tabular Benchmark:** Compares **PyTorch Dual-Encoder Late Fusion**, **Random Forest**, **XGBoost**, and **LightGBM** across `RNA_only`, `Meth_only`, and `Multiomic_Fusion`.
* **Explainable AI & Biological Grounding:** Out-of-fold `TreeExplainer` SHAP rankings, CpG-to-gene mapping (`GPL16304`), and `GSEApy` enrichment (`KEGG_2021_Human`, `GO_Biological_Process_2023`).
* **Clinical Stage Stress Test:** Verifies **1.0000 OOF ROC-AUC** on Early-Stage (Stage I–II) vs. Normal, while honestly quantifying the drop to **0.7226 OOF ROC-AUC** on Late-Stage (III–IV) vs. Early-Stage (I–II).
* **5-Cohort Zero-Shot External Validation (1,149 Unseen Samples):**
  * **450K Methylation (3 cohorts, 318 samples):** `GSE42752`, `GSE48684` (**92.9% sensitivity at 97.6% specificity on precancerous adenomas**), and `GSE193535` (paired adjacent normals exposing probability calibration shift).
  * **RNA Expression (2 cohorts, 831 samples):** `GSE44076` (**0 false positives across 148 healthy + adjacent normals**) and `GSE39582` (**0.9996 ROC-AUC**, 100% specificity).
* **Interactive Streamlit Portal:** 6-tab dashboard (`app.py`) reading precomputed artifacts from `reports/` for zero-setup cloud deployment.

---

## Development Cohort & Preprocessing (`TCGA-COAD`)

Raw UCSC Xena matrices (`COAD_clinicalMatrix`, `HiSeqV2`, `HumanMethylation450.gz`) are aligned deterministically in `data/interim/`:

| Dataset | Dimensions | Details |
| :--- | :--- | :--- |
| **Sample Manifest** | `297 × 7` | `278` Primary Tumor (`label=1`, 93.6%), `19` Solid Tissue Normal (`label=0`, 6.4%); ~14.63:1 imbalance |
| **RNA-seq (`HiSeqV2`)** | `297 × 20,530` | `float32` log2-normalized expression, `0` NaNs |
| **DNA Methylation (`450K`)** | `485,577 × 297` | `float32` beta values (`0.0042`–`0.9960`), `18.52%` NaNs handled strictly inside training folds |

**Fold-Isolated Preprocessing:** Inside each training fold only, CpG probes with `>20%` missingness are dropped, remaining NaNs are median-imputed, low-variance features are removed (`VarianceThreshold(1e-4)`), and `SelectKBest(f_classif, k=200)` selects top features per modality (`400` total for multiomic fusion).

---

## Results

### 1. Internal 5-Fold Cross-Validation (`TCGA-COAD`)

| Model | Modality | Mean ROC-AUC | OOF ROC-AUC | OOF PR-AUC | Mean F1 | OOF Specificity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch DualEncoder** | `Multiomic_LateFusion` | **1.0000** | **1.0000** | **1.0000** | 0.9964 | **1.0000** (`19/19`) |
| **Random Forest** | `Multiomic_Fusion` | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** (`19/19`) |
| **Random Forest** | `RNA_only` / `Meth_only` | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** (`19/19`) |
| **XGBoost** | `Meth_only` | — | 0.9989 | — | — | 0.9474 (`18/19`) |
| **XGBoost** | `RNA_only` / `Multiomic_Fusion` | 1.0000 | 0.9998 | 1.0000 | 0.9965 | 0.8947 (`17/19`) |
| **LightGBM** | `Meth_only` | — | 0.9981 | — | — | 0.9474 (`18/19`) |
| **LightGBM** | `RNA_only` / `Multiomic_Fusion` | — | 0.9988 | — | — | 0.8947 (`17/19`) |

---

### 2. Clinical Stage Stress Test (`src/clinical_stress_test.py`)

| Task | Samples | Best Model | OOF ROC-AUC | OOF PR-AUC | OOF F1 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Early Stage (I–II) vs. Normal** | `150` vs. `19` | Random Forest | **1.0000** | **1.0000** | **1.0000** |
| **Early Stage (I–II) vs. Normal** | `150` vs. `19` | XGBoost | **1.0000** | **1.0000** | 0.9967 |
| **Late Stage (III–IV) vs. Early Stage (I–II)** | `116` vs. `150` | Random Forest | **0.7226** | — | 0.6303 |
| **Late Stage (III–IV) vs. Early Stage (I–II)** | `116` vs. `150` | XGBoost | 0.7022 | — | 0.5752 |

*Takeaway:* Tumor-vs-normal separation holds completely for Stage I–II tumors, whereas molecular differences between early and late invasive stages are substantially weaker (`0.7226` ROC-AUC).

![Clinical stress test ROC and PR curves](reports/clinical_stress_test_roc_pr.png)
![Clinical stress test metrics](reports/clinical_stress_test_metrics.png)
![Clinical stress test confusion matrices](reports/clinical_stress_test_confusion_matrices.png)

---

### 3. Zero-Shot External Validation (5 Independent NCBI GEO Cohorts, `1,149` Samples)

Models were trained strictly on **TCGA-COAD** and evaluated zero-shot without cohort-level retraining. For RNA expression microarrays (`GPL13667`, `GPL570`), per-sample z-score normalization was applied across shared genes to align RNA-seq and microarray scales.

| Cohort | Modality | Task (`Pos` vs `Neg`) | Best Model | ROC-AUC | Sensitivity | Specificity |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **GSE42752** | `Meth_only` | CRC vs. Normal (`22` vs `41`) | **LightGBM** | **0.9922** | 95.5% (`21/22`) | **95.1%** (`39/41`) |
| **GSE48684** | `Meth_only` | CRC vs. Normal (`64` vs `41`) | **Random Forest** | **0.9954** | 95.3% (`61/64`) | **97.6%** (`40/41`) |
| **GSE48684** | `Meth_only` | **Precancerous Adenoma** vs. Normal (`42` vs `41`) | **Random Forest** | 0.9753 | **92.9%** (`39/42`) | **97.6%** (`40/41`) |
| **GSE48684** | `Meth_only` | **Precancerous Adenoma** vs. Normal (`42` vs `41`) | **XGBoost** | **0.9866** | 90.5% (`38/42`) | **97.6%** (`40/41`) |
| **GSE193535** | `Meth_only` | CRC vs. Paired Adjacent Normal (`54` vs `54`) | **Random Forest** | **0.9172** | 88.9% (`48/54`) | **81.5%** (`44/54`) |
| **GSE44076** | `RNA_only` | Stage II vs. Healthy (`98` vs `50`) | **Random Forest** | **1.0000** | 99.0% (`97/98`) | **100.0%** (`50/50`) |
| **GSE44076** | `RNA_only` | Stage II vs. Adjacent Normal (`98` vs `98`) | **Random Forest** | **0.9999** | 99.0% (`97/98`) | **100.0%** (`98/98`) |
| **GSE39582** | `RNA_only` | All Tumors vs. Normal (`566` vs `19`) | **Random Forest** | **0.9996** | 98.9% (`560/566`) | **100.0%** (`19/19`) |
| **GSE39582** | `RNA_only` | Early Stage I–II vs. Normal (`297` vs `19`) | **Random Forest** | **0.9996** | 99.0% (`294/297`) | **100.0%** (`19/19`) |

**GSE48684 (450K, incl. precancerous adenomas)**

![GSE48684 ROC and PR curves](reports/external_validation_gse48684_curves.png)

**GSE193535 (450K, paired adjacent normals)**

![GSE193535 ROC and PR curves](reports/gse193535_roc_pr_curves.png)
![GSE193535 metrics comparison](reports/gse193535_metrics_comparison.png)
![GSE193535 confusion matrices](reports/gse193535_confusion_matrices.png)

**GSE44076 (RNA)**

![GSE44076 ROC and PR curves](reports/external_validation_gse44076_roc_pr.png)
![GSE44076 metrics](reports/external_validation_gse44076_metrics.png)
![GSE44076 confusion matrices](reports/external_validation_gse44076_confusion_matrices.png)

**GSE39582 (RNA)**

![GSE39582 ROC and PR curves](reports/external_validation_gse39582_roc_pr.png)
![GSE39582 metrics](reports/external_validation_gse39582_metrics.png)
![GSE39582 confusion matrices](reports/external_validation_gse39582_confusion_matrices.png)

---

## Explainable AI & Biological Validation

* **OOF SHAP Feature Attribution (`src/xai_shap.py`):** Among the top 50 SHAP features in Early-Fusion XGBoost, **41 are RNA genes** and **9 are CpG probes** (top CpG: `cg22098115` at #15). Core 5/5-fold stable RNA drivers include `DHRS11`, `OTOP2`, `KIAA1199`, `GLTP`, `CLEC3B`, and `GCG`.
* **Biomarker Stability & Mapping (`src/pathway_enrichment.py`):** **`152` RNA genes** and **`130` CpG probes** (mapped via `GPL16304` to **`67` unique genes**, `216` combined) were selected across all 5 CV folds.
* **GSEApy Pathway Enrichment (`reports/gseapy_pathways.csv`):**
  * **`RNA_stable_5folds` (3 FDR-significant pathways, `Adj P < 0.05`):** *Neuroactive ligand-receptor interaction* (`0.0092`), *Nicotine addiction* (`0.0176`), and *Synaptic transmission, glutamatergic* (`0.0417`).
  * **`Meth_mapped_stable_5folds` & `Multiomic_combined`:** `0` pathways crossed `Adj P < 0.05`, though combined analysis surfaced biologically suggestive colorectal themes (`Adj P ≥ 0.0923`) including epithelial cell-cell adhesion (`CLDN1`, `CLDN8`, `CDH3`), TGF-β/Wnt signaling (`SMAD3`, `WNT2`), and gut hormones (`PYY`, `GCG`, `SST`).

![Top 20 SHAP biomarkers](reports/shap_top20_biomarkers.png)
![Biomarker selection stability](reports/shap_selection_stability.png)
![SHAP per-fold heatmap](reports/shap_fold_heatmap.png)
![GSEApy top pathways](reports/gseapy_top_pathways.png)
![GSEApy dot plot](reports/gseapy_dotplot.png)
![GSEApy gene membership](reports/gseapy_gene_membership.png)
![GSEApy source comparison](reports/gseapy_source_comparison.png)

### Scientific Audit

![Scientific audit summary](reports/scientific_audit_summary.png)
![Scientific audit fold coverage](reports/scientific_audit_fold_coverage.png)

---

## Repository Structure

```text
├── app.py                              # 6-tab Streamlit XAI & Validation Portal
├── pyproject.toml                      # uv-managed dependencies (Python 3.12+)
├── reports/                            # Precomputed CSV/JSON metrics & PNG figures
├── src/
│   ├── dataset_inspection.py           # Raw cohort inspection
│   ├── sample_alignment.py             # 3-way TCGA-COAD sample intersection
│   ├── sample_manifest.py              # Deterministic 297-sample manifest
│   ├── rna_preprocessing.py            # HiSeqV2 -> float32 parquet
│   ├── methylation_preprocessing.py    # 450K -> float32 parquet
│   ├── cross-modality-alignment.py     # Sample order & integrity verification
│   ├── baseline_xgboost.py             # 5-fold StratifiedGroupKFold baseline
│   ├── tabular_benchmark.py            # 3-model × 3-modality benchmark
│   ├── multimodal_pytorch.py           # Dual-encoder PyTorch late fusion
│   ├── xai_shap.py                     # OOF TreeExplainer SHAP analysis
│   ├── pathway_enrichment.py           # GPL16304 CpG mapping + GSEApy enrichment
│   ├── scientific_audit.py             # Patient overlap & fold-coverage audit
│   ├── clinical_stress_test.py         # Early-vs-Normal & Late-vs-Early stress test
│   ├── external_validation.py          # Zero-shot 450K validation (GSE42752)
│   ├── external_validation_gse48684.py # Zero-shot 450K validation (GSE48684)
│   ├── external_validation_gse193535.py# Zero-shot 450K validation (GSE193535)
│   ├── external_validation_rna.py      # Zero-shot RNA validation (GSE44076)
│   └── external_validation_gse39582.py # Zero-shot RNA validation (GSE39582)
└── notebooks/
    └── 01_sample_alignment.ipynb
```

---

## Quickstart

### 1. Run the Streamlit Portal (No Raw Data Required)
`app.py` reads directly from `reports/`, so you can launch the dashboard immediately after cloning:

```bash
uv sync
uv run streamlit run app.py
```

### 2. Reproduce the Full Pipeline
Place TCGA-COAD raw files (`COAD_clinicalMatrix`, `HiSeqV2`, `HumanMethylation450.gz`, `illuminaMethyl450_hg19_GPL16304_TCGAlegacy`) in `data/raw/` and run from the repository root. The modeling scripts load the full RNA and methylation matrices and need a large amount of memory.

```bash
uv run python src/sample_manifest.py
uv run python src/rna_preprocessing.py
uv run python src/methylation_preprocessing.py
uv run python src/cross-modality-alignment.py
uv run python src/tabular_benchmark.py
uv run python src/multimodal_pytorch.py
uv run python src/xai_shap.py
uv run python src/pathway_enrichment.py
uv run python src/scientific_audit.py
uv run python src/clinical_stress_test.py
```

---

## Honest Limitations

1. **Scarce Internal Normals (`19` samples):** On TCGA-COAD, each misclassified normal sample changes specificity by `5.26%` (`1/19`), which motivated external validation against `300+` unseen normal/adjacent controls across GEO.
2. **Domain Shift & Threshold Calibration (`GSE193535`):** On 100% paired adjacent-normal 450K tissue (`GSE193535`), XGBoost retained `0.8774` ROC-AUC but dropped to `3.7%` specificity (`52/54` false positives) at the uncalibrated `0.5` cutoff, highlighting adjacent-normal field effects and cross-cohort calibration drift.
3. **Tissue Biopsy vs. Liquid Biopsy:** Both TCGA-COAD and all 5 GEO cohorts are **solid tissue** biopsies (fresh-frozen/FFPE), not cell-free DNA (cfDNA) blood draws.
4. **Staging vs. Detection:** Models strongly separate tumor from normal tissue (`~1.00` AUC), but struggle to separate Late-Stage from Early-Stage tumors (`0.7226` AUC).
