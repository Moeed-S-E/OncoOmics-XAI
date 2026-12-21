# OncoOmics XAI

**Multiomic Early Colorectal Cancer Detection, Explainable Biomarker Discovery & Zero-Shot Cross-Cohort Validation**

> **Research Prototype Disclaimer:** OncoOmics XAI is an academic research and engineering prototype built on public tissue cohorts. It is **not** a clinical diagnostic device and must not be used for medical decision-making.

---

## Overview

**OncoOmics XAI** is an end-to-end, leakage-free multiomic machine learning pipeline for colorectal adenocarcinoma (**TCGA-COAD**) that integrates **RNA-seq gene expression** and **Illumina 450K DNA methylation** to distinguish tumor from normal colon tissue, explain predictions via out-of-fold **SHAP** attributions and **GSEApy** pathway enrichment, and validate generalization zero-shot across **5 independent NCBI GEO cohorts (1,149 unseen samples)**.

The repository is organized as three engines inside one installable package, `oncoomics` (`src/oncoomics/`):

| Engine | Status | Purpose |
| :--- | :--- | :--- |
| **Tissue** (`pipelines/tissue`) | Implemented | TCGA-COAD development cohort, benchmarks, SHAP, stress test, 5 GEO validation cohorts |
| **Liquid biopsy** (`pipelines/liquid_biopsy`) | cfRNA (`GSE174302`) `internally_evaluated` (center-confounded, not externally validated). cfDNA 5mC (`GSE124600`, MCTA-Seq) `internally_evaluated` (internal 5-fold CV only; technical-only models match it; not externally validated). 5hmC (`GSE263030`) `blocked` on withheld labels. Multimodal plasma (`GSE186607`) `metadata_audited` (feasibility candidates only). `GSE83353` `dropped`. EGA plasma WGS (`EGAD00001008999`) `dropped`. Fragmentomics, 5hmC, multimodal fusion and generic methylation modules are zero-byte placeholders, not pipelines | Blood-based CRC classification |
| **Integration** (`integration/`) | Tissue-to-plasma gene overlap, CpG-to-gene mapping, tissue and plasma pathway enrichment, and cross-compartment evidence scoring implemented | Compares biomarkers across engines |

Dataset and module status, known issues and reproducibility details are kept in [`docs/status.md`](docs/status.md), the source of truth for this README.

See [`docs/`](docs/README.md) for architecture, run instructions, report layout and the dataset registry.

### Key Highlights
* **Leakage-Free Patient-Grouped CV:** 5-fold `StratifiedGroupKFold` grouped by `bcr_patient_barcode` across **297 aligned TCGA-COAD samples** (**281 unique patients**, 16 paired tumor/normal donors, **0 patient overlap** across folds).
* **Multi-Modal Deep Learning & Tabular Benchmark:** Compares **PyTorch Dual-Encoder Late Fusion**, **Random Forest**, **XGBoost**, and **LightGBM** across `RNA_only`, `Meth_only`, and `Multiomic_Fusion`.
* **Explainable AI & Biological Grounding:** Out-of-fold `TreeExplainer` SHAP rankings, CpG-to-gene mapping (`GPL16304`), and `GSEApy` enrichment (`KEGG_2021_Human`, `GO_Biological_Process_2023`).
* **Clinical Stage Stress Test:** Verifies **1.0000 OOF ROC-AUC** on Early-Stage (Stage I–II) vs. Normal, while honestly quantifying the drop to **0.7226 OOF ROC-AUC** on Late-Stage (III–IV) vs. Early-Stage (I–II).
* **5-Cohort Zero-Shot External Validation (1,149 Unseen Samples):**
  * **450K Methylation (3 cohorts, 318 samples):** `GSE42752`, `GSE48684` (**92.9% sensitivity at 97.6% specificity on precancerous adenomas**), and `GSE193535` (paired adjacent normals exposing probability calibration shift).
  * **RNA Expression (2 cohorts, 831 samples):** `GSE44076` (**0 false positives across 148 healthy + adjacent normals**) and `GSE39582` (**0.9996 ROC-AUC**, 100% specificity).
* **Statistical Controls (Phase 1B):** Bootstrap 95% CIs, calibration (Brier, ECE) and patient-aware label-permutation test on RNA-only XGBoost (`src/oncoomics/evaluation/`).
* **Liquid-Biopsy cfRNA Benchmark (`GSE174302`):** 5-fold CV on plasma cfRNA, CRC vs. healthy reaches `0.951` ROC-AUC (logistic regression, mRNA features, best of 12 configurations), but this is mostly a collection-centre effect: against healthy samples from the CRC hospital the AUC is `0.81` (`19` healthy, CI `0.67`-`0.93`). Status `internally_evaluated`, not a validated biomarker. See [`docs/cfrna_audit.md`](docs/cfrna_audit.md).
* **Tissue-Plasma Integration:** Gene-level overlap, pathway-level overlap and a 0-100 cross-compartment evidence score for `649` candidate biomarkers.
* **Confounding Audit (Phase 02):** Metadata-only controls, healthy-only centre prediction (AUC `1.0`), within-centre evaluation and a leakage review of `GSE174302`. Leave-one-centre-out validation is impossible because all CRC samples come from one hospital.
* **Interactive Streamlit Portal:** 7-page report-exploration dashboard (`app.py`) reading precomputed artifacts from `reports/`; the portal is report-only, uses redacted sample labels, and does not provide clinical predictions. See the [portal guide](docs/portal_guide.md) and [Phase 07 audit report](docs/phase_reports/phase_07_portal_reproducibility.md).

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

*Phase 01 audit:* seed-42 results were reproduced exactly (RF and XGBoost, all three modalities) and repeated for seeds 43 and 44. The benchmark is saturated, with AUC `1.0` for several models and only 19 normals, so it cannot rank models. Multimodal fusion shows no gain over RNA-only or methylation-only (paired donor-bootstrap ΔAUC CIs include 0), and RNA-only is the simpler equal option. Details: [`docs/tissue_audit.md`](docs/tissue_audit.md).

---

### 2. Clinical Stage Stress Test (`oncoomics.pipelines.tissue.evaluation.clinical_stress_test`)

| Task | Samples | Best Model | OOF ROC-AUC | OOF PR-AUC | OOF F1 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Early Stage (I–II) vs. Normal** | `150` vs. `19` | Random Forest | **1.0000** | **1.0000** | **1.0000** |
| **Early Stage (I–II) vs. Normal** | `150` vs. `19` | XGBoost | **1.0000** | **1.0000** | 0.9967 |
| **Late Stage (III–IV) vs. Early Stage (I–II)** | `116` vs. `150` | Random Forest | **0.7226** | — | 0.6303 |
| **Late Stage (III–IV) vs. Early Stage (I–II)** | `116` vs. `150` | XGBoost | 0.7022 | — | 0.5752 |

*Takeaway:* Tumor-vs-normal separation holds completely for Stage I–II tumors in this retrospective bulk-tissue comparison (19 normals), whereas molecular differences between early and late invasive stages are substantially weaker (`0.7226` ROC-AUC, donor-level 95% CI `0.657`–`0.777`). Stage I, II, III and IV were not compared with normals separately, and this is not population-screening validation.

![Clinical stress test ROC and PR curves](reports/clinical_stress_test_roc_pr.png)
![Clinical stress test metrics](reports/clinical_stress_test_metrics.png)
![Clinical stress test confusion matrices](reports/clinical_stress_test_confusion_matrices.png)

---

### 3. Zero-Shot External Validation (5 Independent NCBI GEO Cohorts, `1,149` Samples)

Models were trained strictly on **TCGA-COAD** and evaluated zero-shot without cohort-level retraining. For RNA expression microarrays (`GPL13667`, `GPL570`), per-sample z-score normalization was applied across shared genes to align RNA-seq and microarray scales.

| Cohort | Modality | Task (`Pos` vs `Neg`) | Top model by external AUC* | ROC-AUC | Sensitivity | Specificity |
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

\* **Requalified in Phase 01.** The model shown per cohort is the best of three by *external* ROC-AUC, so these rows carry selection optimism (threshold fixed at 0.5, no tuning). Ranges over the three models: GSE42752 AUC 0.980 to 0.992 (specificity 82.9% to 95.1%); GSE48684 CRC 0.987 to 0.995, adenoma 0.975 to 0.987; GSE193535 AUC 0.877 to 0.917 (specificity 3.7% to 81.5%); GSE44076 0.998 to 1.000; GSE39582 0.998 to 0.9996 (specificity 94.7% to 100%). The two RNA cohorts are zero-shot *after* unsupervised per-sample z-scoring. GSE39582's 19 normals were all extracted with a method used by no tumour, and GSE44076 holds only stage II MSS tumours. GSE44076, GSE193535 and GSE42752 are paired designs, and the intervals here are sample-level. No TCGA overlap was found, but participant-level independence cannot be proven from IDs. See [`docs/tissue_audit.md`](docs/tissue_audit.md).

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

* **OOF SHAP Feature Attribution (`oncoomics.explainability.shap_analysis`):** Among the top 50 SHAP features in Early-Fusion XGBoost, **41 are RNA genes** and **9 are CpG probes** (top CpG: `cg22098115` at #15). Core 5/5-fold stable RNA drivers include `DHRS11`, `OTOP2`, `KIAA1199`, `GLTP`, `CLEC3B`, and `GCG`.
* **Biomarker Stability & Mapping (`oncoomics.integration.pathways.enrichment`):** **`152` RNA genes** and **`130` CpG probes** (mapped via `GPL16304` to **`67` unique genes**, `216` combined) were selected across all 5 CV folds.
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

## Statistical Controls on TCGA-COAD (Phase 1B)

Run by `oncoomics.evaluation.permutation_tests` on RNA-only XGBoost with the same 5-fold patient-grouped CV. Outputs are in `reports/tissue/`.

| Metric | Value | 95% bootstrap CI |
| :--- | :---: | :---: |
| ROC-AUC | `0.9992` | `0.9970`–`1.0000` |
| PR-AUC | `0.9999` | `0.9998`–`1.0000` |
| Sensitivity | `0.9964` | `0.9892`–`1.0000` |
| Specificity (`0.5` cutoff) | `0.7895` | `0.5789`–`0.9474` |

* **Permutation test:** 20 patient-aware label permutations gave a null ROC-AUC of `0.716 ± 0.073`. With 20 permutations the smallest possible p-value is `1/21 = 0.0476`, which is what was observed, so the test is limited by the permutation count. *Phase 01 update:* with 200 permutations (selection and fitting repeated inside each) the donor-structured null is `0.715 ± 0.070` and a chance-level global null is `0.495 ± 0.096`. Neither null reached the observed AUC (`0.9998`), so `p = 1/201 = 0.005` is the floor. The donor-structured null is not centred on 0.5 because about half of the 16 paired normals keep their label.
* **Confidence intervals:** the table above resamples samples, not donors. Donor-level CIs for the same models are in `reports/tissue/audit/model_evaluation_cluster_ci.csv` (for example RNA XGBoost specificity `0.8947`, donor CI `0.7368`–`1.0`).
* **Calibration:** Brier `0.0146`, ECE `0.0909`. The 19 normals again limit the specificity estimate.

---

## Liquid Biopsy: Plasma cfRNA (`GSE174302`)

> **Phase 02 audit (read first).** The `0.951` below reproduces exactly but is not evidence of a disease signal. All `54` CRC samples come from one hospital (Peking University First Affiliated Hospital, `PKU1H`, stated in the GEO description). The same model scores CRC against healthy samples from another hospital at AUC `0.999` and against the `19` same-hospital healthy samples at `0.883`; trained and tested inside that hospital it reaches `0.809` (CI `0.672`-`0.932`, permutation p = 0.005 at the floor of 200 permutations). Healthy-only expression predicts hospital with AUC `1.0`. Non-expression metadata alone gives AUC `0.86` (identifier format, hospital, age, sex). Age is not adjusted (CRC are about 10 years older). Leave-one-centre-out validation is impossible, and no donor identifier exists. The earlier `0.5238` "within-centre" figure is liver cancer vs healthy, not CRC. Status: `internally_evaluated`. Details: [`docs/cfrna_audit.md`](docs/cfrna_audit.md).

Phase 4 benchmark of 5-fold `StratifiedKFold` on intron-spanning cfRNA features (`log1p` CPM, top `200` features per fold). The cohort metadata used here contains no patient identifier, so the folds are not patient-grouped. Results are in `reports/liquid_biopsy/benchmarks/`.

| Task | Samples | Best model / features | ROC-AUC (95% CI) | Sens. @ 95% spec. |
| :--- | :--- | :--- | :---: | :---: |
| CRC vs. Healthy | `54` vs `46` | Logistic regression, `mRNA_only` | `0.951` (`0.912`–`0.980`) | `0.796` |
| CRC vs. Other Cancers | `54` vs `130` | XGBoost, `all_cfrna` | `0.784` (`0.714`–`0.846`) | `0.296` |

circRNA-only features were weaker (best `0.826` for CRC vs. healthy). Plots: `reports/liquid_biopsy/benchmarks/gse174302_cfrna_roc_pr_curves.png`.

**Calibration and uncertainty (CRC vs. healthy, `n = 100`):** `TP = 50`, `TN = 37`, `FP = 9`, `FN = 4`. Brier `0.0957`, ECE `0.0906`. Misclassified samples have higher predictive entropy than correct ones (`0.868` vs. `0.436` bits). Per-sample log-odds contributions are in `reports/liquid_biopsy/explainability/`.

**Tissue-to-plasma overlap (`reports/integration/cross_pipeline_validation/`):** Of `277` tissue biomarker genes, `133` are measured in plasma. Only `CA1` and `HSP90AB1` appear among the `374` plasma-selected mRNAs in any fold, and none are stable in 4 of 5 folds (Fisher `p = 0.857`). The tissue biomarkers therefore do not transfer to plasma in this analysis. `144` plasma mRNAs are stable in at least 4 of 5 folds.

**Pathway overlap (`reports/integration/pathway_analysis/`):** `73` plasma pathways are FDR-significant (`Adj P < 0.05`), led by cytoplasmic translation and ribosome terms driven by downregulated `RPL`/`RPS` genes. None overlap with the `3` significant tissue pathways.

**Platform-matched background sensitivity (`reports/integration/pathway_analysis/`):** To verify that Enrichr over-representation hits were not inflated by assay coverage relative to a genome-wide denominator, enrichment was re-run against each modality's measured gene universe (`background_sensitivity.py`):
- **Tissue (`RNA = 20,531`, `GPL16304 Methylation = 34,013`):** `3/3` original significant terms retained; `43` additional `Multiomic_combined` terms gained (including cell-cell adhesion `GO:0098742` and cell junction organization `GO:0034330`).
- **Plasma cfRNA (`mRNA = 14,681`):** `115/132` (`87.1%`) original terms retained; `17` terms lost (including erythrocyte/blood-abundant `Oxygen Transport`, `Carbon Dioxide Transport`, and `Malaria`); `2` mucosal/bacterial defense terms gained (`GO:0002227`, `GO:0050829`).

**Evidence score (`reports/integration/biomarker_evidence/`):** `649` genes are scored 0-100 and placed in four tiers: `2` cross-compartment (`CA1`, `HSP90AB1`), `56` plasma CRC-specific, `164` tissue-anchored and `427` single-compartment candidates. The score is a transparent heuristic, not a validated predictor.

**Subgroup and center audit (`reports/integration/final_validation/`):** All `54` CRC samples share one ID prefix, while healthy controls carry collection-center tags (the title prefix encodes the disease, so it is not a centre; the hospital comes from the GEO description, see Phase 02 below). Specificity at the `0.5` cutoff is `100%` for `ChQ` (`21/21`) but `52.6%` (`10/19`) for `PKU`, so part of the plasma signal may reflect center rather than disease. CRC patients are older than healthy controls (`65.4` vs. `55.4` mean years).

**Plasma cfDNA 5mC (`GSE124600`, MCTA-Seq):** `268` plasma samples (`139` CRC, `129` normal), `200,680` loci. Internal 5-fold `StratifiedKFold` gives ROC-AUC `0.8295` for CRC vs. normal and `0.8351` for stage I-II vs. normal (`93` vs. `129`). The folds are sample-level because the metadata has no donor identifier, so donor independence is not shown. *Phase 04 audit:* the numbers reproduce exactly, but a model built only from technical variables (detected loci, depth, sample serial number) reaches AUC `0.827`, equal to the locus model, and all `53` loci stable across folds track the number of detected loci. The result is not evidence of disease-specific methylation. GEO holds `274` plasma records, of which `268` are used. This is a retrospective case-control benchmark with no external 5mC cohort. Details: [`docs/cfdna_methylation_audit.md`](docs/cfdna_methylation_audit.md).

**Other plasma datasets:** `GSE186607` (`404` GSMs, `144` donors) is `metadata_audited`. Its subseries `GSE186587` (cfRNA) was used in Phase 03 as an evaluation cohort for the `GSE174302` pipeline: a frozen within-centre model reaches AUC `0.748` (95% CI `0.645`-`0.844`, `41` CRC vs `50` healthy), which is partial generalisation. It is not independent validation. All its samples come from the same hospital as the discovery CRC samples, the result does not clearly exceed age alone (AUC `0.699`), and `44` of `50` healthy samples carry an undocumented `mix` title against `3` of `41` CRC ([`docs/cfrna_external_validation.md`](docs/cfrna_external_validation.md)). `GSE186575` (MeDIP-seq, distinct from MCTA-Seq) is a GO candidate and `GSE186573` (DNA copy number) a secondary candidate, not implemented pipelines. Donors `CRC-2384058` and `CRC-2399129` are in `GSE174302` and in the tissue subseries `GSE211831`, not in `GSE186587`. `GSE83353` (n=10, CEL-only) and EGA `EGAD00001008999` (controlled access, stage IV only) are `dropped`.

The full liquid-biopsy and integration write-up is in [`docs/final_report.md`](docs/final_report.md).

---

## Documentation

| File | Content |
| :--- | :--- |
| [`docs/README.md`](docs/README.md) | Index |
| [`docs/architecture.md`](docs/architecture.md) | Package layout, configuration, path handling, design rules |
| [`docs/pipelines.md`](docs/pipelines.md) | Ordered commands for every workflow, inputs and outputs |
| [`docs/reports.md`](docs/reports.md) | Report directory layout and which files the portal reads |
| [`docs/final_report.md`](docs/final_report.md) | Research report for the liquid-biopsy, integration and audit work |
| [`docs/dataset_registry.md`](docs/dataset_registry.md) | Every dataset, its modality, location and use |
| [`docs/migration_audit.md`](docs/migration_audit.md) | Record of the move from flat scripts to the package |

---

## Repository Structure

```text
├── app.py                        # 8-tab Streamlit XAI & Validation Portal (reads reports/)
├── pyproject.toml                # uv project, installs the `oncoomics` package (Python 3.12+)
├── requirements.txt              # uv export for Streamlit Cloud deployment
├── configs/                      # YAML: project paths, datasets, tissue and liquid-biopsy settings
├── src/oncoomics/
│   ├── core/                     # config loading, central paths, logging, seeds
│   ├── data/                     # loaders (TCGA, GEO), manifest builders, validation stubs
│   ├── pipelines/
│   │   ├── tissue/               # preprocessing, models, evaluation (TCGA-COAD + 5 GEO cohorts)
│   │   └── liquid_biopsy/        # cfRNA and cfDNA 5mC implemented; 5hmC, fragmentomics, fusion are empty placeholders
│   ├── explainability/           # OOF SHAP (shap_analysis.py), plasma explanations (plasma_explanations.py)
│   ├── evaluation/               # metrics, scientific audit, bootstrap CIs, calibration, permutation tests, site audit
│   ├── integration/              # CpG-to-gene, pathway enrichment, tissue-plasma comparison, evidence scoring
│   ├── liquid_biopsy_ui.py       # Streamlit renderers for the liquid-biopsy and integration tabs
│   └── reporting/                # empty stubs
├── tests/                        # pytest: config, paths, manifest, patient groups
├── reports/                      # precomputed CSV/JSON metrics and PNG figures
├── data/                         # git-ignored raw, interim, reference and manifest data
├── models/  experiments/  notebooks/   # reserved per-engine folders
└── docs/                         # architecture, pipelines, reports, dataset registry
```

Scripts that used to live in `src/*.py` are now modules of the package. The mapping is in [`docs/migration_audit.md`](docs/migration_audit.md).

---

## Quickstart

### 1. Run the Streamlit Portal (No Raw Data Required)
`app.py` reads directly from `reports/`, so you can launch the dashboard immediately after cloning:

```bash
uv sync
uv run streamlit run app.py
```

### 2. Run the Tests

```bash
uv run pytest
```

### 3. Start the Research Portal

```bash
uv run streamlit run app.py
```

The portal explores existing report artifacts only. It does not retrain models or provide a prediction interface. Use [`docs/portal_guide.md`](docs/portal_guide.md) for scope and [`docs/reproducibility.md`](docs/reproducibility.md) for audit generation.

### 4. Reproduce the Tissue Pipeline
Place the TCGA-COAD raw files and GEO cohorts where `configs/datasets.yaml` expects them (see [`docs/dataset_registry.md`](docs/dataset_registry.md), which also lists the expected folder layout). Each step is a module run from the repository root. The modeling steps load the full RNA and methylation matrices and need a large amount of memory.

```bash
uv run python -m oncoomics.data.manifests.build_manifest
uv run python -m oncoomics.pipelines.tissue.preprocessing.rna
uv run python -m oncoomics.pipelines.tissue.preprocessing.methylation
uv run python -m oncoomics.pipelines.tissue.preprocessing.alignment_check
uv run python -m oncoomics.pipelines.tissue.models.tabular
uv run python -m oncoomics.pipelines.tissue.models.multimodal
uv run python -m oncoomics.explainability.shap_analysis
uv run python -m oncoomics.integration.pathways.enrichment
uv run python -m oncoomics.evaluation.scientific_audit
uv run python -m oncoomics.pipelines.tissue.evaluation.clinical_stress_test
```

The liquid-biopsy, integration, external-validation and Phase 1B commands are in [`docs/pipelines.md`](docs/pipelines.md). To re-run without overwriting published results, set `ONCOOMICS_REPORT_OUTPUT_DIR` to another directory.

---

## Honest Limitations

1. **Scarce Internal Normals (`19` samples):** On TCGA-COAD, each misclassified normal sample changes specificity by `5.26%` (`1/19`), which motivated external validation against `300+` unseen normal/adjacent controls across GEO.
2. **Domain Shift & Threshold Calibration (`GSE193535`):** On 100% paired adjacent-normal 450K tissue (`GSE193535`), XGBoost retained `0.8774` ROC-AUC but dropped to `3.7%` specificity (`52/54` false positives) at the uncalibrated `0.5` cutoff, highlighting adjacent-normal field effects and cross-cohort calibration drift.
3. **Tissue Results Are Not Blood Results:** TCGA-COAD and all 5 GEO validation cohorts are **solid tissue** (fresh-frozen/FFPE). The only blood-based result is the small cfRNA benchmark (`100` samples for CRC vs. healthy), and tissue biomarkers did not overlap with plasma-selected genes.
4. **Staging vs. Detection:** Models strongly separate tumor from normal tissue (`~1.00` AUC), but struggle to separate Late-Stage from Early-Stage tumors (`0.7226` AUC).
5. **Plasma Folds Are Not Patient-Grouped:** The `GSE174302` metadata has no patient identifier, so repeated samples from one donor, if any, cannot be excluded from the cfRNA folds.
   **Plasma Center Confounding:** All CRC samples come from one hospital (PKU1H) and only 19 of the 46 healthy controls come from it, so centre and disease overlap heavily but not completely (see the Phase 02 audit), and no second plasma cohort was usable for external validation (`GSE124600` has an internal benchmark only, and `GSE263030` is blocked).
6. **Permutation Test Resolution:** Phase 1B used 20 permutations, so the smallest possible p-value is `0.0476`.
7. **Report Layout Is Mid-Migration:** The original tissue reports are still in the flat `reports/` directory, which `app.py` reads. New outputs go to `reports/<engine>/<category>/` (see [`docs/reports.md`](docs/reports.md)).
