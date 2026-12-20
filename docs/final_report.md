# OncoOmics XAI — Final Research Report (CRC Multiomics & Liquid Biopsy)

**Project Scope:** Explainable colorectal cancer (CRC) multiomics research framework spanning primary tumor tissue (`TCGA-COAD` + 5 independent GEO validation cohorts) and plasma cell-free RNA (`GSE174302`), integrated at the gene, pathway, and evidence-scoring levels without raw cross-compartment feature concatenation.

> **Research Disclaimer:** This system is a research prototype built on public retrospective case-control cohorts. It is **not** a clinically validated screening diagnostic and is not comparable to prospective, average-risk, colonoscopy-confirmed trials (e.g., PREEMPT CRC).

---

## 1. Dual-Track Architecture & System Engineering

1. **Track A — Tissue Multiomics (`TCGA-COAD` + External GEO):** Patient-grouped RNA-seq + DNA methylation classification, out-of-fold SHAP attribution, CpG-to-gene mapping, GSEApy pathway enrichment, and external validation across 5 independent GEO cohorts (`GSE48684`, `GSE42752`, `GSE193535`, `GSE44076`, `GSE39582`).
2. **Track B — Liquid Biopsy (`GSE174302` Plasma cfRNA):** Intron-spanning and all-reads cfRNA quantification (`log1p(CPM)`), fold-internal feature selection (`VarianceThreshold` + `SelectKBest`), multi-model benchmarking (`LogisticRegression`, `RandomForest`, `XGBoost`, `LightGBM`), calibration/entropy auditing, and linear log-odds patient explanations.
3. **Cross-Pipeline Integration:** Independent gene-level overlap (Fisher's exact test), pathway-level convergence (`KEGG_2021_Human`, `GO_Biological_Process_2023`), and a transparent 0–100 multi-compartment evidence score (`score_cross_compartment_evidence`).
4. **Interactive Delivery:** Unified Streamlit portal (`app.py` + `src/oncoomics/liquid_biopsy_ui.py`) exposing **8 tabs**:
   - `Performance`
   - `External validation`
   - `Stress test & audit`
   - `Sample explanation`
   - `Biomarkers`
   - `Pathways`
   - `Liquid Biopsy (cfRNA)`
   - `Tissue–Plasma Integration`

### Local Environment & Reproducibility Notes
- **8 GB RAM Optimization:** All preprocessing, modeling, and explanation scripts enforce `float32` arrays, explicit deletion of intermediate matrices, and aggressive garbage collection (`gc.collect()`).
- **Scikit-Learn 1.10+ Compatibility:** Replaced deprecated `LogisticRegression(C=0.1)` with `LogisticRegression(alpha=10.0)` (`alpha = 1/C`) across modeling and XAI modules. Verified to give identical coefficients, so results are unchanged.
- **Bootstrap Runtime Optimization:** Lowered `n_boot` from `1000` to `300` inside `cfrna_model.py` to avoid `average_precision_score` array-API dispatch bottlenecks during 24-run CV benchmarking.

---

## 2. Phase 0 — Dataset Feasibility & Acquisition Audit

A master manifest (`data/manifests/dataset_manifest.csv`, `1,586` records) and feasibility audit (`reports/liquid_biopsy/dataset_feasibility/feasibility_summary.csv`) were completed across the liquid-biopsy cohorts (status vocabulary in [`status.md`](status.md)). `GSE83353` was later audited and `dropped` ([`gse83353_feasibility.md`](gse83353_feasibility.md)). The table below keeps the Phase 0 findings; later changes are noted in the Status column:

| Dataset | Modality | Status | Finding |
| :--- | :--- | :--- | :--- |
| **`GSE174302`** | Plasma cfRNA | **`internally_evaluated`** (center-confounded; see section 6 and [`cfrna_audit.md`](cfrna_audit.md)) | `230/230` samples matched to matrices (`54` CRC, `46` Healthy, `130` Other Cancers: `37` Stomach, `35` Lung, `31` Esophagus, `27` Liver). |
| **`GSE186607`** | Plasma Multiomics | **`metadata_audited`** | `404` records (`127 pico`, `98 me`, `86 wgs`, `49 qia`, `15 T`, `15 N`, `14 PBMC`); feasibility audit completed ([`gse186607_feasibility.md`](gse186607_feasibility.md)); no pipeline implemented. |
| **`GSE263030`** | Plasma 5hmC | **`blocked`** (labels unresolved) | `19,100 × 602` count matrix available, but GEO SOFT lacks case/control and time-to-diagnosis labels. |
| **`GSE124600`** | Plasma 5mC | **`blocked`** at Phase 0, now **`internally_evaluated`** (internal CV only, technical-only models match it, not `validated`; see [`cfdna_methylation_audit.md`](cfdna_methylation_audit.md)) | At Phase 0 the `nodup` supplementary matrix contained only `6` samples (`3` `Pcrc`, `3` `Pn`). The later Phase 4 audit used the `dup1.5` matrix with `268` plasma samples (`139` CRC, `129` normal) and ran an internal 5-fold benchmark ([`cfdna_blockers_audit.md`](cfdna_blockers_audit.md)). |
| **`EGAD00001008999`** | Plasma WGS (not a dedicated 5mC/5hmC dataset) | **`dropped`** | Excluded due to controlled-access restrictions and stage-IV-only cases. |

---

## 3. Track A — Tissue Multiomics & External Validation

- **Patient-Grouped 5-Fold CV (`TCGA-COAD`):** Verified `0` patient overlap across folds (`1.0000` mean ROC-AUC).
- **Calibration & Reliability:** `Brier score = 0.0146`.
- **Patient-Aware Label Permutation (`T05`):** `p = 0.0476` against patient-preserving label permutations.
- **Independent External GEO Validation:** Processed and evaluated across 5 external methylation and RNA expression cohorts (`GSE48684`, `GSE42752`, `GSE193535`, `GSE44076`, `GSE39582`), saving metrics, ROC/PR curves, and confusion matrices under `reports/`.

---

## 4. Track B — Liquid Biopsy Benchmark (`GSE174302` Plasma cfRNA)

Preprocessing (`src/oncoomics/pipelines/liquid_biopsy/preprocessing/cfrna.py`) aligned `230` samples to the manifest, filtered features present in `< 10%` of samples, and applied `log1p(CPM)` normalization:
- **`intron_spanning`:** `230` samples × `38,095` filtered features (`83,919` sparse features dropped).
- **`all_reads`:** `230` samples × `59,050` filtered features (`80,293` sparse features dropped).

### 4.1 5-Fold Stratified CV Performance (`intron_spanning`)

| Task | Best Feature Set & Model | ROC-AUC (95% CI) | PR-AUC | Sens @ 90% Spec | Sens @ 95% Spec | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`CRC_vs_Healthy`** (`54` vs. `46`) | **`mRNA_only` + `LogisticRegression`** | **`0.9513`** (`0.9120–0.9797`) | `0.9619` | `83.3%` | **`79.6%`** | `0.0957` |
| **`CRC_vs_Healthy`** (`54` vs. `46`) | `all_cfrna` + `LogisticRegression` | `0.9416` (`0.8943–0.9731`) | `0.9527` | `72.2%` | `70.4%` | `0.1004` |
| **`CRC_vs_Healthy`** (`54` vs. `46`) | `circRNA_only` + `XGBoost` | `0.8257` (`0.7461–0.9024`) | `0.8148` | `38.9%` | `20.4%` | `0.1688` |
| **`CRC_vs_OtherCancers`** (`54` vs. `130`) | **`all_cfrna` + `XGBoost`** | **`0.7836`** (`0.7142–0.8460`) | `0.5638` | `38.9%` | **`29.6%`** | `0.1866` |

- **Key Finding:** Plasma `mRNA` drives `CRC_vs_Healthy` discrimination linearly, whereas separating CRC from other GI/thoracic malignancies (`CRC_vs_OtherCancers`) drops linear models to `0.686–0.695` AUC and requires non-linear combinations across `all_cfrna` (`0.7836` AUC).

### 4.2 Calibration & Predictive Uncertainty (`CRC_vs_Healthy`)

- **Confusion Matrix (`n = 100`):** `TP = 50`, `TN = 37`, `FP = 9`, `FN = 4`.
- **Calibration:** `Brier score = 0.0957`, `ECE = 0.0906`.
- **Uncertainty Separation:** Misclassified samples exhibit nearly **2× higher predictive entropy** than correct predictions (**`0.8679` vs. `0.4362` bits**).
- **Patient-Level Explanations:** Generated exact linear log-odds contributions (`X_va_sc * weights`) for all `100` samples plus representative `TP`, `TN`, `FP`, `FN`, and `Borderline_Highest_Uncertainty` cases.

---

## 5. Cross-Compartment Integration (Tissue vs. Plasma)

- **Plasma Biomarker Stability:** `374` plasma mRNAs were selected in `>= 1` fold, with **`144` stable in `>= 4/5` folds** (`28` upregulated, `116` downregulated), led by `NAP1L1` (up), `DEFA1B` (down), `KIF1C` (down), `ITGAL` (down), `PCNP` (up), and `PGRMC1` (up).
- **Gene-Level Divergence:** Out of `133` TCGA-COAD tissue biomarker genes present in the `14,681`-gene plasma background, only **`2`** overlapped at `>= 1` fold (`CA1`, `HSP90AB1`) and **`0`** in the `>= 4/5`-fold stable set (Fisher `OR = 0.58`, `p = 0.857`).
- **Pathway-Level Divergence (`X06`):** Enrichr identified **`73` unique FDR-significant plasma pathways** (`132` rows), overwhelmingly driven by the `116` downregulated genes—led by `Cytoplasmic Translation (GO:0002181)` (`62/93`, `Adj P = 8.70e-121`) and `Ribosome (KEGG_2021_Human)` (`65/158`, `Adj P = 7.15e-109`). **`0` pathways** overlapped with the `3` FDR-significant tissue pathways (Fisher `p = 1.0`).
- **Interpretation:** Primary-tumor tissue classifiers capture tumor-intrinsic/neuroactive biology, whereas plasma cfRNA classifiers capture a **systemic circulating host/hematopoietic response** (`RPL`/`RPS` ribosomal downregulation and myeloid/erythroid transcripts such as `S100A8`, `S100A9`, `HBA1`, `HBA2`, `HBB`).
- **Evidence Scoring (`B08`):** `score_cross_compartment_evidence` combines tissue fold stability + normalized `|SHAP|` (0–40 pts), plasma fold stability + CRC-vs-Healthy & CRC-vs-OtherCancers Mann-Whitney significance (0–40 pts), and cross-compartment/pathway bonuses (0–20 pts). Across `649` scored biomarkers:
  - `2` **Cross-Compartment (Tissue + Plasma):** `CA1` (`49.15`), `HSP90AB1` (`46.42`)
  - `56` **Plasma CRC-Specific (Stable >=4/5):** led by `S100A8` (`46.54`), `ALB` (`45.81`)
  - `164` **Tissue-Anchored (Stable >=4/5)**
  - `427` **Single-Compartment Candidate**

### 5.1 Platform-Matched Pathway Background Sensitivity (Phase 6)

To verify that Enrichr over-representation hits were not inflated by assay coverage relative to a genome-wide denominator, enrichment was re-run against each modality's measured gene universe (`background_sensitivity.py`):

- **Tissue (`RNA = 20,531`, `GPL16304 Methylation = 34,013`):** `3/3` original significant terms retained; `43` additional `Multiomic_combined` terms gained (including cell-cell adhesion `GO:0098742` and cell junction organization `GO:0034330`).
- **Plasma cfRNA (`mRNA = 14,681`):** `115/132` (`87.1%`) original terms retained; `17` terms lost (including erythrocyte/blood-abundant `Oxygen Transport`, `Carbon Dioxide Transport`, and `Malaria`); `2` mucosal/bacterial defense terms gained (`GO:0002227`, `GO:0050829`).

---

## 6. Phase 8 — Subgroup, Site & Limitations Audit

Subgroup evaluation (`reports/integration/final_validation/gse174302_subgroup_audit.csv`) at fixed healthy-control thresholds (`0.6365` for 90% spec, `0.6936` for 95% spec) revealed:

1. **Collection-Center Confounding** *(requalified in Phase 02, see [`cfrna_audit.md`](cfrna_audit.md): the hospital is stated in the GEO description, all 54 CRC cases come from PKU1H, and 19 of the 46 healthy controls come from the same hospital; CRC vs those 19 gives AUC 0.81, not 0.95)*: All `54` CRC cases carry `CRC-*` prefixes (`Standard_Prefix`), while healthy controls carry center tags (`ChQ`, `PKU`, `HaiB`, `ShH`). Specificity is `100%` on `ChQ` (`21/21`), `HaiB` (`3/3`), and `ShH` (`3/3`), but drops to **`52.6%` (`10/19`) on `PKU`**, indicating substantial inter-center variance.
2. **Age Imbalance:** CRC patients are older than healthy controls (`65.39` vs. `55.39` mean years), though CRC sensitivity at `95%` specificity remains consistent across `Age < 60` (`86.7%`, `n = 15`) and `Age >= 60` (`76.9%`, `n = 39`).
3. **Sex Subgroup:** Male (`n = 62`) achieves `91.9%` accuracy (`80.6%` sens @ 95% spec; `84.6%` spec @ 0.5); Female (`n = 38`) achieves `78.9%` accuracy (`77.8%` sens @ 95% spec; `75.0%` spec @ 0.5).
4. **Generalizability:** Retrospective case-control enrichment does not reflect average-risk screening prevalence, and external liquid-biopsy validation remains open. `GSE124600` has only an internal 5-fold benchmark, `GSE263030` is `blocked` on clinical labels, and `GSE186587` (cfRNA) was evaluated once as a same-hospital cohort in Phase 03 (partial generalisation, not independent validation; see [`cfrna_external_validation.md`](cfrna_external_validation.md)).

---

## 7. Generated Visualization & Artifact Index

| Stage | Output Directory | Key Artifacts |
| :--- | :--- | :--- |
| **cfRNA Preprocessing QC** | `reports/liquid_biopsy/preprocessing/` | `gse174302_{matrix}_qc_summary.png`, `_biotypes.png`, `_sparsity_filter.png` |
| **cfRNA Modeling Benchmarks** | `reports/liquid_biopsy/benchmarks/` | `gse174302_cfrna_benchmark.csv`, `_roc_auc.png`, `_sens_at_spec.png`, `_roc_pr_curves.png`, `_brier_score.png` |
| **Plasma XAI & Calibration** | `reports/liquid_biopsy/explainability/` | `gse174302_plasma_mrna_biomarkers.csv`, `_top20_plasma_mrna.png`, `_volcano.png`, `_fold_stability.png`, `_calibration_curve.png`, `_uncertainty_analysis.png`, `_patient_examples_drivers.png` |
| **Cross-Pipeline Integration** | `reports/integration/cross_pipeline_validation/` | `tissue_plasma_gene_overlap.csv`, `tissue_plasma_overlap_summary.json`, `tissue_plasma_overlap_summary.png` |
| **Pathway Convergence** | `reports/integration/pathway_analysis/` | `gse174302_plasma_pathways.csv`, `tissue_plasma_shared_pathways.csv`, `pathway_convergence_summary.json` |
| **Evidence Scoring** | `reports/integration/biomarker_evidence/` | `cross_compartment_biomarker_evidence.csv`, `cross_compartment_tier_breakdown.png`, `cross_compartment_top20_scores.png`, `evidence_score_distribution.png`, `evidence_tissue_vs_plasma_scatter.png`, `evidence_component_boxplots.png` |
| **Final Subgroup Audit** | `reports/integration/final_validation/` | `gse174302_subgroup_audit.csv`, `gse174302_audit_summary.json` |

---

## Notes added after review

- The `LogisticRegression(alpha=10.0)` change was checked: in scikit-learn 1.10 `alpha` replaces the deprecated `C` (`alpha = 1/C`), and `alpha=10.0` reproduces `C=0.1` coefficients exactly. The plasma logistic-regression numbers stand. See [`architecture.md`](architecture.md).
- The portal has 8 tabs. `docs/README.md` links this file as the research report, and [`reports.md`](reports.md) holds the report directory layout.
