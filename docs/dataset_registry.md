# Dataset registry

Machine-readable version: `configs/datasets.yaml`. Paths are relative to the repository root and are the locations the code expects. `data/` is git-ignored, so none of these files are in the repository. See "Known data issues" at the end: the raw files on the author's machine have not yet been moved to these locations.

## Tissue development cohort

| Dataset | Source | Content | Location |
| :--- | :--- | :--- | :--- |
| TCGA-COAD clinical | UCSC Xena TCGA legacy hub | `COAD_clinicalMatrix` | `data/raw/tissue/tcga_coad/clinical/` |
| TCGA-COAD RNA-seq | UCSC Xena | `HiSeqV2` (and `.gz`), log2-normalized | `data/raw/tissue/tcga_coad/rna/` |
| TCGA-COAD methylation | UCSC Xena | `HumanMethylation450.gz`, beta values | `data/raw/tissue/tcga_coad/methylation/` |
| Derived | this repo | sample manifest (297 x 7), RNA (297 x 20,530), methylation (485,577 x 297) | `data/interim/tissue/*.parquet` |

The manifest has 278 primary tumors (label 1) and 19 solid tissue normals (label 0) from 281 unique patients, 16 of them with paired tumor and normal samples.

## Tissue external validation (GEO, zero-shot only)

| Accession | Modality | Platform | Samples used | Location |
| :--- | :--- | :--- | :--- | :--- |
| GSE42752 | 450K methylation | | 22 CRC, 41 normal | `data/raw/tissue/geo/GSE42752/GSE42752_series_matrix.txt.gz` |
| GSE48684 | 450K methylation | | 64 CRC, 42 adenoma, 41 normal | `data/raw/tissue/geo/GSE48684/GSE48684_family.soft.gz` |
| GSE193535 | 450K methylation | | 54 CRC, 54 paired adjacent normal | `data/raw/tissue/geo/GSE193535/GSE193535_series_matrix.txt.gz` |
| GSE44076 | RNA microarray | GPL13667 | 98 stage II CRC, 98 adjacent normal, 50 healthy | `data/raw/tissue/geo/GSE44076/GSE44076_series_matrix.txt.gz` |
| GSE39582 | RNA microarray | GPL570 | 566 tumors, 19 normal | `data/raw/tissue/geo/GSE39582/GSE39582_series_matrix.txt.gz` |
| GSE131013 | unknown | | not used | `data/raw/tissue/geo/GSE131013/` |

The five used cohorts total 1,149 samples. GSE131013 is a 13 KB series matrix that no module reads.

## Reference annotations

| File | Use | Location |
| :--- | :--- | :--- |
| `illuminaMethyl450_hg19_GPL16304_TCGAlegacy` | CpG-to-gene mapping (hg19) | `data/reference/platform_annotations/` |
| `GPL570.annot.gz` | GSE39582 probe-to-gene map | `data/reference/platform_annotations/` |
| `hugo_gencode_good_hg19_V24lift37_probemap` | RNA gene probemap, not used by any module | `data/reference/gene_annotations/` |
| `GPL13667` | GSE44076 probe-to-gene map, downloaded by GEOparse on first run | `data/reference/platform_annotations/` |

`data/reference/genome/` is reserved and empty.

## Liquid-biopsy cohorts (plasma)

Raw files are in `data/raw/liquid_biopsy/<accession>/`. GSM counts come from `reports/liquid_biopsy/dataset_feasibility/feasibility_summary.csv`. Status vocabulary and definitions: [`status.md`](status.md). `configs/datasets.yaml` carries the same values. No cohort is `externally_validated` (older name `validated`): no plasma cohort has passed independent external validation. `GSE174302` is `internally_evaluated`. A combined manifest of the inspected cohorts is in `data/manifests/dataset_manifest.csv`.

| Accession | Modality | Cohort size | Status | Availability | Implementation | Validation | Major limitations | Next action |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `GSE174302` | cfRNA (intron-spanning counts) | 230 (54 CRC, 46 healthy, 130 other cancers) | `internally_evaluated` | Public | Preprocessing, 5-fold benchmark, explanations, confounding audit | Internal CV only; not externally validated | All 54 CRC samples come from one hospital (PKU1H, from the GEO description), shared by 19 of 46 healthy samples; the other 27 healthy samples come from other hospitals. Baseline AUC `0.9513` is mostly a centre effect (CRC vs same-hospital healthy `0.88`; trained within PKU1H `0.81`, CI `0.67`-`0.93`, 19 healthy). Healthy-only centre prediction AUC `1.0`. No donor identifier; centre-held-out validation impossible. The historical `0.5238` is liver cancer, not CRC ([`cfrna_audit.md`](cfrna_audit.md)) | Evaluate on an independent cohort with CRC at several centres (candidate `GSE186587`) |
| `GSE124600` | cfDNA 5mC (MCTA-Seq) | 340 GSM records; 268 plasma samples used (139 CRC, 129 normal), 200,680 unique loci | `internally_evaluated` | Public (`dup1.5` supplementary matrix) | `preprocessing/cfdna_methylation.py`, `models/cfdna_methylation_model.py` | Internal CV only; not externally validated | Sample-level `StratifiedKFold`; no donor identifier, so donor independence is not shown. Reproduced exactly in Phase 04: CRC vs. normal AUC `0.8295`, stage I-II vs. normal `0.8351`. Technical variables alone reach AUC `0.827` and the 53 stable loci all track the number of detected loci, so the result is not evidence of disease-specific methylation. GEO holds 274 plasma records; the other 6 are in the `nodup1.5` file and are not used ([`cfdna_methylation_audit.md`](cfdna_methylation_audit.md)) | Find an independent 5mC cohort; identify donors before any grouped split |
| `GSE263030` | cfDNA 5hmC (5hmC-Seal, PLCO) | 602 samples, 19,100 x 602 count matrix | `blocked` | Public counts; labels withheld by NCI CDAS | None (`cfdna_5hmc.py` is a zero-byte placeholder); label and data audit only | None | No case/control, timing, age, sex, race or matching fields in GEO; counts are integers and may be raw despite the 'normalised' text. Labels must not be inferred from sample IDs ([`cfdna_methylation_audit.md`](cfdna_methylation_audit.md)) | Obtain approved NCI CDAS access |
| `GSE186607` | Plasma multiomics superseries | 404 GSMs, 144 donors (47 CRC, 61 NC, 36 STAD) | `metadata_audited` | Public processed matrices (~58.6 MB) | Evidence-integration tooling | Cohort/donor audit | Donors `CRC-2384058` and `CRC-2399129` appear in `GSE174302` and in the tissue subseries `GSE211831` (not in `GSE186587`). GSE186587, GSE186575 and GSE186573 share individual keys within GSE186607, so agreement across them is not independent replication. | Use cohort-level evidence only; matched fusion is blocked |
| `GSE83353` | cfRNA (HuGene 1.0 ST, GPL10739) | 10 (3 CRC, 3 healthy, 4 adenoma) | `dropped` | Public (`.CEL.gz`) | None | None | Empty series matrix, exon-level arrays incompatible with the stranded RNA-seq workflow, healthy controls all younger females ([`gse83353_feasibility.md`](gse83353_feasibility.md)) | None |
| `EGAD00001008999` | cfDNA whole-genome sequencing (fragmentomics source) | ~109.9 GB | `dropped` | Controlled access (EGA) | None | None | Stage-IV-only CRC cases. A WGS dataset, not a dedicated 5mC or 5hmC dataset. Excluded from the active acquisition plan | None. Fragmentomics stays a future capability |

### GSE186607 subseries (feasibility findings only)

Decisions come from [`gse186607_feasibility.md`](gse186607_feasibility.md). No subseries is `externally_validated`. `GSE186587` is `implemented` as an evaluation cohort: a frozen-model evaluation was run once ([`cfrna_external_validation.md`](cfrna_external_validation.md)). The others stay candidates.

| Subseries | Assay | CRC / NC / STAD donors | Decision | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `GSE186587` | Plasma cfRNA | 41 / 50 / 36 | `internally_evaluated`; ready for evidence integration | Phase 03: all 127 samples are from PKU1H, the discovery CRC hospital; no patient identifier; 44 of 50 healthy samples carry an undocumented `mix` title against 3 of 41 CRC. Primary model AUC 0.748 (CI 0.645 to 0.844), partial generalisation. The 2 'overlapping donors' are tissue samples of `GSE211831`, not part of `GSE186587` |
| `GSE186575` | Plasma MeDIP-seq | 32 / 31 / 35 | `implemented`; evidence only | Antibody-enrichment CPM is not a methylation fraction or MCTA-Seq 5mC. Promoter-level mapping is documented; no formal frozen model |
| `GSE186573` | Plasma DNA copy number (WGS) | 26 / 25 / 35 | `implemented`; evidence only | CPM/depth are coverage proxies, not segmented CN calls. Low tumour-fraction and technical sensitivity limit interpretation |
| `GSE186595` | Plasma miRNA | 16 / 20 / 13 | Deferred | Low sample count |
| `GSE211831` | Tissue RNA | 15 / 0 / 0 | Deferred | Exploratory paired tissue-plasma comparison |
| `GSE218999` | PBMC RNA | 8 / 6 / 0 | Deferred | Exploratory blood-background reference |

### GSE174302 files

| File | Content |
| :--- | :--- |
| `GSE174302_intron-spanning-available-samples.txt.gz` | Intron-spanning cfRNA counts, used for the benchmark |
| `GSE174302_all-reads-available-samples.txt.gz` | All-reads counts, preprocessed but not benchmarked |
| `GSE174302_family.soft.gz` | Sample metadata |

Derived files are in `data/interim/liquid_biopsy/` (`gse174302_*_log1p_cpm.parquet`, `*_features.parquet`, `gse174302_manifest.parquet`). The metadata has no patient identifier. All 54 CRC samples carry the `CRC-*` prefix, while healthy controls carry collection-center tags (`ChQ`, `PKU`, `HaiB`, `ShH`), so collection center is confounded with disease status (see [`final_report.md`](final_report.md), section 6).

## Known data issues

* **Raw files have not been moved to the expected locations.** `configs/datasets.yaml` points to `data/raw/tissue/...` and `data/reference/...`, but on this machine those folders are empty. The files are still at the pre-migration paths, so the tissue modules that read raw files fail until they are moved. Only `data/interim/tissue/*.parquet` and the liquid-biopsy raw data are where the config expects them. The moves, from the plan in [`migration_audit.md`](migration_audit.md), are:

  ```bash
  mkdir -p data/raw/tissue/geo
  mv data/raw/clinical/COAD_clinicalMatrix        data/raw/tissue/tcga_coad/clinical/
  mv data/raw/rna/HiSeqV2 data/raw/rna/HiSeqV2.gz data/raw/tissue/tcga_coad/rna/
  mv data/raw/methylation/HumanMethylation450.gz  data/raw/tissue/tcga_coad/methylation/
  mv data/raw/methylation/illuminaMethyl450_hg19_GPL16304_TCGAlegacy data/reference/platform_annotations/
  mv data/raw/methylation/hugo_gencode_good_hg19_V24lift37_probemap  data/reference/gene_annotations/
  mv data/external/platforms/GPL570.annot.gz      data/reference/platform_annotations/
  for g in GSE42752 GSE48684 GSE193535 GSE44076 GSE39582 GSE131013; do
    mv data/external/$g data/raw/tissue/geo/$g
  done
  ```

  Review these before running them. The portal does not need any of this data.
* `data/raw/external/` holds byte-identical second copies of five GEO cohorts (about 1 GB). It is not used and can be deleted after review.
* `data/external/platforms/GPL570.annot.gz.part` is a stale partial download.
