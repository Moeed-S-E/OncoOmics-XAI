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

Raw files are in `data/raw/liquid_biopsy/<accession>/`. The GSM counts come from `reports/liquid_biopsy/dataset_feasibility/feasibility_summary.csv`.

| Accession | Modality | GSM records | Status |
| :--- | :--- | :---: | :--- |
| GSE174302 | cfRNA | 230 | `implemented`. Preprocessed, benchmarked, explained, compared with tissue and confounding-audited ([`cfrna_confounding_audit.md`](cfrna_confounding_audit.md)). Caveat: collection center is confounded with disease status (`NC_ChQ` vs. `NC_PKU` AUC = 1.0000; within-centre `HCC_ChQ` vs. `NC_ChQ` AUC = 0.5238), folds are not patient-grouped, and there is no external validation. 54 CRC, 46 healthy, 130 other cancers (37 stomach, 35 lung, 31 esophagus, 27 liver) |
| GSE124600 | cfDNA 5mC methylation (MCTA-Seq) | 340 | `blocked`. Usable matrix unavailable: the plasma GSMs have no per-sample files and the `nodup` supplementary matrix has only 6 samples |
| GSE263030 | cfDNA 5hmC (5hmC-Seal) | 602 | `blocked`. Phenotype labels unresolved: the GEO record has no case/control or time-to-diagnosis labels |
| GSE186607 | Plasma multiomics superseries | 404 | `metadata_audited`. Raw SRA processing deferred |
| GSE83353 | cfRNA (HuGene 1.0 ST) | 10 | `dropped`. Rejected in Phase 3 ([`gse83353_feasibility.md`](gse83353_feasibility.md)): only 3 CRC vs. 3 healthy (4 adenomas), empty series matrix (0 rows), GPL10739 exon-level `.CEL.gz` incompatible with stranded total RNA-seq, and female-only healthy controls |
| EGA fragmentomics (`EGAD00001008999`) | Fragmentomics | | `dropped`. Controlled access and stage IV cases only |

Status vocabulary and the single source of truth for dataset and module status: [`status.md`](status.md). `configs/datasets.yaml` carries the same values. No cohort is `validated` yet: no plasma cohort has passed independent external validation. A combined manifest of the inspected cohorts is in `data/manifests/dataset_manifest.csv`.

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
