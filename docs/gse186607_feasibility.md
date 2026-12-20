> **Correction note (Phase 03).** The two 'overlapping donors' (`CRC-2384058`, `CRC-2399129`) are tissue samples (`-T` and `-N`) of subseries `GSE211831`. They are not in the cfRNA subseries `GSE186587`, so no `GSE186587` sample had to be excluded for them. All 127 `GSE186587` samples come from the same hospital as the `GSE174302` CRC samples. See [`cfrna_external_validation.md`](cfrna_external_validation.md). The text below is the original Phase 5 audit.

# Phase 5 — GSE186607 Plasma Multiomics Feasibility Audit

## 1. Cohort & SuperSeries Structure
- **SuperSeries:** `GSE186607` (`BioProject: PRJNA774782`) — `404` GSMs across `144` unique donors (`CRC`: 47 donors, `NC`: 61 donors, `STAD`: 36 donors).
- **Centre Balance:** `43` CRC, `61` NC, and `36` STAD donors share the **`PKU`** collection centre (Peking University First Affiliated Hospital), avoiding the disjoint-centre confounding observed in `GSE174302`.
- **GSE174302 Overlap:** Only **2 donors** (`CRC-2384058`, `CRC-2399129`) overlap `GSE174302` (`0` overlapping controls). Both must be excluded if `GSE186607` is used for external cfRNA validation.
- **Data Format & Storage:** All 6 SubSeries host processed count/CPM matrices on GEO (~**58.6 MB** total `.txt.gz`); no raw FASTQ/SRA processing is required.

## 2. Donor-Level Matching & Per-Modality Go/No-Go
| SubSeries | Assay / Tag | CRC / NC / STAD Donors | Matrix Size | Decision | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GSE186587` | Plasma cfRNA (`pico`) | `41 / 50 / 36` | `3.9 MB` | **GO** | Intron-spanning counts; primary `cfRNA` validation candidate (exclude 2 overlapping donors). |
| `GSE186575` | Plasma MeDIP-seq (`me`) | `32 / 31 / 35` | `21.3 MB` | **GO** | Promoter CPM matrix; keep separate from `GSE124600` (`MCTA-Seq`). |
| `GSE186573` | Plasma DNA-CNV (`wgs`) | `26 / 25 / 35` | `30.1 MB` | **GO (Secondary)** | Gene-level CNV CPM; enables 3-way matched fusion (`26 CRC` vs `18 NC` with `me + pico + wgs`). |
| `GSE186595` | Plasma miRNA (`qia`) | `16 / 20 / 13` | `60 KB` | **DEFER** | Low sample count; adding `+ qia` reduces matched `CRC vs NC` to `14 vs 17`. |
| `GSE211831` | Tissue RNA (`T` / `N`) | `15 / 0 / 0` | `1.9 MB` | **DEFER** | Exploratory paired tissue-plasma correlation only. |
| `GSE218999` | PBMC RNA (`PBMC`) | `8 / 6 / 0` | `1.2 MB` | **DEFER** | Exploratory blood-background reference only. |
