> **Correction note (Phase 04).** The GSE124600 statements below are artifacts of misreading two columns. `CGI_num` is a CpG-island ID (4 to 27,417) and `cg_num` is a 1 to 10 ordinal of the CpG after a CGCGCGG anchor, so '100% overlap with annotated CpG islands (`CGI_num > 0`)' and 'median 5 CpGs per locus' are not valid findings. See [`cfdna_methylation_audit.md`](cfdna_methylation_audit.md). The rest of this audit is unchanged.

# Phase 6 — Mapping, Provenance & Evidence-Score Sensitivity Audit

## 1. Platform & Genomic Mapping Provenance
- **TCGA-COAD Tissue 450K (`illuminaMethyl450_hg19_GPL16304_TCGAlegacy`):**
  - Genome build: `hg19` (`#id, gene, chrom, chromStart, chromEnd, strand`).
  - Mapped probes: `395,985` CpG-to-gene rows after excluding unmapped `.` entries; multi-gene probes are comma-delimited (e.g. `RSPH14,GNAZ`).
  - Caveat: Probe-to-gene assignments reflect static `GPL16304` legacy annotations rather than experimentally linked cis-eQTM regulation.
- **GSE124600 cfDNA 5mC (MCTA-Seq):**
  - `200,680` unique `#chr:str-end:strand` loci across `24` chromosomes (`chr1`: `18,813`, `chr2`: `13,900`, `chr19`: `12,739`).
  - `200,680 / 200,680` (`100%`) overlap annotated CpG islands (`CGI_num > 0`), with a median of `5.0` CpGs (`cg_num`) per locus.

## 2. Evidence Score (`0–100`) Weight Sensitivity
- **Baseline (`40` tissue / `40` plasma / `20` integration bonus):** Heuristic triage score; not independently validated for clinical ranking.
- **Sensitivity (`weight_sensitivity.py`):**
  - `equal_33_33_33`: Spearman `1.0000`, Top-20 Jaccard `1.0000`.
  - `plasma_heavy_25_60_15`: Spearman `0.7343`, Top-20 Jaccard `0.8182`.
  - `no_bonus_50_50_0`: Spearman `0.9854`, Top-20 Jaccard `0.6667`.
  - `tissue_heavy_60_25_15`: Spearman `0.7809`, **Top-20 Jaccard `0.0526`** (`Top-50 Jaccard = 0.0204`), shifting top candidates from plasma-heavy (`S100A8, ALB, HBA2`) to tissue-anchored (`CA1, HSP90AB1, P2RX2, GCG, SLC17A8`).
- **Decision:** Keep tissue and plasma evidence tables separate; surface `evidence_qualification` flags alongside any composite score.
