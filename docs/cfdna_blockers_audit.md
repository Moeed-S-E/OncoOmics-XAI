> **Correction note (Phase 04).** Two statements in this audit are superseded by [`cfdna_methylation_audit.md`](cfdna_methylation_audit.md). (1) The `nodup1.5` matrix is not an unusable alternative: it holds the 6 plasma records (3 CRC, 3 normal) that the used `dup1.5` matrix lacks, so GEO has 274 plasma records and the pipeline uses 268 by file membership. (2) The technical negative control of 0.7600 is not a minor caveat: all technical variables together reach 0.827, equal to the locus classifier. The `GSE263030` blocker is confirmed. The text below is the original Phase 4 audit.

# Phase 4 — cfDNA 5mC (GSE124600) & 5hmC (GSE263030) Blocker Audit

## 1. GSE124600 (cfDNA 5mC MCTA-Seq) — Unblocked & Implemented
- **Resolution:** While `nodup1.5` contained only 6 plasma columns, the GEO supplementary file `GSE124600_sumP_20181112CRC_uploadGEO_dup1.5_6_12_C_umepm.txt.gz` contains all `268` plasma samples (`139` CRC, `129` Normal) matched `268/268` to SOFT metadata across `200,680` unique loci.
- **5-Fold Benchmark:** `CRC_vs_Normal` ROC-AUC = `0.8295` (`95%` CI `[0.7766, 0.8827]`, specificity `103/129` = `0.7984`, Wilson CI `[0.7211, 0.8586]`); `Early_Stage_I_II_vs_Normal` (`93` vs. `129`) ROC-AUC = `0.8351` (`95%` CI `[0.7787, 0.8897]`).
- **Negative Controls & Caveat:** `_m_dup1.5` tag is non-confounding (`0.4947` AUC), but technical locus-detection/sparsity summary alone reaches `0.7600` AUC, indicating global cfDNA methylation-load/depth differences contribute alongside locus-specific signal. No external 5mC plasma cohort is available for validation.

## 2. GSE263030 (cfDNA 5hmC-Seal, PLCO) — Confirmed Blocked
- **Blocker:** `GSE263030_family.soft.gz` explicitly states that NCI's Cancer Data Access System (CDAS) prohibits releasing case/control status, time-to-diagnosis, or clinicodemographic metadata on GEO (`"Must contact NCI CDAS to unmask clinicopathologic characteristics"`).
- **Status:** Remains `blocked` pending an approved NCI CDAS data-access request.
