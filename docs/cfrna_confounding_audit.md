> **Correction note (Phase 02).** This audit is kept as history. Three statements are superseded by [`cfrna_audit.md`](cfrna_audit.md): (1) the "prefix / `has_center_tag`" control is the disease label encoded in the sample title, not a centre; (2) the within-centre result of `0.5238` is **liver** cancer vs healthy (8 vs 21), not CRC; (3) centre and disease are not fully inseparable, because all 54 CRC samples and 19 healthy samples come from the same hospital (PKU1H, stated in the GEO description). CRC vs healthy within that hospital gives AUC 0.81.

# Phase 2 — GSE174302 Plasma cfRNA Confounding & Negative-Control Audit

## 1. Summary Finding
The `GSE174302` `CRC_vs_Healthy` benchmark (`0.9513` ROC-AUC, `mRNA_only` + `LogisticRegression(alpha=10.0)`) is **materially confounded by collection centre**. Because all `54` CRC samples carry `CRC-*` prefixes with no centre tag while all `46` healthy controls carry centre tags (`ChQ`, `PKU`, `HaiB`, `ShH`), centre and disease status cannot be disentangled in this cohort.

## 2. Negative-Control & Centre-Effect Results
- **Healthy-only inter-centre (`NC_ChQ` vs. `NC_PKU`, `n = 40`):** `1.0000` ROC-AUC with `mRNA_only` (`0.8221` with technical depth/sparsity features alone).
- **Within-centre check (`HCC_ChQ` vs. `NC_ChQ`, `n = 29`):** `0.5238` ROC-AUC when `ChQ` is held constant.
- **Centre-split `CRC_vs_Healthy`:** `1.0000` against `NC_ChQ` (`n = 75`) vs. `0.8090` against `NC_PKU` (`n = 73`).
- **Non-biological baselines (`n = 100`):** `Prefix / has_center_tag = 1.0000`, `Age + Gender = 0.6983`, `Technical summary = 0.6787`.

## 3. Interpretation & Guardrails
- `GSE174302` results must be reported as **confounded retrospective case-control benchmarks**, not clinical screening performance.
- Patient-level explanations and calibration outputs (`gse174302_patient_explanations.json`) remain valid for inspecting what the trained model relies on, but must carry this confounding qualification.
- Independent cfRNA validation is required before making any biological generalization claims. `GSE83353` was rejected in the Phase 3 feasibility audit (`dropped`); `GSE186587` is the current feasibility candidate and is not yet evaluated.
