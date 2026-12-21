# Research limitations

This repository is a retrospective research prototype, not a clinical diagnostic or screening system.

- The primary tissue cohort is TCGA-COAD with 278 tumor and 19 normal samples.
- Tumor-versus-normal classification is not population screening.
- Internal cross-validation does not establish external generalization.
- GSE174302 cfRNA is centre-confounded and has no patient identifier.
- GSE124600 5mC is sample-level and technical-confounded.
- GSE263030 5hmC is blocked because verified labels are unavailable.
- GSE186587 cfRNA was evaluated with a frozen GSE174302 model (partial generalisation, AUC 0.748). It shares the discovery hospital and is not independent external validation.
- GSE186575 MeDIP-seq is a different assay from MCTA-Seq (GSE124600) and is not a verified 5mC or 5hmC equivalent. It is not implemented.
- No serialized model artifacts are available, so the portal has no prediction interface. No independent clinical validation exists.
- GSE186607 matched-donor fusion is blocked by only 6 non-pooled NC individuals.
- SHAP values explain model behavior and do not establish causality.
- Pathway enrichment does not establish pathway activation or inhibition.
- No treatment recommendations or patient-management use is supported.
