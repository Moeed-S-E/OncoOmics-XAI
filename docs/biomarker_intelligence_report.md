# Biomarker intelligence and explainable AI report

* Branch: `phase-06/biomarker-intelligence-xai`
* Base: `6eea49b` (`v0.6.0-phase-05`)
* Scope: evidence interpretation and explainability audit; no retraining or clinical claims

## Phase 05 checkpoint

Phase 05 was present on `main` at `6eea49b` and tagged `v0.6.0-phase-05`. Its report confirmed that GSE186575, GSE186573 and GSE186587 share GSE186607 donors and that patient-level fusion is blocked by 26 CRC and 6 non-pooled NC individuals.

## Architecture

The audit identified SHAP, plasma linear explanations, pathway analysis and a legacy 0-100 cross-compartment score. The legacy score is retained as historical prioritization and is not reused as biomarker confidence.

## Evidence framework

Phase 06 adds a versioned `CandidateEvidence` data model and JSON Schema. Candidate observations retain original identifiers, modality, source dataset, statistical or predictive evidence, confounding and provenance.

## Discovery

Candidate observations are generated only from:

- TCGA-COAD tissue SHAP rankings,
- GSE174302 plasma mRNA stability/differential reports,
- GSE124600 stable MCTA-Seq loci.

GSE263030 is blocked. GSE186587, GSE186575 and GSE186573 contribute no unsupported new candidate findings from the verified Phase 06 inputs.

## Scientific limits

GSE174302 remains centre-confounded. GSE124600 stable loci are technical-confounded and not disease-specific biomarker evidence. Tissue SHAP remains predictive evidence. No independent replication or clinical validation claim is made.
