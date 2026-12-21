# Explainability framework

## Existing implementations

The repository has several explainability methods:

- tissue multiomic OOF SHAP using donor-grouped folds,
- GSE174302 exact linear log-odds contributions with out-of-fold probabilities,
- feature stability tables,
- local representative-patient explanations,
- uncertainty and calibration summaries,
- tissue-plasma evidence and pathway visualizations.

These methods are not identical and must not be combined as if they measure the same quantity.

## Stability and validity

Tissue SHAP reports feature selection and fold importance. GSE174302 reports 5-fold coefficient stability and differential comparisons. GSE124600 reports stable loci but also identifies all stable loci as associated with detected-locus count.

SHAP is predictive explanation, not statistical significance or causality. Correlated features, batch effects, centre effects and identifier leakage can explain model ranking.

## Local explanations

The GSE174302 preview includes:

- predicted probability,
- entropy,
- positive and negative log-odds contributions,
- outcome group,
- dataset caveats.

It must be described as model behavior. It does not establish patient-level disease mechanism or clinical diagnosis.

## Phase 06 integration

Phase 06 adds a separate evidence ingestion layer, validated candidate schema, cross-modality grouping, transparent ranking categories, pathway provenance and a patient-explanation audit. Historical plots and model outputs remain unchanged.
