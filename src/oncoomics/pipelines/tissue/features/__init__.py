"""Tissue feature engineering.

Fold-safe feature selection currently lives inside each model module
(baseline, tabular, multimodal, SHAP, stress test). Each copy is kept as it
was so published results stay reproducible; see docs/migration_audit.md.
"""
