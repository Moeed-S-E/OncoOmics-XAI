"""Plasma multiomics evidence integration.

Modality-specific preprocessing and modelling stay in their own pipelines. This package only
(1) records what each dataset is and whether it may enter integration, (2) aligns donors,
(3) maps findings to shared biological entities with a full mapping record, (4) aggregates
evidence per entity without a composite score, and (5) decides whether matched-donor fusion is
eligible. It never concatenates feature matrices from different assays.
"""
