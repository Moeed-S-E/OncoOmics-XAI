"""Tissue engine constants, read once from ``configs/tissue.yaml``.

The names match the module-level constants of the pre-migration scripts, so
the migrated code reads the same as before.
"""

from __future__ import annotations

from oncoomics.core.config import tissue_config

_cfg = tissue_config()
_cv = _cfg["cross_validation"]
_pre = _cfg["preprocessing"]
_eval = _cfg["evaluation"]

RANDOM_STATE: int = int(_cfg["random_state"])

N_SPLITS: int = int(_cv["n_splits"])
CV_SHUFFLE: bool = bool(_cv["shuffle"])
GROUP_COLUMN: str = _cv["group_column"]
# A TCGA sample ID's first 12 characters are the patient barcode.
PATIENT_ID_LENGTH: int = int(_cv["group_fallback_prefix_length"])

METH_MAX_MISSING: float = float(_pre["methylation_max_missing"])
VARIANCE_THRESHOLD: float = float(_pre["variance_threshold"])
K_RNA: int = int(_pre["k_rna"])
K_METH: int = int(_pre["k_methylation"])
METH_THRIFT_LIMIT: int = int(_pre["methylation_thrift_string_size_limit"])

DECISION_THRESHOLD: float = float(_eval["decision_threshold"])
TARGET_SPECIFICITY: float = float(_eval["target_specificity"])
