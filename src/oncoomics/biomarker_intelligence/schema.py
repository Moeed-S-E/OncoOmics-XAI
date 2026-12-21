"""Validated data models for biomarker intelligence evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0"

EVIDENCE_STATUSES = (
    "predictive_feature",
    "statistically_associated",
    "candidate_biomarker",
    "independently_replicated_candidate",
    "insufficient_evidence",
    "confounded",
    "unresolved",
)


class EvidenceStatus:
    PREDICTIVE_FEATURE = "predictive_feature"
    STATISTICALLY_ASSOCIATED = "statistically_associated"
    CANDIDATE_BIOMARKER = "candidate_biomarker"
    INDEPENDENTLY_REPLICATED_CANDIDATE = "independently_replicated_candidate"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONFOUNDED = "confounded"
    UNRESOLVED = "unresolved"


@dataclass
class CandidateEvidence:
    biomarker_id: str
    identity: dict[str, Any]
    statistical_evidence: dict[str, Any] = field(default_factory=dict)
    predictive_evidence: dict[str, Any] = field(default_factory=dict)
    biological_evidence: dict[str, Any] = field(default_factory=dict)
    cross_modality_evidence: dict[str, Any] = field(default_factory=dict)
    reliability: dict[str, Any] = field(default_factory=dict)
    evidence_status: str = EvidenceStatus.UNRESOLVED
    provenance: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_candidate(candidate: CandidateEvidence) -> CandidateEvidence:
    if not candidate.biomarker_id:
        raise ValueError("biomarker_id is required")
    if not candidate.identity:
        raise ValueError("identity is required")
    if candidate.evidence_status not in EVIDENCE_STATUSES:
        raise ValueError(f"unknown evidence status: {candidate.evidence_status}")
    if not candidate.provenance:
        raise ValueError("provenance is required")
    modality = candidate.identity.get("molecular_modality")
    original = candidate.identity.get("original_feature_identifiers")
    if modality is None or not isinstance(original, list):
        raise ValueError("molecular_modality and original_feature_identifiers are required")
    return candidate


def json_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://oncoomics.local/schemas/biomarker-candidate-evidence/1.0",
        "title": "OncoOmics biomarker candidate evidence",
        "type": "object",
        "required": [
            "biomarker_id",
            "identity",
            "statistical_evidence",
            "predictive_evidence",
            "biological_evidence",
            "cross_modality_evidence",
            "reliability",
            "evidence_status",
            "provenance",
            "schema_version",
        ],
        "properties": {
            "biomarker_id": {"type": "string"},
            "identity": {
                "type": "object",
                "required": ["molecular_modality", "original_feature_identifiers"],
            },
            "statistical_evidence": {"type": "object"},
            "predictive_evidence": {"type": "object"},
            "biological_evidence": {"type": "object"},
            "cross_modality_evidence": {"type": "object"},
            "reliability": {"type": "object"},
            "evidence_status": {"type": "string", "enum": list(EVIDENCE_STATUSES)},
            "provenance": {"type": "array", "items": {"type": "object"}},
            "schema_version": {"const": SCHEMA_VERSION},
        },
        "additionalProperties": False,
    }
