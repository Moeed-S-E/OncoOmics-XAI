"""Dataset and modality registry with separate scientific status and integration readiness."""

from __future__ import annotations

from dataclasses import asdict, dataclass

DATASET_STATUSES = ("implemented", "internally_evaluated", "externally_validated", "blocked", "deferred")
READINESS = ("ready_for_evidence_integration", "ready_for_matched_donor_fusion", "evidence_only", "blocked", "deferred")
USABLE_READINESS = ("ready_for_evidence_integration", "ready_for_matched_donor_fusion", "evidence_only")


class BlockedModalityError(ValueError):
    """A blocked or deferred modality was requested for integration."""


@dataclass(frozen=True)
class ModalitySpec:
    dataset: str
    modality: str
    material: str
    measurement: str
    genome_build: str | None
    feature_unit: str
    dataset_status: str
    integration_readiness: str
    cohort_id: str  # datasets sharing a cohort_id contain the same donors and are not independent
    reason: str = ""

    def __post_init__(self):
        if self.dataset_status not in DATASET_STATUSES:
            raise ValueError(f"unknown dataset status {self.dataset_status!r}")
        if self.integration_readiness not in READINESS:
            raise ValueError(f"unknown integration readiness {self.integration_readiness!r}")
        if self.dataset_status in ("blocked", "deferred") and self.integration_readiness not in ("blocked", "deferred"):
            raise ValueError(f"{self.dataset}: a {self.dataset_status} dataset cannot be ready for integration")

    def as_dict(self) -> dict:
        return asdict(self)


def usable(registry: dict[str, ModalitySpec]) -> list[str]:
    return [d for d, s in registry.items() if s.integration_readiness in USABLE_READINESS]


def resolve_contributors(requested: list[str], registry: dict[str, ModalitySpec], strict: bool = False) -> dict:
    """Say exactly which requested modalities can contribute and which cannot, and why.

    ``complete`` is True only when every requested modality contributes. A missing, unknown, blocked
    or deferred modality is listed in ``excluded``; with ``strict`` it raises instead.
    """
    contributing, excluded = [], {}
    for d in requested:
        spec = registry.get(d)
        if spec is None:
            excluded[d] = "not in registry"
        elif spec.integration_readiness not in USABLE_READINESS:
            excluded[d] = f"{spec.dataset_status}: {spec.reason or spec.integration_readiness}"
        else:
            contributing.append(d)
    if excluded and strict:
        raise BlockedModalityError(f"cannot integrate: {excluded}")
    return {"requested": list(requested), "contributing": contributing, "excluded": excluded, "complete": not excluded and bool(contributing)}


def modality_types(registry: dict[str, ModalitySpec], datasets: list[str]) -> set[str]:
    return {registry[d].modality for d in datasets if d in registry}
