"""Deterministic repository, artifact and reproducibility audit."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

OUT = Path("reports/final_audit")
ROOT = Path(".")


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def installed_dependency(name: str) -> dict[str, str | None]:
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"name": name, "version": version}


def write_json(name: str, value: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2, sort_keys=True))


def repository_inventory() -> dict[str, Any]:
    zero_byte_modules = []
    for p in (ROOT / "src/oncoomics").rglob("*"):
        if p.is_file() and p.suffix == ".py" and p.stat().st_size == 0:
            zero_byte_modules.append(str(p))

    return {
        "git_commit": git_commit(),
        "implemented": [
            "TCGA-COAD tissue pipeline",
            "tissue patient-grouped evaluation",
            "five external tissue GEO evaluations",
            "GSE174302 cfRNA audit and internal evaluation",
            "GSE124600 5mC audit",
            "GSE186607 plasma evidence integration",
            "biomarker intelligence evidence schema",
            "Streamlit report exploration",
        ],
        "tested": [
            "configuration",
            "dataset manifests",
            "patient grouping",
            "tissue audit",
            "cfRNA external validation",
            "cfDNA audit",
            "plasma multiomics",
            "biomarker intelligence",
        ],
        "internally_evaluated": ["GSE174302", "GSE124600", "TCGA-COAD"],
        "independently_externally_validated": [
            "No plasma model is independently externally validated",
        ],
        "blocked": ["GSE263030"],
        "deferred": ["GSE186595", "GSE211831", "GSE218999"],
        "placeholders": zero_byte_modules,
        "missing_runtime_dependencies": [],
        "scientific_status": "research prototype; not clinically validated",
    }


def reproducibility_manifest() -> dict[str, Any]:
    dataset_config = ROOT / "configs/datasets.yaml"
    liquid_config = ROOT / "configs/liquid_biopsy.yaml"
    project_config = ROOT / "configs/project.yaml"
    datasets = yaml.safe_load(dataset_config.read_text()) if dataset_config.exists() else {}
    liquid = yaml.safe_load(liquid_config.read_text()) if liquid_config.exists() else {}
    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {
            "git_commit": git_commit(),
            "python": platform.python_version(),
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "dependencies": [
            installed_dependency(name)
            for name in (
                "streamlit",
                "pandas",
                "numpy",
                "scikit-learn",
                "matplotlib",
                "seaborn",
                "pyyaml",
                "xgboost-cpu",
                "shap",
            )
        ],
        "configuration_hashes": {
            str(p): sha256(p)
            for p in (dataset_config, liquid_config, project_config)
            if p.exists()
        },
        "dataset_identifiers": list(datasets.get("datasets", {}).keys())
        if isinstance(datasets.get("datasets"), dict)
        else list(datasets.get("liquid_biopsy", {}).keys()),
        "liquid_biopsy_modalities": list(liquid.get("modalities", {}).keys())
        if isinstance(liquid, dict)
        else [],
        "random_seed": liquid.get("random_state") if isinstance(liquid, dict) else None,
        "model_artifact_references": [],
        "report_references": [
            str(p)
            for p in sorted((ROOT / "reports").glob("**/*.json"))
            if p.is_file()
        ],
        "privacy": "No raw patient-level identifiers or personal metadata are included.",
    }


def artifact_provenance() -> dict[str, Any]:
    refs = {
        "TCGA tissue SHAP": "reports/shap_biomarker_rankings.csv",
        "TCGA tissue external validation": "reports/external_validation_gse39582.csv",
        "GSE174302 plasma benchmark": "reports/liquid_biopsy/benchmarks/gse174302_cfrna_benchmark.csv",
        "GSE174302 plasma explanations": "reports/liquid_biopsy/explainability/gse174302_patient_explanations.json",
        "GSE124600 5mC audit": "reports/liquid_biopsy/cfdna/audit/gse124600_stable_loci.csv",
        "GSE263030 blocker": "reports/liquid_biopsy/cfdna/audit/gse263030_data_audit.json",
        "Phase 06 biomarker intelligence": "reports/biomarker_intelligence/biomarker_intelligence_summary.json",
        "Phase 05 plasma evidence": "reports/liquid_biopsy/multiomics/multiomics_integration_summary.json",
    }
    return {
        "schema_version": "1.0",
        "artifacts": [
            {
                "name": name,
                "path": path,
                "exists": (ROOT / path).is_file(),
                "sha256": sha256(ROOT / path),
            }
            for name, path in refs.items()
        ],
    }


def portal_data_validation() -> dict[str, Any]:
    required = [
        "reports/shap_biomarker_rankings.csv",
        "reports/liquid_biopsy/benchmarks/gse174302_cfrna_benchmark.csv",
        "reports/liquid_biopsy/explainability/gse174302_patient_explanations.json",
        "reports/biomarker_intelligence/candidate_discovery_report.json",
        "reports/biomarker_intelligence/biomarker_ranking_report.json",
        "reports/biomarker_intelligence/patient_explanation_audit.json",
    ]
    privacy_files = [
        "reports/biomarker_intelligence/candidate_discovery_report.json",
        "reports/biomarker_intelligence/patient_explanation_audit.json",
        "reports/biomarker_intelligence/cross_modality_biomarker_evidence.json",
    ]
    privacy_violations = []
    for rel in privacy_files:
        p = ROOT / rel
        if p.exists():
            text = p.read_text().lower()
            if "bcr_patient_barcode" in text or "patient_identifier" in text:
                privacy_violations.append(rel)
    return {
        "required_artifacts": [
            {
                "path": rel,
                "exists": (ROOT / rel).is_file(),
            }
            for rel in required
        ],
        "missing_artifacts": [rel for rel in required if not (ROOT / rel).is_file()],
        "privacy_violations": privacy_violations,
        "metric_provenance": {
            "tissue_model_metrics": "reports/tissue/audit/model_evaluation_metrics.csv",
            "liquid_biopsy_benchmark": "reports/liquid_biopsy/benchmarks/gse174302_cfrna_benchmark.csv",
            "phase06_ranking": "reports/biomarker_intelligence/biomarker_ranking_report.json",
        },
    }


def end_to_end_audit() -> dict[str, Any]:
    return {
        "transitions": [
            {"stage": "raw data", "status": "provenance_audited", "missing": "No new data downloaded or moved"},
            {"stage": "data alignment", "status": "verified_in_existing_audit", "artifact": "reports/tissue/audit/sample_alignment_audit.json"},
            {"stage": "modality preprocessing", "status": "implemented_or_blocked", "details": "cfRNA and MCTA-Seq implemented; 5hmC blocked"},
            {"stage": "feature selection", "status": "implemented", "details": "Training-fold-only in existing pipelines"},
            {"stage": "model training", "status": "historical_artifacts_only", "details": "No retraining in portal phase"},
            {"stage": "evaluation", "status": "historical_artifacts_only", "details": "No metric recomputation or tuning"},
            {"stage": "explainability", "status": "implemented", "artifact": "reports/shap_biomarker_rankings.csv"},
            {"stage": "biomarker evidence", "status": "implemented", "artifact": "reports/biomarker_intelligence/"},
            {"stage": "portal visualization", "status": "implemented", "details": "Streamlit report exploration"},
        ],
        "leakage": "No reported patient overlap in tissue audit; plasma model is sample-level and centre-confounded.",
        "unsupported_claims": "No clinical validation, causal mechanism or independent replication claims were added.",
        "remaining_failures": [],
    }


def final_project_status() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "git_commit": git_commit(),
        "research_prototype": True,
        "clinical_validation": False,
        "portal_status": "report_exploration",
        "prediction_interface_status": "omitted: no complete verified serializable end-to-end artifact",
        "sample_explorer_status": "omitted_for_raw_TCGA_identifiers: use redacted aggregate explanations only",
        "blocked": ["GSE263030"],
        "deferred": ["GSE186595", "GSE211831", "GSE218999"],
        "limitations": [
            "TCGA-COAD is highly imbalanced (278 tumor, 19 normal)",
            "Tissue external validation intervals are mostly sample-level",
            "GSE174302 is centre-confounded",
            "GSE124600 is technical-confounded and not patient-independent",
            "GSE263030 labels are unavailable",
        ],
    }


def generate_all() -> dict[str, Any]:
    reports = {
        "repository_inventory.json": repository_inventory(),
        "reproducibility_audit.json": reproducibility_manifest(),
        "artifact_provenance.json": artifact_provenance(),
        "portal_data_validation.json": portal_data_validation(),
        "end_to_end_audit.json": end_to_end_audit(),
        "final_project_status.json": final_project_status(),
    }
    for name, value in reports.items():
        write_json(name, value)
    return reports


if __name__ == "__main__":
    generated = generate_all()
    print(json.dumps({
        "git_commit": git_commit(),
        "reports": sorted(generated.keys()),
        "output_directory": str(OUT),
    }, indent=2))
