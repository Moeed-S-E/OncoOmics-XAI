"""Evidence-driven repository, artifact and reproducibility audits."""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from packaging.requirements import Requirement

from .privacy import scan_report_tree, scan_text_tree

OUT = Path("reports/final_audit")
ROOT = Path(".")
CHECK_STATUSES = {"passed", "failed", "warning", "not_run", "not_applicable"}
MODEL_SUFFIXES = {
    ".joblib", ".pkl", ".pickle", ".pt", ".pth", ".onnx", ".cbm",
    ".h5", ".hdf5", ".keras", ".safetensors", ".model",
}
REQUIRED_ARTIFACTS: dict[str, tuple[str, set[str]]] = {
    "reports/shap_patient_examples.json": (
        "json",
        {
            "sample_tumor.sampleID",
            "sample_tumor.true_label",
            "sample_tumor.pred_tumor_prob",
            "sample_tumor.base_value",
            "sample_tumor.top_features",
            "sample_normal.sampleID",
            "sample_normal.true_label",
            "sample_normal.pred_tumor_prob",
            "sample_normal.base_value",
            "sample_normal.top_features",
        },
    ),
    "reports/shap_biomarker_rankings.csv": (
        "csv", {"feature", "modality", "mean_abs_shap", "folds_selected"}
    ),
    "reports/multimodal_pytorch_summary.json": (
        "json", {"model", "oof_roc_auc", "oof_confusion_matrix"}
    ),
    "reports/tabular_benchmark_summary.csv": (
        "csv", {"model", "modality", "mean_roc_auc"}
    ),
    "reports/external_validation_gse39582.csv": (
        "csv", {"cohort", "model", "roc_auc", "specificity"}
    ),
    "reports/clinical_stress_test.csv": (
        "csv", {"task", "model", "oof_roc_auc"}
    ),
    "reports/gseapy_pathways.csv": (
        "csv", {"Term", "Adjusted P-value", "Genes"}
    ),
    "reports/liquid_biopsy/benchmarks/gse174302_cfrna_benchmark.csv": (
        "csv", {"task", "model", "n_samples", "roc_auc", "pr_auc"}
    ),
    "reports/liquid_biopsy/explainability/gse174302_patient_explanations.json": (
        "json",
        {
            "model",
            "calibration_summary",
            "outcome_counts",
            "patient_examples.*.sample_id",
            "patient_examples.*.pred_prob",
            "patient_examples.*.top_gene_drivers",
            "all_patients",
        },
    ),
    "reports/liquid_biopsy/explainability/gse174302_uncertainty_summary.csv": (
        "csv", {"sample_id", "pred_prob", "entropy_bits", "outcome_group"}
    ),
    "reports/biomarker_intelligence/candidate_discovery_report.json": (
        "json", {"schema_version", "n_candidates", "candidates"}
    ),
    "reports/biomarker_intelligence/biomarker_ranking_report.json": (
        "json", {"schema_version", "method", "rankings"}
    ),
    "reports/biomarker_intelligence/patient_explanation_audit.json": (
        "json", {"schema_version", "state", "sample_identifiers_exposed"}
    ),
    "reports/tissue/audit/model_evaluation_metrics.csv": (
        "csv", {"model", "modality", "roc_auc", "specificity"}
    ),
}

PROVENANCE_REFERENCES = {
    "tissue_shap": "reports/shap_biomarker_rankings.csv",
    "tissue_patient_examples": "reports/shap_patient_examples.json",
    "tissue_model_metrics": "reports/tissue/audit/model_evaluation_metrics.csv",
    "plasma_benchmark": "reports/liquid_biopsy/benchmarks/gse174302_cfrna_benchmark.csv",
    "plasma_patient_explanations": "reports/liquid_biopsy/explainability/gse174302_patient_explanations.json",
    "plasma_uncertainty": "reports/liquid_biopsy/explainability/gse174302_uncertainty_summary.csv",
    "cfdna_5mc_audit": "reports/liquid_biopsy/cfdna/audit/gse124600_stable_loci.csv",
    "cfdna_5hmc_blocker": "reports/liquid_biopsy/cfdna/audit/gse263030_data_audit.json",
    "biomarker_intelligence": "reports/biomarker_intelligence/biomarker_intelligence_summary.json",
    "plasma_multiomics": "reports/liquid_biopsy/multiomics/multiomics_integration_summary.json",
}

PREPROCESSING_REFERENCES = (
    "data/interim/tissue/sample_manifest.parquet",
    "data/interim/liquid_biopsy/gse174302_manifest.parquet",
    "data/interim/liquid_biopsy/gse174302_intron_spanning_features.parquet",
    "data/interim/liquid_biopsy/gse124600_manifest.parquet",
    "data/interim/liquid_biopsy/gse124600_loci.parquet",
)


def check(name: str, status: str, detail: str, **fields: Any) -> dict[str, Any]:
    if status not in CHECK_STATUSES:
        raise ValueError(f"invalid audit status: {status}")
    if status == "passed" and not fields.get("evidence"):
        raise ValueError("passed audit checks must include supporting evidence")
    return {"name": name, "status": status, "detail": detail, **fields}


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=root, check=False, capture_output=True, text=True
        )
    except OSError:
        return None
    return result.stdout if result.returncode == 0 else None


def git_metadata(root: Path = ROOT, output_dir: Path = OUT) -> dict[str, Any]:
    """Git state plus the two-commit provenance fields. See `_git_state`."""
    state = _git_state(root, output_dir)
    clean = {"clean": True, "dirty": False}.get(state["working_tree"])
    return {
        **state,
        "source_commit": state["commit"],
        "source_working_tree_clean": clean,
        "audit_artifacts_generated_after_source_commit": True,
        # A report cannot know the commit that will later contain it. Resolve with
        # `git log -1 --format=%H -- reports/final_audit` after committing.
        "audit_artifacts_committed": False,
        "audit_artifact_commit": None,
        "audit_artifact_commit_note": (
            "Not knowable at generation time. The source commit is the code and documentation "
            "commit the audit ran on. Reports committed later do not change it."
        ),
    }


def _git_state(root: Path = ROOT, output_dir: Path = OUT) -> dict[str, Any]:
    """Resolve the commit, branch and working-tree state the audit runs against.

    The audit output directory is excluded from the dirty check, because
    regenerating the audit always rewrites it. The exclusion is recorded.
    """
    commit = (_git(root, "rev-parse", "HEAD") or "").strip()
    try:
        output_dir = (root / output_dir).resolve().relative_to(root.resolve())
    except ValueError:
        pass  # output outside the repository cannot dirty it
    if not commit:
        return {
            "status": "warning",
            "commit": None,
            "branch": None,
            "working_tree": "unavailable",
            "dirty_paths": None,
            "excluded_from_dirty_check": str(output_dir),
            "reproducible_from_clean_checkout": False,
            "detail": "Git commit could not be resolved from this working directory.",
        }
    branch = (_git(root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip() or None
    pathspec = ["."] if output_dir.is_absolute() else [".", f":(exclude){output_dir.as_posix()}"]
    porcelain = _git(root, "status", "--porcelain", "--", *pathspec)
    base = {
        "commit": commit,
        "branch": branch,
        "excluded_from_dirty_check": str(output_dir),
    }
    if porcelain is None:
        return {
            **base, "status": "warning", "working_tree": "unavailable",
            "dirty_paths": None, "reproducible_from_clean_checkout": False,
            "detail": "Git commit resolved, but working-tree state could not be checked.",
        }
    dirty = [line[3:] for line in porcelain.splitlines() if line.strip()]
    if dirty:
        return {
            **base, "status": "warning", "working_tree": "dirty",
            "dirty_paths": dirty, "reproducible_from_clean_checkout": False,
            "detail": (
                f"Git commit resolved; {len(dirty)} path(s) differ from that commit. "
                "This is not a clean-checkout result. Commit or stash, then regenerate."
            ),
        }
    return {
        **base, "status": "passed", "working_tree": "clean", "dirty_paths": [],
        "reproducible_from_clean_checkout": True,
        "detail": "Git commit resolved; working tree is clean (audit output directory excluded).",
    }


def installed_dependency(name: str, requested: str | None = None) -> dict[str, Any]:
    requirement = Requirement(requested) if requested else None
    if requirement and requirement.marker and not requirement.marker.evaluate():
        return {
            "name": requirement.name,
            "requested": requested,
            "version": None,
            "status": "not_applicable",
            "detail": "Dependency marker does not apply to this environment.",
        }
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return {
            "name": requirement.name if requirement else name,
            "requested": requested,
            "version": None,
            "status": "failed",
            "detail": "Declared runtime dependency is not installed.",
        }
    if requirement and requirement.specifier and version not in requirement.specifier:
        return {
            "name": requirement.name,
            "requested": requested,
            "version": version,
            "status": "failed",
            "detail": "Installed version does not satisfy the declared requirement.",
        }
    return {
        "name": requirement.name if requirement else name,
        "requested": requested,
        "version": version,
        "status": "passed",
        "detail": "Installed distribution found.",
    }


def declared_dependencies(pyproject_path: Path = ROOT / "pyproject.toml") -> list[dict[str, Any]]:
    if not pyproject_path.is_file():
        return [{
            "name": "pyproject.toml",
            "requested": None,
            "version": None,
            "status": "warning",
            "detail": "Runtime dependency declarations could not be read.",
        }]
    project = tomllib.loads(pyproject_path.read_text()).get("project", {})
    dependencies = project.get("dependencies")
    if not isinstance(dependencies, list):
        return [{
            "name": "project.dependencies",
            "requested": None,
            "version": None,
            "status": "warning",
            "detail": "No dependency list is declared.",
        }]
    results = []
    for requirement in dependencies:
        parsed = Requirement(requirement)
        results.append(installed_dependency(parsed.name, requirement))
    return results


def validate_artifact(
    path: Path,
    kind: str,
    required_fields: set[str],
) -> dict[str, Any]:
    if not path.is_file():
        return check(
            str(path), "failed", "Required artifact is missing.",
            kind=kind, missing_fields=sorted(required_fields),
        )
    try:
        if kind == "json":
            value = json.loads(path.read_text())
            if not isinstance(value, dict):
                raise ValueError("JSON root must be an object.")
            actual_fields = set(value)
            missing = {
                field for field in required_fields
                if not _json_path_exists(value, field.split("."))
            }
            row_count = None
        elif kind == "csv":
            frame = pd.read_csv(path)
            actual_fields = set(frame.columns.astype(str))
            row_count = int(len(frame))
            if row_count == 0:
                raise ValueError("CSV has no data rows.")
            missing = required_fields - actual_fields
        else:
            return check(str(path), "not_applicable", f"Unsupported artifact kind {kind!r}.")
    except (OSError, UnicodeError, json.JSONDecodeError, pd.errors.ParserError, ValueError) as exc:
        return check(
            str(path), "failed", f"Artifact is malformed: {type(exc).__name__}: {exc}",
            kind=kind, missing_fields=sorted(required_fields),
        )
    status = "failed" if missing else "passed"
    return check(
        str(path),
        status,
        "Required structure and fields are present." if not missing else "Required fields are missing.",
        evidence={
            "path": str(path),
            "kind": kind,
            "fields": sorted(actual_fields),
            "row_count": row_count,
        } if status == "passed" else None,
        kind=kind,
        fields=sorted(actual_fields),
        missing_fields=sorted(missing),
        row_count=row_count,
    )


def _json_path_exists(value: Any, parts: list[str]) -> bool:
    if not parts:
        return value is not None
    head, *tail = parts
    if head == "*":
        return isinstance(value, list) and bool(value) and all(
            _json_path_exists(item, tail) for item in value
        )
    if isinstance(value, dict) and head in value:
        return _json_path_exists(value[head], tail)
    if isinstance(value, list) and head.isdigit() and int(head) < len(value):
        return _json_path_exists(value[int(head)], tail)
    return False


def artifact_validation_checks(root: Path = ROOT) -> list[dict[str, Any]]:
    return [
        validate_artifact(root / rel, kind, fields)
        for rel, (kind, fields) in REQUIRED_ARTIFACTS.items()
    ]


def _configured_files(root: Path, relative_paths: tuple[str, ...]) -> list[dict[str, Any]]:
    records = []
    for rel in relative_paths:
        path = root / rel
        exists = path.is_file()
        records.append({
            "path": rel,
            "exists": exists,
            "sha256": sha256(path) if exists else None,
            "status": "passed" if exists else "warning",
            "detail": "File hashed." if exists else "Configured preprocessing artifact unavailable.",
        })
    return records


def model_artifacts(root: Path = ROOT) -> dict[str, Any]:
    search_roots = (
        root / "models",
        root / "artifacts",
        root / "reports",
        root / "data/processed",
        root / "data/interim",
    )
    discovered = set()
    for base in search_roots:
        if base.exists():
            discovered.update(
                path for path in base.rglob("*")
                if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES
            )
    records = [
        {"path": str(path.relative_to(root)), "sha256": sha256(path), "status": "passed"}
        for path in sorted(discovered)
    ]
    return {
        "status": "passed" if records else "warning",
        "availability": "available" if records else "unavailable",
        "detail": "Serialized model artifacts discovered." if records else "No serialized model artifacts found in models/, artifacts/, reports/, data/processed/ or data/interim/.",
        "artifacts": records,
    }


# Project-status classifications that cannot be inferred from code. Each entry
# is a human judgement recorded with its source document. The audit does not
# execute anything to confirm it, so it is never reported as `passed`.
MANUAL_ASSESSMENTS: tuple[dict[str, Any], ...] = (
    {"name": "TCGA-COAD tissue pipeline", "assessed": "implemented", "source": "docs/status.md#2-tissue-engine",
     "paths": ("src/oncoomics/pipelines/tissue",), "tests": ("tests/test_patient_groups.py", "tests/test_manifest.py")},
    {"name": "tissue patient-grouped evaluation", "assessed": "implemented", "source": "docs/tissue_audit.md",
     "paths": ("src/oncoomics/evaluation/tissue_audit.py",), "tests": ("tests/test_tissue_audit.py",)},
    {"name": "five external tissue GEO evaluations", "assessed": "implemented", "source": "docs/status.md#2-tissue-engine",
     "paths": ("src/oncoomics/evaluation/external_cohort_audit.py",), "tests": ("tests/test_tissue_audit.py",)},
    {"name": "GSE174302 cfRNA audit and internal evaluation", "assessed": "internally_evaluated", "source": "docs/cfrna_audit.md",
     "paths": ("src/oncoomics/evaluation/cfrna_audit.py",), "tests": ("tests/test_cfrna_audit.py", "tests/test_cfrna_external.py")},
    {"name": "GSE124600 5mC audit", "assessed": "internally_evaluated", "source": "docs/cfdna_methylation_audit.md",
     "paths": ("src/oncoomics/evaluation/cfdna_audit.py",), "tests": ("tests/test_cfdna_audit.py",)},
    {"name": "GSE186607 plasma evidence integration", "assessed": "implemented", "source": "docs/plasma_multiomics_integration.md",
     "paths": ("src/oncoomics/integration/plasma_multiomics",), "tests": ("tests/test_plasma_multiomics.py",)},
    {"name": "biomarker intelligence evidence schema", "assessed": "implemented", "source": "docs/biomarker_intelligence.md",
     "paths": (), "tests": ("tests/test_biomarker_intelligence.py",)},
    {"name": "Streamlit report exploration", "assessed": "implemented", "source": "docs/portal_guide.md",
     "paths": ("app.py", "src/oncoomics/portal/pages.py"), "tests": ("tests/test_portal.py",)},
)
MANUAL_DATASET_STATES: dict[str, tuple[tuple[str, ...], str]] = {
    "internally_evaluated": (("GSE174302", "GSE124600", "TCGA-COAD"), "docs/status.md"),
    "blocked": (("GSE263030",), "docs/status.md"),
    "deferred": (("GSE186595", "GSE211831", "GSE218999"), "docs/status.md"),
}


def automated_inventory_checks(root: Path = ROOT) -> list[dict[str, Any]]:
    """Existence checks for the files behind each manual assessment.

    These confirm that referenced source paths and test files exist. They do not
    execute the tests or establish that the assessed status is correct.
    """
    results = []
    for item in MANUAL_ASSESSMENTS:
        referenced = [*item["paths"], *item["tests"], item["source"].split("#")[0]]
        missing = [rel for rel in referenced if not (root / rel).exists()]
        results.append(check(
            f"inventory references: {item['name']}",
            "failed" if missing else "passed",
            f"Missing: {missing}" if missing else "All referenced source, test and document paths exist. Tests were not executed by this check.",
            **({} if missing else {"evidence": {"verified_paths": referenced}}),
        ))
    return results


def repository_inventory(
    dependencies: list[dict[str, Any]] | None = None,
    root: Path = ROOT,
    git: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dependencies = dependencies if dependencies is not None else declared_dependencies(root / "pyproject.toml")
    zero_byte_modules = sorted(
        str(path.relative_to(root))
        for path in (root / "src/oncoomics").rglob("*.py")
        if path.is_file() and path.stat().st_size == 0
    )
    git = git if git is not None else git_metadata(root)
    manual = [
        {
            "name": item["name"],
            "assessed_status": item["assessed"],
            "status": "manually_assessed",
            "source_document": item["source"],
            "referenced_paths": [*item["paths"]],
            "referenced_tests": [*item["tests"]],
        }
        for item in MANUAL_ASSESSMENTS
    ]
    return {
        "git": git,
        "classification_note": (
            "'automatically_verified' entries come from checks run by this audit. "
            "'manually_assessed' entries are recorded judgements with a source document. "
            "The audit does not execute pytest, so test execution is 'not_run' here; "
            "see the phase report for executed test commands."
        ),
        "automatically_verified": {
            "inventory_reference_checks": automated_inventory_checks(root),
            "placeholders": zero_byte_modules,
            "runtime_dependencies": dependencies,
            "missing_runtime_dependencies": [
                item["name"] for item in dependencies if item["status"] == "failed"
            ],
        },
        "manually_assessed": {
            "components": manual,
            "dataset_states": [
                {"state": state, "datasets": list(ids), "status": "manually_assessed", "source_document": src}
                for state, (ids, src) in MANUAL_DATASET_STATES.items()
            ],
            "independently_externally_validated": {
                "status": "manually_assessed",
                "assessed_status": "none",
                "value": "No plasma model is independently externally validated.",
                "source_document": "docs/limitations.md",
            },
            "scientific_status": {
                "status": "manually_assessed",
                "assessed_status": "research_prototype_not_clinically_validated",
                "value": "research prototype; not clinically validated",
                "source_document": "docs/limitations.md",
            },
        },
        "not_run": [
            {"name": "test execution", "detail": "The audit generator does not run pytest. Executed results are recorded in docs/phase_reports/phase_07_post_merge_cleanup.md."},
        ],
        # Retained so existing consumers of these keys keep working. These legacy
        # keys are plain copies of manually assessed values, not verified checks.
        "blocked": list(MANUAL_DATASET_STATES["blocked"][0]),
        "deferred": list(MANUAL_DATASET_STATES["deferred"][0]),
        "placeholders": zero_byte_modules,
        "runtime_dependencies": dependencies,
        "missing_runtime_dependencies": [
            item["name"] for item in dependencies if item["status"] == "failed"
        ],
        "scientific_status": "research prototype; not clinically validated",
    }


def _collect_seeds(config: Any, prefix: str = "") -> dict[str, Any]:
    values = {}
    if isinstance(config, dict):
        for key, value in config.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if str(key).lower() in {"random_state", "seed", "random_seed"}:
                values[path] = value
            values.update(_collect_seeds(value, path))
    elif isinstance(config, list):
        for index, value in enumerate(config):
            values.update(_collect_seeds(value, f"{prefix}[{index}]"))
    return values


def _source_seeds(root: Path) -> dict[str, Any]:
    seeds = {}
    source_root = root / "src/oncoomics"
    if not source_root.is_dir():
        return seeds
    for path in source_root.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text())
        except (OSError, UnicodeError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if value is None:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and target.id.lower() in {
                    "seed", "random_seed", "random_state",
                }:
                    try:
                        seeds[f"{path.relative_to(root)}:{target.id}"] = ast.literal_eval(value)
                    except (ValueError, TypeError):
                        continue
    return seeds


def _model_artifact_paths(root: Path) -> dict[str, Any]:
    return model_artifacts(root)


def reproducibility_manifest(root: Path = ROOT) -> dict[str, Any]:
    config_paths = (
        "configs/datasets.yaml",
        "configs/liquid_biopsy.yaml",
        "configs/project.yaml",
        "configs/tissue.yaml",
    )
    config_hashes = {
        rel: sha256(root / rel)
        for rel in config_paths
        if (root / rel).is_file()
    }
    loaded_configs = {}
    for rel in config_paths:
        path = root / rel
        if path.is_file():
            loaded_configs[rel] = yaml.safe_load(path.read_text()) or {}
    datasets_cfg = loaded_configs.get("configs/datasets.yaml", {})
    liquid_cfg = loaded_configs.get("configs/liquid_biopsy.yaml", {})
    dataset_ids = []

    def collect_dataset_ids(value: Any) -> None:
        if not isinstance(value, dict):
            return
        for key, child in value.items():
            if re.fullmatch(r"(?:GSE\d+|EGAD\d+|TCGA-[A-Z0-9]+)", str(key), re.I):
                dataset_ids.append(str(key))
            elif key == "tcga_coad":
                dataset_ids.append("TCGA-COAD")
            collect_dataset_ids(child)

    collect_dataset_ids(datasets_cfg)
    report_files = sorted(
        path for path in (root / "reports").rglob("*")
        if path.is_file() and "final_audit" not in path.parts
    )
    reports = [
        {
            "path": str(path.relative_to(root)),
            "sha256": sha256(path),
            "status": "passed",
        }
        for path in report_files
    ]
    preprocessing = _configured_files(root, PREPROCESSING_REFERENCES)
    git = git_metadata(root)
    deps = declared_dependencies(root / "pyproject.toml")
    model_info = _model_artifact_paths(root)
    deterministic = {
        "schema_version": "1.1",
        "repository": {
            "status": git["status"],
            "commit": git["commit"],
            "branch": git["branch"],
            "working_tree": git["working_tree"],
            "dirty_paths": git["dirty_paths"],
            "reproducible_from_clean_checkout": git["reproducible_from_clean_checkout"],
            "source_commit": git["source_commit"],
            "source_working_tree_clean": git["source_working_tree_clean"],
            "audit_artifacts_generated_after_source_commit": git["audit_artifacts_generated_after_source_commit"],
            "audit_artifacts_committed": git["audit_artifacts_committed"],
            "audit_artifact_commit": git["audit_artifact_commit"],
        },
        "dependencies": deps,
        "configuration_hashes": config_hashes,
        "dataset_identifiers": sorted(set(map(str, dataset_ids))),
        "random_seeds": {
            **_collect_seeds(loaded_configs),
            **_source_seeds(root),
        },
        "available_model_artifacts": model_info,
        "preprocessing_artifacts": preprocessing,
        "report_references": reports,
        "privacy": "See reports/final_audit/portal_data_validation.json (privacy_scan) for the derived scan result.",
    }
    return {
        "deterministic_provenance": deterministic,
        "execution_metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
        },
    }


def artifact_provenance(root: Path = ROOT) -> dict[str, Any]:
    artifacts = []
    for name, rel in PROVENANCE_REFERENCES.items():
        path = root / rel
        exists = path.is_file()
        artifacts.append({
            "name": name,
            "path": rel,
            "exists": exists,
            "sha256": sha256(path) if exists else None,
            "status": "passed" if exists else "failed",
            "evidence": {"path": rel, "sha256": sha256(path)} if exists else None,
        })
    return {"status": _overall_status(artifacts), "artifacts": artifacts}


def verify_provenance_checksums(
    provenance: dict[str, Any],
    root: Path = ROOT,
) -> list[dict[str, Any]]:
    results = []
    for artifact in provenance.get("artifacts", []):
        path = root / artifact["path"]
        current = sha256(path)
        if not path.is_file():
            status, detail = "failed", "Referenced artifact is missing."
        elif current != artifact.get("sha256"):
            status, detail = "failed", "Recorded SHA-256 does not match the current file."
        else:
            status, detail = "passed", "Recorded SHA-256 matches the current file."
        results.append(check(
            artifact["name"], status, detail, path=artifact["path"],
            evidence={"sha256": current} if status == "passed" else None,
            recorded_sha256=artifact.get("sha256"), current_sha256=current,
        ))
    return results


def _overall_status(records: list[dict[str, Any]]) -> str:
    statuses = {_effective_status(record) for record in records}
    if "failed" in statuses:
        return "failed"
    if "warning" in statuses:
        return "warning"
    if "not_run" in statuses:
        return "not_run"
    if "passed" in statuses:
        return "passed"
    return "not_applicable" if statuses else "not_run"


def _effective_status(record: dict[str, Any]) -> str:
    status = record.get("status")
    if status not in CHECK_STATUSES:
        raise ValueError(f"invalid audit status in check {record.get('name', '<unnamed>')!r}")
    if status == "passed" and not record.get("evidence"):
        return "not_run"
    return status


def _normalize_checks(checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for item in checks:
        status = _effective_status(item)
        if status != item["status"]:
            normalized.append({
                **item,
                "status": status,
                "detail": f"{item['detail']} No supporting evidence was supplied; check treated as not_run.",
            })
        else:
            normalized.append(item)
    return normalized


def _readiness(checks: list[dict[str, Any]]) -> dict[str, Any]:
    checks = _normalize_checks(checks)
    failures = [item for item in checks if item["status"] == "failed"]
    warnings = [item for item in checks if item["status"] == "warning"]
    not_run = [item for item in checks if item["status"] == "not_run"]
    passed = [item for item in checks if item["status"] == "passed"]
    not_applicable = [item for item in checks if item["status"] == "not_applicable"]
    status = _overall_status(checks)
    return {
        "status": status,
        "remaining_failures": [
            {"name": item["name"], "detail": item["detail"]}
            for item in failures
        ],
        "warnings": [
            {"name": item["name"], "detail": item["detail"]}
            for item in warnings
        ],
        "not_run": [
            {"name": item["name"], "detail": item["detail"]}
            for item in not_run
        ],
        "passed_checks": [
            {"name": item["name"], "detail": item["detail"], "evidence": item["evidence"]}
            for item in passed
        ],
        "not_applicable": [
            {"name": item["name"], "detail": item["detail"]}
            for item in not_applicable
        ],
    }


def portal_data_validation(
    root: Path = ROOT,
    privacy: dict[str, Any] | None = None,
    text_scan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    artifact_checks = artifact_validation_checks(root)
    privacy = privacy if privacy is not None else scan_report_tree(root / "reports")
    checks = list(artifact_checks)
    if privacy["status"] == "failed":
        checks.append(check(
            "presentation privacy scan", "failed",
            f"{len(privacy['presentation_failures'])} presentation artifact(s) contain identifiers or could not be scanned.",
        ))
    elif privacy["status"] == "warning":
        checks.append(check(
            "presentation privacy scan", "warning",
            f"{len(privacy['retained_identifiers_outside_presentation'])} historical structured artifact(s) outside the portal presentation set retain known identifiers; {len(privacy['unscannable_outside_presentation'])} artifact(s) could not be scanned.",
        ))
    else:
        checks.append(check(
            "presentation privacy scan",
            "passed",
            "No known identifiers found in presentation artifacts.",
            evidence={
                "scanned_files": len(privacy["scanned_files"]),
                "patterns": sorted(privacy["patterns"]),
                "presentation_files": privacy["presentation_files"],
            },
        ))
    checks.extend(
        check(
            f"identifier scan: {item['path']}",
            "not_run",
            f"Structured artifact could not be parsed (not_scanned): {item['error']}",
        )
        for item in privacy["unscannable_outside_presentation"]
    )
    for item in privacy.get("empty_files", []):
        if item["expected_empty_verified"]:
            checks.append(check(
                f"empty artifact: {item['path']}",
                "passed",
                "File is empty and the upstream summary confirms an empty result. No identifiers can be present.",
                evidence={"bytes": item["bytes"], **item["expected_empty_evidence"]},
            ))
        else:
            checks.append(check(
                f"empty artifact: {item['path']}",
                "warning",
                "File is empty and no upstream summary confirms that an empty result is expected.",
            ))
    text_scan = text_scan if text_scan is not None else scan_text_tree(root)
    if text_scan["status"] == "passed":
        checks.append(check(
            "documentation and portal source identifier scan", "passed",
            "No known identifiers found in scanned text.",
            evidence={"scanned_files": text_scan["scanned_files"]},
        ))
    else:
        checks.append(check(
            "documentation and portal source identifier scan", "warning",
            f"{len(text_scan['files_with_identifiers'])} text file(s) cite known public identifiers; {len(text_scan['not_scanned'])} could not be read. Not rendered by the portal.",
        ))
    return {
        **_readiness(checks),
        "checks": checks,
        "required_artifacts": artifact_checks,
        "privacy_scan": privacy,
        "text_scan": text_scan,
        "metric_provenance": {
            "tissue_model_metrics": "reports/tissue/audit/model_evaluation_metrics.csv",
            "liquid_biopsy_benchmark": "reports/liquid_biopsy/benchmarks/gse174302_cfrna_benchmark.csv",
            "biomarker_ranking": "reports/biomarker_intelligence/biomarker_ranking_report.json",
        },
    }


def end_to_end_audit(
    validation: dict[str, Any],
    dependency_checks: list[dict[str, Any]],
    checksum_checks: list[dict[str, Any]],
) -> dict[str, Any]:
    checks = _normalize_checks(
        validation["checks"] + dependency_checks + checksum_checks
    )
    transitions = [
        check("raw data and provenance", "not_run", "Raw data were not re-downloaded or reprocessed."),
        check("data alignment", "not_run", "Existing alignment results were not recomputed in this remediation."),
        check("modality preprocessing", "not_run", "Historical preprocessing was not rerun."),
        check("feature selection", "not_run", "Historical feature selection was not rerun."),
        check("model training", "not_applicable", "No model was retrained in this remediation."),
        check("evaluation", "not_run", "Historical metrics were not recomputed in this remediation."),
        check("explainability", "not_run", "Scientific attribution values were preserved; no explainability run was performed."),
        check("biomarker evidence", "not_run", "Historical biomarker evidence was not recomputed."),
    ]
    all_checks = _normalize_checks(checks + transitions)
    failures = [
        {"name": item["name"], "detail": item["detail"]}
        for item in all_checks if item["status"] == "failed"
    ]
    warnings = [
        {"name": item["name"], "detail": item["detail"]}
        for item in all_checks if item["status"] == "warning"
    ]
    not_run = [
        {"name": item["name"], "detail": item["detail"]}
        for item in all_checks if item["status"] == "not_run"
    ]
    passed = [
        {"name": item["name"], "detail": item["detail"], "evidence": item["evidence"]}
        for item in all_checks if item["status"] == "passed"
    ]
    not_applicable = [
        {"name": item["name"], "detail": item["detail"]}
        for item in all_checks if item["status"] == "not_applicable"
    ]
    stage_status = _overall_status(all_checks)
    return {
        "status": stage_status,
        "transitions": transitions,
        "leakage": "Previously reported tissue grouped-split audit remains unchanged; plasma CV is sample-level and centre-confounded.",
        "unsupported_claims": "No independent clinical validation, causal mechanism or treatment recommendation is asserted.",
        "checks": checks,
        "remaining_failures": failures,
        "warnings": warnings,
        "not_run": not_run,
        "passed_checks": passed,
        "not_applicable": not_applicable,
    }


def final_project_status(
    audit: dict[str, Any],
    git: dict[str, Any],
    model_info: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "1.1",
        "audit_status": audit["status"],
        "git": git,
        "research_prototype": True,
        "clinical_validation": False,
        "portal_status": "report_exploration",
        "prediction_interface_status": "not_applicable: no complete verified serializable model and preprocessing contract",
        "sample_explorer_status": "not_applicable: only redacted representative explanations are shown",
        "model_artifacts": model_info,
        "remaining_failures": audit["remaining_failures"],
        "warnings": audit["warnings"],
        "not_run": audit["not_run"],
        "passed_checks": audit["passed_checks"],
        "not_applicable": audit["not_applicable"],
        "blocked": ["GSE263030"],
        "deferred": ["GSE186595", "GSE211831", "GSE218999"],
        "limitations": [
            "TCGA-COAD is highly imbalanced (278 tumor, 19 normal).",
            "Tissue external validation intervals are mostly sample-level.",
            "GSE174302 is centre-confounded.",
            "GSE124600 is technically confounded and not patient-independent.",
            "GSE263030 labels are unavailable.",
        ],
    }


def write_json(name: str, value: dict[str, Any], out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(value, indent=2, sort_keys=True))


def generate_all(root: Path = ROOT, out: Path | None = None) -> dict[str, Any]:
    out = OUT if out is None else out
    deps = declared_dependencies(root / "pyproject.toml")
    git = git_metadata(root, out)
    inventory = repository_inventory(deps, root, git)
    inventory_checks = inventory["automatically_verified"]["inventory_reference_checks"] + [
        check("test execution", "not_run", "The audit generator does not run pytest; executed results are in the phase report.")
    ]
    manifest = reproducibility_manifest(root)
    provenance = artifact_provenance(root)
    checksum_checks = verify_provenance_checksums(provenance, root)
    privacy = scan_report_tree(root / "reports")
    validation = portal_data_validation(root, privacy)
    dependency_checks = [
        check(
            item["name"],
            item["status"],
            item["detail"],
            evidence={
                "requested": item.get("requested"),
                "installed_version": item.get("version"),
            } if item["status"] == "passed" else None,
            requested=item.get("requested"),
            version=item.get("version"),
        )
        for item in deps
    ]
    git_check = check(
        "git metadata",
        git["status"],
        git["detail"],
        evidence={"commit": git["commit"], "branch": git["branch"], "working_tree": git["working_tree"]} if git["status"] == "passed" else None,
        commit=git["commit"],
    )
    model_info = model_artifacts(root)
    model_check = check(
        "serialized model artifacts",
        model_info["status"],
        model_info["detail"],
        evidence={"artifacts": model_info["artifacts"]} if model_info["status"] == "passed" else None,
    )
    checksums = checksum_checks + inventory_checks
    end_to_end = end_to_end_audit(
        validation, dependency_checks + [git_check, model_check], checksums
    )
    audit_summary = _readiness(
        validation["checks"]
        + dependency_checks
        + checksums
        + [git_check, model_check]
        + end_to_end["transitions"]
    )
    final = final_project_status(audit_summary, git, model_info)
    reports = {
        "repository_inventory.json": inventory,
        "reproducibility_audit.json": manifest,
        "artifact_provenance.json": provenance,
        "portal_data_validation.json": validation,
        "end_to_end_audit.json": end_to_end,
        "final_project_status.json": final,
    }
    for name, value in reports.items():
        write_json(name, value, out)
    return reports


if __name__ == "__main__":
    generated = generate_all()
    print(json.dumps({
        "audit_status": generated["final_project_status.json"]["audit_status"],
        "remaining_failures": len(generated["final_project_status.json"]["remaining_failures"]),
        "warnings": len(generated["final_project_status.json"]["warnings"]),
        "reports": sorted(generated),
        "output_directory": str(OUT),
    }, indent=2))
