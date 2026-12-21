"""Privacy checks and identifier redaction for report-facing artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PATTERNS = {
    "tcga_sample_barcode": re.compile(
        r"\bTCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?:-[0-9]{2}[A-Z0-9]?(?:-[A-Z0-9]{2})?)?\b",
        re.IGNORECASE,
    ),
    "geo_sample_accession": re.compile(r"\bGSM\d{5,}\b", re.IGNORECASE),
    "biosample_accession": re.compile(r"\bSAMN\d{5,}\b", re.IGNORECASE),
    "sra_accession": re.compile(r"\bSRR\d{5,}\b", re.IGNORECASE),
    "plasma_sample_key": re.compile(r"\b(?:CRC|NC|STAD)-\d{6,}\b", re.IGNORECASE),
}

PRESENTATION_FILES = (
    Path("reports/shap_patient_examples.json"),
    Path("reports/liquid_biopsy/explainability/gse174302_patient_explanations.json"),
    Path("reports/liquid_biopsy/explainability/gse174302_uncertainty_summary.csv"),
)
PATIENT_FIGURE = Path(
    "reports/liquid_biopsy/explainability/gse174302_patient_examples_drivers.png"
)
REDACTED_HISTORICAL_REPORTS = (
    Path("reports/tissue/audit/oof_predictions.csv"),
    Path("reports/tissue/audit/sample_alignment_audit.json"),
    Path("reports/liquid_biopsy/cfdna/audit/gse124600_sample_table.csv"),
    Path("reports/liquid_biopsy/cfrna/audit/metadata_audit.json"),
    Path("reports/liquid_biopsy/cfrna/audit/sample_metadata.csv"),
    Path("reports/liquid_biopsy/cfrna/external_validation/gse186587/cohort_independence_audit.json"),
    Path("reports/liquid_biopsy/cfrna/external_validation/gse186587/external_predictions.csv"),
    Path("reports/liquid_biopsy/cfrna/external_validation/gse186587/overlap_by_sample.csv"),
    Path("reports/liquid_biopsy/cfrna/external_validation/gse186587/sample_metadata.csv"),
    Path("reports/liquid_biopsy/gse186607/gse186607_donor_modality_matrix.csv"),
    Path("reports/liquid_biopsy/gse186607/gse186607_feasibility_summary.json"),
    Path("reports/liquid_biopsy/gse186607/gse186607_sample_matching.csv"),
    Path("reports/liquid_biopsy/multiomics/cohort_alignment_audit.json"),
)
# Files that are written empty when an upstream step legitimately finds nothing.
# Each entry names a JSON summary and the key that must confirm the empty result.
EXPECTED_EMPTY_ARTIFACTS = {
    "reports/integration/pathway_analysis/tissue_plasma_shared_pathways.csv": (
        "reports/integration/pathway_analysis/pathway_convergence_summary.json",
        "shared_sig_pathways_count",
    ),
}
# Non-report text surfaces that are scanned separately from structured reports.
TEXT_SCAN_ROOTS = ("docs", "README.md", "app.py", "src/oncoomics/portal", "src/oncoomics/liquid_biopsy_ui.py")
TEXT_SCAN_SUFFIXES = {".md", ".py", ".txt", ".yaml", ".yml"}
PSEUDONYM_PREFIXES = {
    "tcga_sample_barcode": "TCGA",
    "geo_sample_accession": "GEO",
    "biosample_accession": "BIOSAMPLE",
    "sra_accession": "SRA",
    "plasma_sample_key": "PLASMA",
}


def pseudonym_for(identifier: str) -> str:
    """Return a stable, opaque label for one recognized sample identifier."""
    for kind, pattern in PATTERNS.items():
        if pattern.fullmatch(identifier):
            canonical = identifier.upper()
            digest = hashlib.sha256(
                f"oncoomics-phase07-pseudonym-v1\0{canonical}".encode("utf-8")
            ).hexdigest()[:12]
            return f"REDACTED-{PSEUDONYM_PREFIXES[kind]}-{digest}"
    raise ValueError("value does not match a known sample-identifier pattern")


def redact_text(value: str) -> str:
    """Replace only exact recognized identifiers embedded in a text value."""
    for pattern in PATTERNS.values():
        value = pattern.sub(lambda match: pseudonym_for(match.group(0)), value)
    return value


def redact_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        redacted = {}
        for key, child in value.items():
            redacted_key = redact_text(str(key))
            if redacted_key in redacted:
                raise ValueError("identifier redaction produced a duplicate JSON key")
            redacted[redacted_key] = redact_json_value(child)
        return redacted
    if isinstance(value, list):
        return [redact_json_value(child) for child in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def redact_structured_reports(reports_dir: Path = Path("reports")) -> dict[str, Any]:
    """Pseudonymize recognized IDs consistently across all structured reports."""
    redacted_files = []
    unscannable_files = []
    replacements = {name: 0 for name in PATTERNS}
    files = sorted(
        path for path in reports_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".csv"}
    )
    for path in files:
        if path.suffix.lower() == ".json":
            original_text = path.read_text()
            original = json.loads(original_text)
            redacted = redact_json_value(original)
            if redacted != original:
                _count_replacements(_strings(original), replacements)
                path.write_text(json.dumps(redacted, indent=2, ensure_ascii=False) + "\n")
                redacted_files.append(str(path))
            continue
        try:
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        except pd.errors.EmptyDataError:
            unscannable_files.append(str(path))
            continue
        original_columns = list(frame.columns)
        original_values = frame.to_numpy(copy=True)
        frame.columns = [redact_text(str(column)) for column in frame.columns]
        frame = frame.apply(lambda column: column.map(redact_text))
        if original_columns != list(frame.columns) or not np.array_equal(
            frame.to_numpy(), original_values
        ):
            _count_replacements(
                [str(value) for value in original_columns]
                + [str(value) for value in original_values.ravel()],
                replacements,
            )
            frame.to_csv(path, index=False, lineterminator="\n")
            redacted_files.append(str(path))
    return {
        "status": "warning" if unscannable_files else "passed",
        "redacted_files": redacted_files,
        "unscannable_files": unscannable_files,
        "replacement_counts": replacements,
        "pseudonym_policy": "sha256-derived labels with a versioned namespace; identical identifiers map identically across all reports",
    }


def _count_replacements(values, counts: dict[str, int]) -> None:
    for value in values:
        for name, pattern in PATTERNS.items():
            counts[name] += len(pattern.findall(value))


def _strings(value: Any):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)
    elif value is not None:
        yield str(value)


def _dict_keys(value: Any):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _dict_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _dict_keys(child)


def _scan_text(values) -> dict[str, int]:
    found = {name: 0 for name in PATTERNS}
    for value in values:
        for name, pattern in PATTERNS.items():
            found[name] += len(pattern.findall(value))
    return found


def _verify_expected_empty(rel: str, root: Path) -> tuple[bool, dict[str, Any] | None]:
    """Confirm an empty file against the summary that explains it. Never assumes."""
    expected = EXPECTED_EMPTY_ARTIFACTS.get(rel)
    if expected is None:
        return False, None
    summary_rel, key = expected
    try:
        value = json.loads((root / summary_rel).read_text())[key]
    except (OSError, ValueError, KeyError, TypeError):
        return False, {"summary": summary_rel, "key": key, "error": "summary unreadable"}
    return value == 0, {"summary": summary_rel, "key": key, "value": value}


def scan_text_tree(root: Path = Path(".")) -> dict[str, Any]:
    """Count known identifier patterns in documentation and portal source text.

    Matched strings are never echoed, only per-file counts.
    """
    files: list[Path] = []
    for entry in TEXT_SCAN_ROOTS:
        base = root / entry
        if base.is_file():
            files.append(base)
        elif base.is_dir():
            files.extend(
                p for p in base.rglob("*")
                if p.is_file() and p.suffix.lower() in TEXT_SCAN_SUFFIXES
                and "__pycache__" not in p.parts
            )
    scanned, retained, failed = [], [], []
    for path in sorted(set(files)):
        rel = str(path.relative_to(root))
        try:
            counts = _scan_text([path.read_text()])
        except (OSError, UnicodeError) as exc:
            failed.append({"path": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue
        nonzero = {name: n for name, n in counts.items() if n}
        scanned.append({"path": rel, "status": "warning" if nonzero else "passed"})
        if nonzero:
            retained.append({"path": rel, "identifier_counts": nonzero})
    return {
        "status": "warning" if retained or failed else "passed",
        "coverage": "Text files under " + ", ".join(TEXT_SCAN_ROOTS) + f" with suffixes {sorted(TEXT_SCAN_SUFFIXES)}.",
        "scanned_files": len(scanned),
        "files_with_identifiers": retained,
        "not_scanned": failed,
        "note": "Documentation and source cite public cohort identifiers as audit evidence. They are not rendered by the portal. Matches are not redacted automatically.",
    }


def scan_report_tree(reports_dir: Path = Path("reports")) -> dict[str, Any]:
    """Scan all structured reports, while separately enforcing presentation scope."""
    presentation = {str(p) for p in PRESENTATION_FILES}
    files = sorted(
        p for p in reports_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".json", ".csv"}
    )
    scanned = []
    presentation_failures = []
    retained_outside_presentation = []
    unscannable_outside_presentation = []
    empty_files = []
    sample_fields = []
    for path in files:
        rel = str(Path("reports") / path.relative_to(reports_dir))
        try:
            raw = path.read_text()
            if not raw.strip():
                verified, evidence = _verify_expected_empty(rel, reports_dir.parent)
                scanned.append({
                    "path": rel,
                    "status": "empty",
                    "identifier_counts": _scan_text([raw]),
                    "bytes": path.stat().st_size,
                    "expected_empty_verified": verified,
                    "expected_empty_evidence": evidence,
                })
                empty_files.append(scanned[-1])
                if rel in presentation:
                    presentation_failures.append({"path": rel, "error": "presentation artifact is empty"})
                continue
            if path.suffix.lower() == ".json":
                structured = json.loads(raw)
                counts = _scan_text(_strings(structured))
                keys = set(structured.keys()) if isinstance(structured, dict) else set()
            else:
                frame = pd.read_csv(path, dtype=str, keep_default_na=False)
                counts = _scan_text(
                    [str(value) for value in frame.columns]
                    + [str(value) for value in frame.to_numpy().ravel()]
                )
                keys = set(frame.columns.astype(str))
            all_fields = keys if path.suffix.lower() == ".csv" else set(_dict_keys(structured))
            sample_columns = sorted(
                field for field in all_fields
                if re.search(r"(?:sample|patient|donor|gsm|biosample|sra)", field, re.I)
            )
            if sample_columns:
                sample_fields.append({"path": rel, "fields": sample_columns})
            nonzero = {name: count for name, count in counts.items() if count}
            status = "passed" if not nonzero else (
                "failed" if rel in presentation else "warning"
            )
            item = {"path": rel, "status": status, "identifier_counts": counts}
            scanned.append(item)
            if nonzero and rel in presentation:
                presentation_failures.append({"path": rel, "identifier_counts": nonzero})
            elif nonzero:
                retained_outside_presentation.append(
                    {"path": rel, "identifier_counts": nonzero}
                )
        except (OSError, UnicodeError, json.JSONDecodeError, pd.errors.ParserError, ValueError) as exc:
            scanned.append({
                "path": rel,
                "status": "not_scanned",
                "identifier_counts": None,
                "error": f"{type(exc).__name__}: {exc}",
            })
            if rel in presentation:
                presentation_failures.append({"path": rel, "error": "could not scan"})
            else:
                unscannable_outside_presentation.append(
                    {"path": rel, "error": f"{type(exc).__name__}: {exc}"}
                )
    unverified_empty = [item for item in empty_files if not item["expected_empty_verified"]]
    status_counts: dict[str, int] = {}
    for item in scanned:
        status_counts[item["status"]] = status_counts.get(item["status"], 0) + 1
    return {
        "status": (
            "failed" if presentation_failures
            else "warning" if (
                retained_outside_presentation or unscannable_outside_presentation or unverified_empty
            )
            else "passed"
        ),
        "coverage": "All JSON and CSV files recursively under reports/; exact identifier patterns documented in docs/reproducibility.md.",
        "patterns": {name: pattern.pattern for name, pattern in PATTERNS.items()},
        "presentation_files": sorted(presentation),
        "redaction_scope": {
            "historical_reports": [str(path) for path in REDACTED_HISTORICAL_REPORTS],
            "method": "Exact recognized identifier strings in JSON keys/values and CSV headers/cells are replaced with deterministic SHA-256-derived pseudonyms under a versioned namespace.",
            "dataset_accessions_preserved": True,
            "scientific_fields_preserved": True,
        },
        "presentation_failures": presentation_failures,
        "retained_identifiers_outside_presentation": retained_outside_presentation,
        "unscannable_outside_presentation": unscannable_outside_presentation,
        "empty_files": empty_files,
        "unverified_empty_files": [item["path"] for item in unverified_empty],
        "status_counts": status_counts,
        "sample_identifier_fields": sample_fields,
        "scanned_files": scanned,
        "excluded": [
            "Binary plots and image pixels are not text-scanned; the one known patient-level plasma driver plot is regenerated from redacted explanation labels and its source JSON is scanned.",
            "Raw input data under data/ are not scanned or copied into portal outputs.",
        ],
    }


def redact_presentation_artifacts(root: Path = Path(".")) -> dict[str, Any]:
    """Redact sample IDs in report-facing examples, preserving all other values."""
    tcga_path = root / PRESENTATION_FILES[0]
    tcga = json.loads(tcga_path.read_text())
    for name, example in tcga.items():
        label = "Redacted tumor example" if example.get("true_label") == 1 else "Redacted normal example"
        example["sampleID"] = label
    tcga_path.write_text(json.dumps(tcga, indent=2))

    plasma_path = root / PRESENTATION_FILES[1]
    plasma = json.loads(plasma_path.read_text())
    all_patients = plasma.get("all_patients", {})
    labels = {
        old: f"Redacted sample {i:03d}"
        for i, old in enumerate(sorted(all_patients), start=1)
    }
    plasma["all_patients"] = {
        labels[old]: values for old, values in all_patients.items()
    }
    for example in plasma.get("patient_examples", []):
        if example.get("sample_id") in labels:
            example["sample_id"] = labels[example["sample_id"]]
    plasma_path.write_text(json.dumps(plasma, indent=2))

    uncertainty_path = root / PRESENTATION_FILES[2]
    uncertainty = pd.read_csv(uncertainty_path, dtype={"sample_id": str})
    uncertainty["sample_id"] = uncertainty["sample_id"].map(labels)
    if uncertainty["sample_id"].isna().any():
        raise ValueError("uncertainty summary contains sample IDs absent from explanation JSON")
    uncertainty.to_csv(uncertainty_path, index=False)
    _regenerate_patient_figure(plasma, root / PATIENT_FIGURE)
    return {
        "status": "passed",
        "redacted_artifacts": [str(p) for p in PRESENTATION_FILES] + [str(PATIENT_FIGURE)],
        "scientific_values_changed": False,
    }


def _regenerate_patient_figure(plasma: dict[str, Any], out_path: Path) -> None:
    examples = plasma.get("patient_examples", [])
    if not examples:
        return
    ncols = min(3, len(examples))
    nrows = (len(examples) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows))
    axes_flat = list(np.atleast_1d(axes).ravel())
    for ax, example in zip(axes_flat, examples):
        frame = pd.DataFrame(example.get("top_gene_drivers", [])).head(10)
        if frame.empty:
            ax.set_axis_off()
            continue
        frame = frame.sort_values("log_odds_contribution", ascending=True)
        colors = [
            "#D55E00" if value > 0 else "#0072B2"
            for value in frame["log_odds_contribution"]
        ]
        ax.barh(frame["gene_symbol"], frame["log_odds_contribution"], color=colors)
        ax.axvline(0, color="gray", linewidth=0.9, linestyle="--")
        ax.set_title(
            f"{example.get('case_type', 'Example')}: Redacted sample\n"
            f"p={example.get('pred_prob', float('nan')):.3f} | "
            f"H={example.get('entropy_bits', float('nan')):.3f} bits"
        )
        ax.set_xlabel("Log-odds contribution")
        ax.set_ylabel("")
    for ax in axes_flat[len(examples):]:
        ax.set_axis_off()
    fig.suptitle("Representative plasma model explanations (research only)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
