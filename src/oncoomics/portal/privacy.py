"""Privacy checks and identifier redaction for report-facing artifacts."""

from __future__ import annotations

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
    sample_fields = []
    for path in files:
        rel = str(Path("reports") / path.relative_to(reports_dir))
        try:
            if path.suffix.lower() == ".json":
                structured = json.loads(path.read_text())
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
                if re.search(r"(?:sample|patient|donor|gsm|biosample|sra).*?(?:id|barcode|accession)?", field, re.I)
                and re.search(r"(?:sample|patient|donor|gsm|biosample|sra)", field, re.I)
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
                "status": "failed",
                "identifier_counts": None,
                "error": f"{type(exc).__name__}: {exc}",
            })
            if rel in presentation:
                presentation_failures.append({"path": rel, "error": "could not scan"})
            else:
                unscannable_outside_presentation.append(
                    {"path": rel, "error": f"{type(exc).__name__}: {exc}"}
                )
    return {
        "status": (
            "failed" if presentation_failures
            else "warning" if retained_outside_presentation or unscannable_outside_presentation
            else "passed"
        ),
        "coverage": "All JSON and CSV files recursively under reports/; exact identifier patterns documented in docs/reproducibility.md.",
        "patterns": {name: pattern.pattern for name, pattern in PATTERNS.items()},
        "presentation_files": sorted(presentation),
        "presentation_failures": presentation_failures,
        "retained_identifiers_outside_presentation": retained_outside_presentation,
        "unscannable_outside_presentation": unscannable_outside_presentation,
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
