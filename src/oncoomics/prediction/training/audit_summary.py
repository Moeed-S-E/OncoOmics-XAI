"""Deterministic generator for ``reports/prediction/audit_summary.json``.

Run after the two audit modules::

    uv run python -m oncoomics.prediction.training.audit_tissue --rerun
    uv run python -m oncoomics.prediction.training.audit_cfdna
    uv run python -m oncoomics.prediction.training.audit_summary

The summary is built only from files on disk. No wall-clock timestamp is written, so the
same inputs and git index give byte-identical output. Sections:

* ``current_verified``: hashes computed now, check results and measurements copied from the
  audit check files (each with the sha256 of its source), eligibility read from every
  ``entry.json``.
* ``recorded_provenance``: commit, timestamp and library versions exactly as written by the
  training runs into their evaluation reports. They are reported, not verified.
* ``historical_reference``: the hand-assembled first summary, preserved verbatim in
  ``audit_summary_manual_2026-12-22.json``. Its narrative fields are quoted, and each of its
  recorded hashes is compared with the current file.
* ``unreproducible_or_missing``: provenance that cannot be generated or verified.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(".")
OUT = Path("reports/prediction/audit_summary.json")
HISTORICAL = Path("reports/prediction/audit_summary_manual_2026-12-22.json")
TISSUE_CHECKS = Path("reports/prediction/audit_tissue_checks.json")
CFDNA_CHECKS = Path("reports/prediction/audit_cfdna_checks.json")
EVALUATIONS = (
    Path("reports/prediction/tissue_rna_logreg_evaluation.json"),
    Path("reports/prediction/cfdna_gse124600_evaluation.json"),
)
COMMANDS = [
    "uv run python -m oncoomics.prediction.training.audit_tissue --rerun",
    "uv run python -m oncoomics.prediction.training.audit_cfdna",
    "uv run python -m oncoomics.prediction.training.audit_summary",
]
# Files whose current sha256 is recorded. Entry files are added by glob.
AUDITED_FILES = [
    "data/interim/liquid_biopsy/gse124600_log1p_umepm.parquet",
    "data/interim/liquid_biopsy/gse124600_manifest.parquet",
    "data/interim/tissue/rna_expression.parquet",
    "data/interim/tissue/sample_manifest.parquet",
    "docs/prediction_model_audit.md",
    "models/liquid_biopsy/cfdna_gse124600_logreg_v1/features.json",
    "models/liquid_biopsy/cfdna_gse124600_logreg_v1/pipeline.joblib",
    "models/tissue/tissue_rna_logreg_shared_v1/features.json",
    "models/tissue/tissue_rna_logreg_shared_v1/pipeline.joblib",
    "models/tissue/tissue_rna_logreg_v1/features.json",
    "models/tissue/tissue_rna_logreg_v1/pipeline.joblib",
    "models/tissue/tissue_rna_logreg_sample_scores.json",
    "reports/prediction/audit_cfdna_checks.json",
    "reports/prediction/audit_tissue_checks.json",
    "reports/prediction/cfdna_gse124600_evaluation.json",
    "reports/prediction/tissue_rna_logreg_evaluation.json",
    str(HISTORICAL),
    "src/oncoomics/prediction/training/__init__.py",
    "src/oncoomics/prediction/training/audit_cfdna.py",
    "src/oncoomics/prediction/training/audit_summary.py",
    "src/oncoomics/prediction/training/audit_tissue.py",
    "src/oncoomics/prediction/training/cfdna_gse124600.py",
    "src/oncoomics/prediction/training/liquid_biopsy_entries.py",
    "src/oncoomics/prediction/training/tissue_rna.py",
    "src/oncoomics/prediction/transformers.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: Path) -> dict[str, Any]:
    return json.loads((ROOT / path).read_text())


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def audited_paths() -> list[str]:
    entries = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "models").glob("*/*/entry.json"))
    return sorted(set(AUDITED_FILES) | set(entries))


def _hashes(paths: list[str]) -> tuple[dict[str, str], list[str]]:
    found, missing = {}, []
    for rel in paths:
        p = ROOT / rel
        if p.is_file():
            found[rel] = sha256_file(p)
        else:
            missing.append(rel)
    return found, missing


def _checks(path: Path) -> dict[str, Any]:
    data = _load(path)
    return {
        "source": str(path),
        "source_sha256": sha256_file(ROOT / path),
        "results": {name: bool(v.get("pass")) for name, v in data.items()},
        "all_pass": all(bool(v.get("pass")) for v in data.values()),
    }


def _measurements(tissue: dict[str, Any], cfdna: dict[str, Any]) -> dict[str, Any]:
    """Values copied from the check files. ``source`` names the check and key used."""
    td = tissue["target_definition"]
    diag = tissue["gse44076_threshold_failure_diagnosis"]
    ext = next(r for r in tissue["external_entry_equals_json_and_recomputed"]["recomputed"]
               if r["cohort"] == "GSE44076" and r["task"] == "Tumor_vs_Healthy")
    tc = cfdna["technical_control_measured"]
    return {
        "tissue_counts": {
            "source": f"{TISSUE_CHECKS}:target_definition",
            "samples": td["n"], "tumour": td["n_pos"], "normal": td["n_neg"],
            "patients": td["n_patients"], "paired_donors": td["paired_donors"],
        },
        "gse44076_threshold_failure": {
            "source": f"{TISSUE_CHECKS}:external_entry_equals_json_and_recomputed, gse44076_threshold_failure_diagnosis",
            "task": ext["task"], "auc": ext["auc"], "sensitivity": ext["sens"], "specificity": ext["spec"],
            "tp": ext["tp"], "fn": ext["fn"],
            "min_tumour_score": round(diag["min_tumour_score"], 4),
            "max_normal_score": round(diag["max_normal_score"], 4),
            "n_tumours_ge_0_5": diag["n_tumours_ge_0_5"],
        },
        "cfdna_technical_controls_auc": {
            "source": f"{CFDNA_CHECKS}:technical_control_measured, primary_oof_reproduced",
            "loci_model": round(cfdna["primary_oof_reproduced"]["auc"], 4),
            "four_feature_summary": tc["independent_auc"]["T1_4_summary"],
            "detected_loci_only": tc["independent_auc"]["T2_detected_only"],
            "six_vars_no_serial": tc["independent_auc"]["T7_6_no_serial"],
            "all_seven_with_serial": tc["independent_auc"]["T6_all_7"],
            "stored_four_feature": tc["stored"]["T1_historical_tech_summary_4"],
        },
        "cfdna_median_detected_loci": {
            "source": f"{CFDNA_CHECKS}:technical_control_measured.median_detected_loci",
            "crc": tc["median_detected_loci"]["CRC"], "normal": tc["median_detected_loci"]["Normal"],
        },
    }


def _eligibility() -> dict[str, str]:
    out = {}
    for p in sorted((ROOT / "models").glob("*/*/entry.json")):
        e = json.loads(p.read_text())
        out[e["model_id"]] = e["eligibility"]
    return dict(sorted(out.items()))


def _recorded_provenance() -> dict[str, Any]:
    rec = {}
    for p in EVALUATIONS:
        d = _load(p)
        rec[str(p)] = {k: d.get(k) for k in ("created_utc", "git_commit", "versions")}
    for p in (TISSUE_CHECKS, CFDNA_CHECKS):
        rec[str(p)] = {"created_utc": None, "git_commit": None, "versions": None,
                       "note": "The audit module writes no timestamp, commit or library versions into this file."}
    return rec


def _historical(current: dict[str, str]) -> dict[str, Any] | None:
    p = ROOT / HISTORICAL
    if not p.is_file():
        return None
    h = json.loads(p.read_text())
    comparison = {}
    for rel, old in sorted(h.get("file_sha256", {}).items()):
        now = current.get(rel)
        comparison[rel] = "missing_now" if now is None else ("unchanged" if now == old else "changed_since")
    km = h.get("key_measurements", {})
    return {
        "file": str(HISTORICAL),
        "sha256": sha256_file(p),
        "origin": "Assembled by hand in an earlier session; no generator existed. Kept verbatim; values quoted, not regenerated.",
        "recorded_created_utc": h.get("created_utc"),
        "recorded_git_commit": h.get("git_commit"),
        "recorded_git_note": h.get("git_note"),
        "discrepancies_fixed": h.get("discrepancies_fixed"),
        "discrepancies_not_changed": h.get("discrepancies_not_changed"),
        "earlier_audit_docs_median_detected_loci": km.get("cfdna_median_detected_loci", {}).get("earlier_audit_docs"),
        "recorded_file_sha256_vs_current": comparison,
        "changed_since": sorted(k for k, v in comparison.items() if v == "changed_since"),
    }


def build_summary() -> dict[str, Any]:
    paths = audited_paths()
    hashes, missing = _hashes(paths)
    tissue_raw, cfdna_raw = _load(TISSUE_CHECKS), _load(CFDNA_CHECKS)
    eligibility = _eligibility()
    tracked_out = _git("ls-files", "--", *paths)
    tracked = None if tracked_out is None else set(tracked_out.split())
    head = _git("rev-parse", "HEAD")
    untracked_hashed = None if tracked is None else sorted(p for p in hashes if p not in tracked and not p.startswith("data/"))
    return {
        "audit": "prediction_model_audit",
        "generator": "oncoomics.prediction.training.audit_summary",
        "commands": COMMANDS,
        "deterministic": "No wall-clock time is written; identical inputs and git index give identical output.",
        "current_verified": {
            "file_sha256": hashes,
            "checks": {"tissue": _checks(TISSUE_CHECKS), "cfdna": _checks(CFDNA_CHECKS)},
            "key_measurements": _measurements(tissue_raw, cfdna_raw),
            "eligibility": eligibility,
            "any_ready": any(v == "ready" for v in eligibility.values()),
        },
        "recorded_provenance": _recorded_provenance(),
        "historical_reference": _historical(hashes),
        "unreproducible_or_missing": {
            "missing_files": missing,
            "git_head": None if head is None else head.strip(),
            "untracked_hashed_files": untracked_hashed,
            "notes": [
                "The hashed code, models and reports are untracked, so no commit contains them; git_head does not identify the code state.",
                "The evaluation reports record commit 30bb2a1 (see recorded_provenance); that commit does not contain the prediction code, so the training code state is identified only by the sha256 values here.",
                "The audit check files carry no timestamp, commit or library versions; when they were produced cannot be verified from the files.",
                "data/ is git-ignored; its hashes can be checked only where the data are present.",
                "The historical summary's created_utc, git_commit and discrepancy lists were written by hand and cannot be regenerated.",
            ],
        },
    }


def render(summary: dict[str, Any]) -> str:
    return json.dumps(summary, indent=2, sort_keys=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    text = render(build_summary())
    if "--check" in argv:
        same = (ROOT / OUT).is_file() and (ROOT / OUT).read_text() == text
        print("audit_summary.json is up to date" if same else "audit_summary.json is stale")
        return 0 if same else 1
    (ROOT / OUT).write_text(text)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
