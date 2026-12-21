import hashlib
import importlib.metadata
from io import StringIO
import json
import subprocess
from pathlib import Path

import pandas as pd

from oncoomics.portal import audit
from oncoomics.portal.audit import (
    artifact_provenance,
    artifact_validation_checks,
    end_to_end_audit,
    final_project_status,
    generate_all,
    git_metadata,
    installed_dependency,
    model_artifacts,
    portal_data_validation,
    reproducibility_manifest,
    validate_artifact,
    verify_provenance_checksums,
)
from oncoomics.portal.pages import read_csv, read_json
from oncoomics.portal.privacy import PRESENTATION_FILES, scan_report_tree


def test_portal_missing_artifact_loading_is_safe():
    assert read_json("reports/does-not-exist.json") is None
    assert read_csv("reports/does-not-exist.csv") is None


def test_reproducibility_audit_writes_required_reports(tmp_path, monkeypatch):
    out = tmp_path / "reports" / "final_audit"
    monkeypatch.setattr(audit, "OUT", out)
    generated = generate_all()
    assert set(generated) == {
        "repository_inventory.json",
        "reproducibility_audit.json",
        "artifact_provenance.json",
        "portal_data_validation.json",
        "end_to_end_audit.json",
        "final_project_status.json",
    }
    for name in generated:
        path = out / name
        assert path.is_file()
        json.loads(path.read_text())


def test_privacy_scan_covers_presentation_artifacts():
    report = scan_report_tree()
    assert len(report["scanned_files"]) >= 100
    assert report["presentation_failures"] == []
    assert len(report["retained_identifiers_outside_presentation"]) == 13
    assert len(report["unscannable_outside_presentation"]) == 1
    assert not any(
        item["path"] in {str(path) for path in PRESENTATION_FILES}
        for item in report["retained_identifiers_outside_presentation"]
    )
    validation = portal_data_validation()
    assert any(item["status"] == "not_run" for item in validation["checks"])


def test_privacy_scan_detects_tcga_barcodes_in_structured_presentation_data(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "shap_patient_examples.json").write_text(json.dumps({
        "sample_tumor": {"sampleID": "TCGA-AB-1234-01A-01R-5678-07"}
    }))
    report = scan_report_tree(reports)
    assert report["status"] == "failed"
    assert report["presentation_failures"][0]["identifier_counts"]["tcga_sample_barcode"] == 1


def test_redaction_preserves_scientific_example_values():
    baseline = json.loads(subprocess.run(
        ["git", "show", "HEAD:reports/shap_patient_examples.json"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout)
    current = read_json("reports/shap_patient_examples.json")
    assert current is not None
    for key in baseline:
        baseline[key]["sampleID"] = current[key]["sampleID"]
    assert current == baseline

    baseline = json.loads(subprocess.run(
        ["git", "show", "HEAD:reports/liquid_biopsy/explainability/gse174302_patient_explanations.json"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout)
    current = read_json("reports/liquid_biopsy/explainability/gse174302_patient_explanations.json")
    assert current is not None
    labels = {
        sample_id: f"Redacted sample {index:03d}"
        for index, sample_id in enumerate(sorted(baseline["all_patients"]), start=1)
    }
    baseline["all_patients"] = {
        labels[sample_id]: values
        for sample_id, values in baseline["all_patients"].items()
    }
    for example in baseline["patient_examples"]:
        example["sample_id"] = labels[example["sample_id"]]
    assert current == baseline

    baseline_csv = pd.read_csv(StringIO(subprocess.run(
        ["git", "show", "HEAD:reports/liquid_biopsy/explainability/gse174302_uncertainty_summary.csv"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout))
    baseline_csv["sample_id"] = baseline_csv["sample_id"].map(labels)
    current_csv = pd.read_csv(
        "reports/liquid_biopsy/explainability/gse174302_uncertainty_summary.csv"
    )
    pd.testing.assert_frame_equal(current_csv, baseline_csv)


def test_portal_validation_detects_missing_artifacts(tmp_path):
    checks = artifact_validation_checks(tmp_path)
    assert checks
    assert all(item["status"] == "failed" for item in checks)
    assert any("missing" in item["detail"].lower() for item in checks)


def test_artifact_validation_detects_malformed_and_missing_fields(tmp_path):
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{bad json")
    assert validate_artifact(malformed, "json", {"required"})["status"] == "failed"

    missing_fields = tmp_path / "missing_fields.csv"
    pd.DataFrame([{"present": 1}]).to_csv(missing_fields, index=False)
    check = validate_artifact(missing_fields, "csv", {"required"})
    assert check["status"] == "failed"
    assert check["missing_fields"] == ["required"]


def test_dependency_check_reflects_installed_distribution():
    dependency = installed_dependency("streamlit")
    assert dependency["status"] == "passed"
    assert dependency["version"] == importlib.metadata.version("streamlit")
    assert installed_dependency("streamlit", "streamlit<0")["status"] == "failed"
    assert installed_dependency("package-that-does-not-exist-on-pypi")["status"] == "failed"


def test_missing_runtime_dependencies_come_from_dependency_checks():
    dependencies = [
        {"name": "installed-package", "status": "passed"},
        {"name": "missing-package", "status": "failed"},
    ]
    inventory = audit.repository_inventory(dependencies)
    assert inventory["missing_runtime_dependencies"] == ["missing-package"]


def test_model_provenance_reports_real_paths_and_hashes(tmp_path):
    unavailable = model_artifacts(tmp_path)
    assert unavailable["availability"] == "unavailable"
    assert unavailable["artifacts"] == []
    model_path = tmp_path / "models" / "fitted_model.joblib"
    model_path.parent.mkdir()
    model_path.write_bytes(b"test model payload")
    result = model_artifacts(tmp_path)
    assert result["status"] == "passed"
    assert result["availability"] == "available"
    assert result["artifacts"] == [{
        "path": "models/fitted_model.joblib",
        "sha256": hashlib.sha256(b"test model payload").hexdigest(),
        "status": "passed",
    }]


def test_stale_provenance_checksum_is_a_failure(tmp_path):
    artifact = tmp_path / "report.json"
    artifact.write_text("{}")
    provenance = {
        "artifacts": [{
            "name": "report",
            "path": "report.json",
            "sha256": "not-the-current-checksum",
        }]
    }
    checks = verify_provenance_checksums(provenance, tmp_path)
    assert checks[0]["status"] == "failed"
    assert checks[0]["current_sha256"] == hashlib.sha256(b"{}").hexdigest()


def test_failed_checks_are_reflected_in_final_status():
    failed = {"name": "broken artifact", "status": "failed", "detail": "Missing."}
    validation = {"checks": [failed]}
    report = end_to_end_audit(validation, [], [])
    assert report["status"] == "failed"
    assert report["remaining_failures"] == [{"name": "broken artifact", "detail": "Missing."}]
    status = final_project_status(report, {"status": "passed"}, {"status": "warning"})
    assert status["audit_status"] == "failed"
    assert status["remaining_failures"] == report["remaining_failures"]


def test_missing_git_metadata_is_reported_honestly(tmp_path, monkeypatch):
    def missing_git(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 128, stdout="", stderr="not a repository")

    monkeypatch.setattr(audit.subprocess, "run", missing_git)
    result = git_metadata(tmp_path)
    assert result["status"] == "warning"
    assert result["commit"] is None
    assert "could not be resolved" in result["detail"]


def test_existing_portal_pages_load_required_reports():
    report_paths = [
        ("reports/shap_biomarker_rankings.csv", read_csv),
        ("reports/shap_patient_examples.json", read_json),
        ("reports/liquid_biopsy/explainability/gse174302_patient_explanations.json", read_json),
        ("reports/biomarker_intelligence/biomarker_ranking_report.json", read_json),
        ("reports/final_audit/final_project_status.json", read_json),
        ("reports/final_audit/reproducibility_audit.json", read_json),
    ]
    for path, loader in report_paths:
        assert loader(path) is not None, path


def test_streamlit_portal_pages_render_without_exceptions():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).parent.parent / "app.py", default_timeout=120).run()
    assert not app.exception
    assert len(app.tabs) == 7


def test_historical_research_metrics_are_unchanged():
    metric_paths = [
        "reports/tissue/audit/model_evaluation_metrics.csv",
        "reports/liquid_biopsy/benchmarks/gse174302_cfrna_benchmark.csv",
        "reports/biomarker_intelligence/biomarker_ranking_report.json",
    ]
    for path in metric_paths:
        baseline = subprocess.run(
            ["git", "show", f"HEAD:{path}"],
            check=True,
            capture_output=True,
        ).stdout
        assert Path(path).read_bytes() == baseline


def test_reproducibility_manifest_separates_execution_metadata():
    manifest = reproducibility_manifest()
    assert "execution_metadata" in manifest
    provenance = manifest["deterministic_provenance"]
    assert provenance["repository"]["python_version"]
    assert "generated_at_utc" not in provenance
    assert "generated_at_utc" in manifest["execution_metadata"]
    assert provenance["available_model_artifacts"]["status"] in {"passed", "warning"}
    assert provenance["available_model_artifacts"]["availability"] in {"available", "unavailable"}


def test_portal_source_does_not_select_raw_sample_ids():
    app = Path("app.py").read_text()
    liquid = Path("src/oncoomics/liquid_biopsy_ui.py").read_text()
    assert "format_func=lambda k:" not in app
    assert "sorted(all_patients)" in liquid
    assert "sorted(all_patients.keys())" not in liquid
    assert "Redacted example" in app
    examples = read_json("reports/liquid_biopsy/explainability/gse174302_patient_explanations.json")
    assert examples is not None
    assert examples["all_patients"]
    assert all(label.startswith("Redacted sample ") for label in examples["all_patients"])
