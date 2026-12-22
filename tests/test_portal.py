import hashlib
import importlib.metadata
from io import StringIO
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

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
from oncoomics.portal.privacy import (
    PRESENTATION_FILES,
    REDACTED_HISTORICAL_REPORTS,
    pseudonym_for,
    redact_json_value,
    redact_structured_reports,
    redact_text,
    scan_report_tree,
    scan_text_tree,
)

HISTORICAL_ID_REPORTS = (
    "reports/tissue/audit/oof_predictions.csv",
    "reports/tissue/audit/sample_alignment_audit.json",
    "reports/liquid_biopsy/cfdna/audit/gse124600_sample_table.csv",
    "reports/liquid_biopsy/cfrna/audit/metadata_audit.json",
    "reports/liquid_biopsy/cfrna/audit/sample_metadata.csv",
    "reports/liquid_biopsy/cfrna/external_validation/gse186587/cohort_independence_audit.json",
    "reports/liquid_biopsy/cfrna/external_validation/gse186587/external_predictions.csv",
    "reports/liquid_biopsy/cfrna/external_validation/gse186587/overlap_by_sample.csv",
    "reports/liquid_biopsy/cfrna/external_validation/gse186587/sample_metadata.csv",
    "reports/liquid_biopsy/gse186607/gse186607_donor_modality_matrix.csv",
    "reports/liquid_biopsy/gse186607/gse186607_feasibility_summary.json",
    "reports/liquid_biopsy/gse186607/gse186607_sample_matching.csv",
    "reports/liquid_biopsy/multiomics/cohort_alignment_audit.json",
)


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
    assert report["retained_identifiers_outside_presentation"] == []
    assert report["unscannable_outside_presentation"] == []
    empty = {item["path"]: item for item in report["empty_files"]}
    shared = "reports/integration/pathway_analysis/tissue_plasma_shared_pathways.csv"
    assert empty[shared]["status"] == "empty"
    assert empty[shared]["expected_empty_verified"] is True
    assert report["unverified_empty_files"] == []
    assert {
        item["path"] for item in report["scanned_files"]
    } >= {str(path) for path in REDACTED_HISTORICAL_REPORTS}
    assert set(report["redaction_scope"]["historical_reports"]) == {
        str(path) for path in HISTORICAL_ID_REPORTS
    }
    assert all(
        not any(item["identifier_counts"].values())
        for item in report["scanned_files"]
        if item["identifier_counts"] is not None
    )
    validation = portal_data_validation()
    empty_check = next(c for c in validation["checks"] if c["name"] == f"empty artifact: {shared}")
    assert empty_check["status"] == "passed"
    assert empty_check["evidence"]["value"] == 0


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


def test_redacted_historical_reports_preserve_all_non_identifier_values():
    for path in HISTORICAL_ID_REPORTS:
        original = subprocess.run(
            ["git", "show", f"HEAD:{path}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if path.endswith(".json"):
            expected = redact_json_value(json.loads(original))
            actual = json.loads(Path(path).read_text())
            assert actual == expected, path
        else:
            expected = pd.read_csv(StringIO(original), dtype=str, keep_default_na=False)
            expected.columns = [redact_text(str(column)) for column in expected.columns]
            expected = expected.apply(lambda column: column.map(redact_text))
            actual = pd.read_csv(path, dtype=str, keep_default_na=False)
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False, obj=path)


def test_pseudonyms_are_stable_across_related_structured_reports(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    sample = "GSM1234567"
    (reports / "metadata.json").write_text(json.dumps({
        "dataset": "GSE186587",
        "sample_id": sample,
        "probability": 0.75,
    }))
    pd.DataFrame([{
        "gsm": sample,
        "dataset": "GSE186587",
        "prediction": 1,
        "probability": 0.75,
    }]).to_csv(reports / "predictions.csv", index=False)
    result = redact_structured_reports(reports)
    metadata = json.loads((reports / "metadata.json").read_text())
    predictions = pd.read_csv(reports / "predictions.csv", dtype=str)
    label = pseudonym_for(sample)
    assert result["status"] == "passed"
    assert metadata["sample_id"] == predictions.loc[0, "gsm"] == label
    assert metadata["dataset"] == predictions.loc[0, "dataset"] == "GSE186587"
    assert metadata["probability"] == 0.75
    assert len(predictions) == 1
    assert not scan_report_tree(reports)["retained_identifiers_outside_presentation"]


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
    assert inventory["automatically_verified"]["missing_runtime_dependencies"] == ["missing-package"]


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


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        ([], "not_run"),
        (["passed"], "passed"),
        (["not_applicable"], "not_applicable"),
        (["passed", "not_applicable"], "passed"),
        (["passed", "not_run", "not_applicable"], "not_run"),
        (["passed", "warning", "not_run"], "warning"),
        (["passed", "warning", "failed", "not_run"], "failed"),
    ],
)
def test_audit_status_aggregation_precedence(statuses, expected):
    checks = [
        {
            "name": f"check-{index}",
            "status": status,
            "detail": status,
            **({"evidence": {"observed": True}} if status == "passed" else {}),
        }
        for index, status in enumerate(statuses)
    ]
    assert audit._overall_status(checks) == expected
    assert audit._readiness(checks)["status"] == expected
    end_to_end = end_to_end_audit(
        {
            "checks": checks,
            "required_artifacts": [],
            "privacy_scan": {"status": "passed"},
        },
        [],
        [],
    )
    expected_end_to_end = (
        "failed" if "failed" in statuses
        else "warning" if "warning" in statuses
        else "not_run"
    )
    assert end_to_end["status"] == expected_end_to_end


def test_passed_checks_without_evidence_are_not_run():
    unsupported_pass = {"name": "unsupported", "status": "passed", "detail": "No evidence"}
    assert audit._overall_status([unsupported_pass]) == "not_run"
    readiness = audit._readiness([unsupported_pass])
    assert readiness["status"] == "not_run"
    assert readiness["not_run"][0]["name"] == "unsupported"
    with pytest.raises(ValueError, match="supporting evidence"):
        audit.check("unsupported", "passed", "No evidence")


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


def test_streamlit_portal_pages_load_audit_without_regenerating_it():
    from streamlit.testing.v1 import AppTest

    audit_paths = sorted(Path("reports/final_audit").glob("*.json"))
    before = {
        path: (path.stat().st_mtime_ns, path.read_bytes())
        for path in audit_paths
    }
    app = AppTest.from_file(Path(__file__).parent.parent / "app.py", default_timeout=120).run()
    assert not app.exception
    # The portal uses st.navigation. AppTest.switch_page only supports file-based pages, so a
    # registered callable page is selected through AppTest's page registry.
    urls = [info.get("url_pathname") for info in app._registered_pages.values()]
    assert urls == ["", "datasets", "tissue", "liquid-biopsy", "findings",
                    "explainability", "prediction-lab", "reliability", "about"]
    for url in urls[1:]:
        page = next(h for h, info in app._registered_pages.items() if info.get("url_pathname") == url)
        app._page_hash = page
        app.run()
        assert not app.exception, url
        if url == "reliability":
            assert any(metric.label == "Audit status" for metric in app.metric)
            assert any("Audit generated at " in caption.value for caption in app.caption)
    after = {
        path: (path.stat().st_mtime_ns, path.read_bytes())
        for path in audit_paths
    }
    assert after == before
    assert "generate_all" not in Path("app.py").read_text()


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
    assert "python_version" not in provenance["repository"]
    assert manifest["execution_metadata"]["python_version"]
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


def test_empty_report_is_distinct_from_clean_and_unverified_is_a_warning(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "unexplained.csv").write_text("\n")
    (reports / "clean.csv").write_text("a,b\n1,2\n")
    report = scan_report_tree(reports)
    by_path = {item["path"]: item["status"] for item in report["scanned_files"]}
    assert by_path["reports/unexplained.csv"] == "empty"
    assert by_path["reports/clean.csv"] == "passed"
    assert report["unverified_empty_files"] == ["reports/unexplained.csv"]
    assert report["status"] == "warning"


def test_empty_file_is_verified_only_when_summary_confirms(tmp_path):
    target = tmp_path / "reports/integration/pathway_analysis"
    target.mkdir(parents=True)
    (target / "tissue_plasma_shared_pathways.csv").write_text("\n")
    summary = target / "pathway_convergence_summary.json"
    summary.write_text(json.dumps({"shared_sig_pathways_count": 3}))
    report = scan_report_tree(tmp_path / "reports")
    assert report["empty_files"][0]["expected_empty_verified"] is False
    summary.write_text(json.dumps({"shared_sig_pathways_count": 0}))
    report = scan_report_tree(tmp_path / "reports")
    assert report["empty_files"][0]["expected_empty_verified"] is True
    summary.unlink()
    report = scan_report_tree(tmp_path / "reports")
    assert report["empty_files"][0]["expected_empty_verified"] is False


def test_unparseable_report_is_not_scanned_and_never_clean(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "broken.json").write_text("{not json")
    report = scan_report_tree(reports)
    assert report["scanned_files"][0]["status"] == "not_scanned"
    assert report["status"] == "warning"
    validation = portal_data_validation(tmp_path, report)
    assert any(
        c["name"] == "identifier scan: reports/broken.json" and c["status"] == "not_run"
        for c in validation["checks"]
    )
    assert validation["status"] != "passed"


def test_empty_presentation_artifact_fails(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "shap_patient_examples.json").write_text("")
    assert scan_report_tree(reports)["status"] == "failed"


def test_text_scan_reports_counts_without_echoing_identifiers(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("example GSM1234567 here")
    (docs / "ok.md").write_text("nothing here")
    result = scan_text_tree(tmp_path)
    assert result["status"] == "warning"
    assert result["files_with_identifiers"] == [
        {"path": "docs/note.md", "identifier_counts": {"geo_sample_accession": 1}}
    ]
    assert "GSM1234567" not in json.dumps(result)


def _git_repo(path):
    for cmd in (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "t@example.org"],
        ["git", "config", "user.name", "t"],
    ):
        subprocess.run(cmd, cwd=path, check=True)
    (path / "f.txt").write_text("x")
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)


def test_git_metadata_distinguishes_clean_and_dirty(tmp_path):
    _git_repo(tmp_path)
    clean = git_metadata(tmp_path)
    assert clean["working_tree"] == "clean"
    assert clean["status"] == "passed"
    assert clean["reproducible_from_clean_checkout"] is True
    assert clean["branch"]
    (tmp_path / "f.txt").write_text("changed")
    dirty = git_metadata(tmp_path)
    assert dirty["working_tree"] == "dirty"
    assert dirty["status"] == "warning"
    assert dirty["dirty_paths"] == ["f.txt"]
    assert dirty["reproducible_from_clean_checkout"] is False
    assert "not a clean-checkout" in dirty["detail"]


def test_audit_output_directory_does_not_make_tree_dirty(tmp_path):
    _git_repo(tmp_path)
    out = tmp_path / "reports/final_audit"
    out.mkdir(parents=True)
    (out / "x.json").write_text("{}")
    result = git_metadata(tmp_path, Path("reports/final_audit"))
    assert result["working_tree"] == "clean"
    assert result["excluded_from_dirty_check"] == "reports/final_audit"


def test_manifest_keeps_environment_details_out_of_deterministic_provenance():
    manifest = reproducibility_manifest()
    deterministic = manifest["deterministic_provenance"]
    assert "python_version" not in deterministic["repository"]
    assert "python_version" in manifest["execution_metadata"]
    assert "generated_at_utc" not in json.dumps(deterministic)
    assert "reproducible_from_clean_checkout" in deterministic["repository"]


def test_inventory_separates_manual_assessments_from_verified_checks():
    inventory = audit.repository_inventory([])
    manual = inventory["manually_assessed"]["components"]
    assert manual
    assert all(item["status"] == "manually_assessed" for item in manual)
    assert all(item["source_document"] for item in manual)
    assert not any(item["status"] == "passed" for item in manual)
    assert any(item["name"] == "test execution" for item in inventory["not_run"])
    checks = inventory["automatically_verified"]["inventory_reference_checks"]
    assert checks and all(c["status"] == "passed" and c["evidence"] for c in checks)


def test_inventory_reference_check_fails_for_missing_paths(tmp_path):
    results = audit.automated_inventory_checks(tmp_path)
    assert results and all(c["status"] == "failed" for c in results)
    assert "Missing" in results[0]["detail"]


def test_manual_assessments_reference_existing_documents():
    for item in audit.MANUAL_ASSESSMENTS:
        assert Path(item["source"].split("#")[0]).is_file(), item["name"]


def test_audit_provenance_records_two_commit_model(tmp_path):
    _git_repo(tmp_path)
    result = git_metadata(tmp_path)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert result["source_commit"] == head
    assert result["source_working_tree_clean"] is True
    assert result["audit_artifacts_generated_after_source_commit"] is True
    assert result["audit_artifacts_committed"] is False
    assert result["audit_artifact_commit"] is None
    (tmp_path / "f.txt").write_text("changed")
    assert git_metadata(tmp_path)["source_working_tree_clean"] is False
    assert git_metadata(tmp_path / "nonexistent-dir-xyz")["source_working_tree_clean"] is None


def test_every_manual_judgement_has_status_source_and_assessed_value():
    manual = audit.repository_inventory([])["manually_assessed"]
    entries = list(manual["components"]) + list(manual["dataset_states"])
    for key, value in manual.items():
        if isinstance(value, dict):
            entries.append(value)
        else:
            assert key in {"components", "dataset_states"}, f"{key} is not a structured judgement"
    for entry in entries:
        assert entry["status"] == "manually_assessed"
        assert entry["source_document"]
        assert entry.get("assessed_status") or entry.get("datasets")
        assert Path(entry["source_document"].split("#")[0]).is_file()
    assert manual["scientific_status"]["assessed_status"]
