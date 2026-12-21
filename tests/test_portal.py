import json
from pathlib import Path

from oncoomics.portal.audit import (
    artifact_provenance,
    end_to_end_audit,
    final_project_status,
    generate_all,
    portal_data_validation,
)
from oncoomics.portal.pages import read_csv, read_json


def test_portal_missing_artifact_loading_is_safe():
    assert read_json("reports/does-not-exist.json") is None
    assert read_csv("reports/does-not-exist.csv") is None


def test_reproducibility_audit_writes_required_reports(tmp_path, monkeypatch):
    from oncoomics.portal import audit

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


def test_artifact_provenance_reports_actual_paths():
    report = artifact_provenance()
    assert report["artifacts"]
    for item in report["artifacts"]:
        assert item["exists"] == Path(item["path"]).is_file()
        assert (item["sha256"] is not None) if item["exists"] else (item["sha256"] is None)


def test_portal_validation_has_no_privacy_violation():
    report = portal_data_validation()
    assert report["privacy_violations"] == []
    assert "patient_identifier" not in str(report).lower()


def test_final_status_never_marks_clinical_validation():
    status = final_project_status()
    assert status["clinical_validation"] is False
    assert status["portal_status"] == "report_exploration"
    assert status["prediction_interface_status"].startswith("omitted:")


def test_end_to_end_audit_reports_no_silent_failures():
    report = end_to_end_audit()
    assert report["unsupported_claims"]
    assert report["remaining_failures"] == []


def test_portal_source_does_not_select_raw_sample_ids():
    app = Path("app.py").read_text()
    liquid = Path("src/oncoomics/liquid_biopsy_ui.py").read_text()
    assert "format_func=lambda k:" not in app
    assert 'st.selectbox("Inspect plasma sample", sorted(all_patients.keys())' not in liquid
    assert "Redacted example" in app
    assert "Redacted sample" in liquid
