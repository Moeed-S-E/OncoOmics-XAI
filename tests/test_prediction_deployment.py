"""Deployment-style checks for the Prediction Lab: dataset present or missing, upload, class gating, reliability.

Uses the real registry and real saved models. Nothing is trained and no result is invented.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from oncoomics.data import remote
from oncoomics.portal.components import prediction_result as pr
from oncoomics.prediction import inference, model_loader, registry, sample_sources
from oncoomics.prediction.schemas import CLASS_WITHHELD_NOTE

TISSUE_ID = "tissue_rna_logreg_shared_v1"
ENTRIES = registry.load_registry()


def _lab() -> None:
    from oncoomics.portal import theme
    from oncoomics.portal.prediction_page import render_prediction_lab

    theme.inject_theme()
    render_prediction_lab()


def _open() -> AppTest:
    return AppTest.from_function(_lab, default_timeout=180).run()


def _text(app: AppTest) -> str:
    return " ".join(m.value for m in app.markdown) + " " + " ".join(w.value for w in app.warning)


@pytest.fixture
def no_data(monkeypatch, tmp_path):
    """Deployment without the git-ignored data folder, and no download source."""
    root = tmp_path / "repo"
    root.mkdir()
    for module in (remote, sample_sources):
        monkeypatch.setattr(module, "REPO_ROOT", root)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    monkeypatch.delenv(remote.ENV_DATA_DIR, raising=False)
    monkeypatch.setenv(remote.ENV_REMOTE, "off")
    return root


def _tissue():
    return ENTRIES[TISSUE_ID]


# A. dataset present ----------------------------------------------------------------------------

def test_present_dataset_enables_existing_samples():
    if sample_sources.check_availability(_tissue()).status != sample_sources.AVAILABLE:
        pytest.skip("real data not present")
    app = _open()
    assert not app.exception
    radio = next(r for r in app.radio if r.label == "Input method")
    assert not radio.disabled and "Existing research sample" in radio.options


# B / D. dataset missing ------------------------------------------------------------------------

def test_missing_dataset_reports_unavailable_with_reason(no_data):
    availability = sample_sources.check_availability(_tissue())
    assert availability.status == sample_sources.UNAVAILABLE
    assert "rna_expression.parquet" in availability.reason and availability.missing


def test_missing_dataset_disables_option_and_keeps_upload(no_data):
    app = _open()
    assert not app.exception
    radio = next(r for r in app.radio if r.label == "Input method")
    assert radio.disabled and radio.value == "Upload CSV"
    assert "Existing research samples are unavailable here" in _text(app)
    assert any("Provide the input" in m.value for m in app.markdown)   # upload step still rendered
    assert len(app.get("file_uploader")) >= 1


def test_listing_samples_without_data_raises_not_substitutes(no_data):
    with pytest.raises(Exception):
        sample_sources.list_samples(_tissue())


def test_data_dir_env_is_honoured(monkeypatch, no_data, tmp_path):
    data = tmp_path / "external"
    (data / "interim" / "tissue").mkdir(parents=True)
    (data / "deploy").mkdir()
    (data / "interim" / "tissue" / "rna_expression.parquet").write_bytes(b"x")
    (data / "deploy" / "tissue_sample_manifest_deploy.parquet").write_bytes(b"x")
    monkeypatch.setenv(remote.ENV_DATA_DIR, str(data))
    assert sample_sources.check_availability(_tissue()).status == sample_sources.AVAILABLE


def test_downloadable_state_and_failed_download_is_reported(monkeypatch, no_data, tmp_path):
    """A published asset (right size) whose content fails the checksum: offered, then reported accurately on click."""
    manifest = {}
    for rel in remote.PUBLISHED:
        asset = tmp_path / Path(rel).name
        asset.write_bytes(b"12345")
        manifest[rel] = {"url": asset.as_uri(), "sha256": "0" * 64, "bytes": 5}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(remote, "MANIFEST", path)
    monkeypatch.setenv(remote.ENV_REMOTE, "on")
    remote.clear_probe_cache()
    assert sample_sources.check_availability(_tissue()).status == sample_sources.DOWNLOADABLE
    assert sample_sources.check_availability(_tissue(), verify_remote=True).download_verified is True
    app = _open()
    assert not app.exception
    next(b for b in app.button if b.label == "Download sample data").click()
    app.run()
    assert not app.exception
    assert any("could not be downloaded" in e.value and "checksum mismatch" in e.value for e in app.error)


def test_download_verifies_checksum(monkeypatch, no_data, tmp_path):
    src = tmp_path / "asset.bin"
    src.write_bytes(b"payload")
    rel = "data/interim/tissue/rna_expression.parquet"
    good = {rel: {"url": src.as_uri(), "sha256": hashlib.sha256(b"payload").hexdigest(), "bytes": 7}}
    manifest = tmp_path / "m.json"
    monkeypatch.setattr(remote, "MANIFEST", manifest)
    monkeypatch.setenv(remote.ENV_REMOTE, "on")
    manifest.write_text(json.dumps({rel: {**good[rel], "sha256": "1" * 64}}))
    with pytest.raises(FileNotFoundError):
        remote.download(no_data / rel)
    assert not (no_data / rel).exists()
    manifest.write_text(json.dumps(good))
    assert remote.download(no_data / rel).read_bytes() == b"payload"


# C / E. upload prediction and class gating -----------------------------------------------------

def _compatible_frame(entry, n=3) -> pd.DataFrame:
    _, features = model_loader.load_pipeline(entry, allow_research_preview=True)
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.normal(8, 2, size=(n, len(features))), columns=features,
                        index=[f"user_{i}" for i in range(n)])


def test_upload_prediction_works_without_sample_data(no_data):
    entry = _tissue()
    frame = _compatible_frame(entry)
    batch = inference.predict_frame(entry, frame, source="upload", allow_research_preview=True)
    assert batch.n_succeeded == 3 and batch.n_rejected == 0
    for r in batch.results:
        assert r.score is not None and 0 <= r.score <= 1


def test_upload_prediction_works_when_remote_release_is_unavailable(monkeypatch, no_data):
    monkeypatch.setenv(remote.ENV_REMOTE, "on")
    remote.clear_probe_cache()

    def not_published(request, *args, **kwargs):
        url = request if isinstance(request, str) else request.full_url
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(remote.urllib.request, "urlopen", not_published)
    entry = _tissue()
    availability = sample_sources.check_availability(entry, verify_remote=True)
    assert availability.status == sample_sources.UNAVAILABLE

    batch = inference.predict_frame(entry, _compatible_frame(entry), source="upload", allow_research_preview=True)
    assert batch.n_succeeded == 3 and batch.n_rejected == 0


def test_research_preview_withholds_class_calls():
    entry = _tissue()
    assert entry.eligibility == "requires_validation"
    batch = inference.predict_frame(entry, _compatible_frame(entry), source="upload", allow_research_preview=True)
    assert all(r.predicted_label is None and r.class_note == CLASS_WITHHELD_NOTE for r in batch.results)


def test_preview_blocked_without_acknowledgement_flag():
    entry = _tissue()
    with pytest.raises(PermissionError):
        inference.predict_frame(entry, _compatible_frame(entry, 1), source="upload", allow_research_preview=False)


def test_schema_mismatch_is_rejected_not_filled(no_data):
    entry = _tissue()
    frame = _compatible_frame(entry, 1).iloc[:, :-5]
    batch = inference.predict_frame(entry, frame, source="upload", allow_research_preview=True)
    assert batch.n_succeeded == 0 and batch.validation.missing_features


# F. reliability section ------------------------------------------------------------------------

@pytest.mark.parametrize("model_id", sorted(ENTRIES))
def test_every_model_has_complete_evidence_summary(model_id):
    entry = ENTRIES[model_id]
    rows = dict(pr.evidence_summary(entry))
    for label in ("Training dataset", "Evaluation methodology", "Validation status", "Why this status", "Class calls"):
        assert rows[label].strip()
    assert pr.metrics_availability(entry)
    assert pr.clean_items(entry.limitations), f"{model_id} has no limitations recorded"
    assert all(i.strip() and i.strip() != "-" for i in pr.clean_items(entry.limitations))


def test_unrecorded_evidence_is_stated_not_blank():
    entry = ENTRIES["cfrna_gse83353_v1"]
    rows = dict(pr.evidence_summary(entry))
    assert "no evaluation was run" in rows["Evaluation methodology"]
    assert "none recorded" in dict(pr.metrics_availability(entry))["External validation"]


def test_clean_items_drops_blank_and_non_text():
    assert pr.clean_items(["a", "", "  ", None, "-", 3, {"x": 1}, "b"]) == ["a", "b"]
    assert pr.clean_items(None) == [] and pr.clean_items("one") == ["one"]


def test_reliability_section_has_no_empty_bullets():
    app = _open()
    assert not app.exception
    for m in app.markdown:
        for line in m.value.splitlines():
            assert line.strip() not in {"-", "*", "•"}, repr(m.value[:80])
    text = _text(app)
    assert any(df.value.shape[1] == 2 and "Recorded information" in df.value.columns for df in app.dataframe)


def test_class_call_explanations_by_status():
    assert "withheld" in pr.class_call_explanation(ENTRIES[TISSUE_ID]).lower()
    assert "no predictions" in pr.class_call_explanation(ENTRIES["cfdna_5hmc_gse263030_v1"]).lower()
