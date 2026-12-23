"""Production regression: existing-sample mode when research data and the data-v1 release are both unavailable.

Reproduces the deployed failure ("Existing samples could not be listed ... Failed to open local file") and the
follow-up defect where the page offered a download that the unpublished release could not serve.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import urllib.error
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from streamlit.testing.v1 import AppTest

from oncoomics.data import remote
from oncoomics.portal import build_info
from oncoomics.prediction import registry, sample_sources as ss

PAYLOAD = b"0123456789"
TISSUE = "tissue_rna_logreg_shared_v1"
PRODUCTION_TEXT = ("Existing samples could not be listed", "Failed to open local file")


@pytest.fixture
def deployed(monkeypatch, tmp_path):
    """A deployment: tracked files only. No research matrices, no original or deployment manifests, no
    ONCOOMICS_* variables, an empty download cache, and the real configs/remote_data.json (release unpublished)."""
    from oncoomics.portal.prediction_page import cached_samples

    cached_samples.clear()
    root = tmp_path / "mount"
    root.mkdir()
    for module in (remote, ss):
        monkeypatch.setattr(module, "REPO_ROOT", root)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    for name in (remote.ENV_DATA_DIR, remote.ENV_BASE_URL, remote.ENV_REMOTE):
        monkeypatch.delenv(name, raising=False)
    remote.clear_probe_cache()
    yield root
    cached_samples.clear()
    remote.clear_probe_cache()


def _http_404(monkeypatch):
    """Every network request answers 404, as GitHub does for the unpublished data-v1 release."""
    calls = []

    def fake(request, *a, **k):
        url = request if isinstance(request, str) else request.full_url
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(remote.urllib.request, "urlopen", fake)
    return calls


def _publish_locally(tmp_path, monkeypatch, sha_ok=True, size_delta=0):
    """A release that exists: file:// assets for every allowlisted file, with a matching manifest."""
    manifest = {}
    for rel in remote.PUBLISHED:
        asset = tmp_path / "assets" / Path(rel).name
        asset.parent.mkdir(exist_ok=True)
        asset.write_bytes(PAYLOAD)
        manifest[rel] = {"url": asset.as_uri(), "bytes": len(PAYLOAD) + size_delta,
                         "sha256": hashlib.sha256(PAYLOAD).hexdigest() if sha_ok else "0" * 64}
    path = tmp_path / "published.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(remote, "MANIFEST", path)
    return manifest


def _entry():
    return registry.load_registry()[TISSUE]


def _lab() -> None:
    from oncoomics.portal import theme
    from oncoomics.portal.prediction_page import render_prediction_lab

    theme.inject_theme()
    render_prediction_lab()


def _open() -> AppTest:
    return AppTest.from_function(_lab, default_timeout=180).run()


def _all_text(app: AppTest) -> str:
    parts = [m.value for m in app.markdown] + [w.value for w in app.warning] + [e.value for e in app.error]
    parts += [i.value for i in app.info] + [c.value for c in app.caption]
    return "\n".join(parts)


class ParquetSpy:
    """Fails the test if any Parquet file that does not exist is opened (the exact production failure)."""

    def __init__(self, monkeypatch):
        self.real = pq.ParquetFile
        self.opened_missing = []
        monkeypatch.setattr(ss.pq, "ParquetFile", self)

    def __call__(self, source, *a, **k):
        if not Path(str(source)).exists():
            self.opened_missing.append(str(source))
        return self.real(source, *a, **k)


# The exact production failure ------------------------------------------------------------------------------

def test_production_scenario_never_opens_missing_parquet_and_keeps_upload(deployed, monkeypatch):
    calls = _http_404(monkeypatch)                        # data-v1 is not published
    spy = ParquetSpy(monkeypatch)
    app = _open()
    assert not app.exception
    text = _all_text(app)
    assert not any(t in text for t in PRODUCTION_TEXT), "production error text reappeared"
    assert spy.opened_missing == []                       # no pq.ParquetFile() on a nonexistent path
    radio = next(r for r in app.radio if r.label == "Input method")
    assert radio.disabled and radio.value == "Upload CSV"
    assert "Existing research sample (unavailable)" in radio.options
    assert any("Existing research samples are unavailable here" in w.value and "not available" in w.value for w in app.warning)
    assert any("Provide the input" in m.value for m in app.markdown) and len(app.get("file_uploader")) == 1
    assert not any(b.label == "Download sample data" for b in app.button)
    assert calls and all(u.endswith(".parquet") for u in calls)   # only probes were made, nothing downloaded


def test_inconsistent_availability_cannot_surface_the_raw_pyarrow_error(deployed, monkeypatch):
    """Even if the availability check wrongly said 'available', a missing file gives our message, not pyarrow's."""
    _http_404(monkeypatch)
    spy = ParquetSpy(monkeypatch)
    monkeypatch.setattr(ss, "check_availability",
                        lambda entry, base_dir=None, verify_remote=False: ss.SampleAvailability(ss.AVAILABLE, "forced"))
    app = _open()
    assert not app.exception
    text = _all_text(app)
    assert not any(t in text for t in PRODUCTION_TEXT)
    assert spy.opened_missing == []
    assert any("not available" in w.value for w in app.warning)


def test_sample_readers_refuse_missing_files_before_pyarrow(deployed, monkeypatch):
    spy = ParquetSpy(monkeypatch)
    entry = _entry()
    with pytest.raises(ss.SampleDataUnavailable, match="not present in this deployment"):
        ss.list_samples(entry, dataset="TCGA-COAD")                         # explicit dataset skips the _gaps filter
    with pytest.raises(ss.SampleDataUnavailable):
        ss.load_sample_frame(entry, ["x"], dataset="TCGA-COAD", features=["g"])
    with pytest.raises(FileNotFoundError):                                   # subclass: existing handlers still catch it
        ss.list_samples(entry)
    assert spy.opened_missing == []


def test_listing_guard_handles_a_gap_check_that_misses_the_missing_matrix(deployed, monkeypatch):
    spy = ParquetSpy(monkeypatch)
    monkeypatch.setattr(ss, "_gaps", lambda src, base_dir: [])
    with pytest.raises(ss.SampleDataUnavailable, match="not present in this deployment"):
        ss.list_samples(_entry())
    assert spy.opened_missing == []


# Unpublished release ----------------------------------------------------------------------------------------

def test_configured_but_unpublished_release_is_not_reported_as_downloadable(deployed, monkeypatch):
    calls = _http_404(monkeypatch)
    configured = ss.check_availability(_entry())                                 # offline: configuration only
    assert configured.status == ss.DOWNLOADABLE and configured.download_verified is False
    assert "not yet verified" in configured.reason
    verified = ss.check_availability(_entry(), verify_remote=True)
    assert verified.status == ss.UNAVAILABLE and verified.download_verified is False
    assert verified.probe_failures and all("HTTP 404" in f for f in verified.probe_failures)
    assert "release is not available" in verified.reason and "HTTP 404" in verified.reason
    assert calls


def test_probe_sends_one_byte_range_no_credentials_and_reads_no_body(monkeypatch):
    seen = {}

    class Resp:
        status = 206
        headers = {"Content-Range": "bytes 0-0/10", "Content-Length": "1"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, *a):
            raise AssertionError("the probe must not read the body")

    def fake(request, *a, **k):
        seen["headers"] = {k.lower(): v for k, v in request.header_items()}
        return Resp()

    monkeypatch.setattr(remote.urllib.request, "urlopen", fake)
    result = remote.probe_item({"url": "https://example.test/a.parquet", "bytes": 10, "sha256": "a" * 64})
    assert result.ok and result.status == 206
    assert seen["headers"].get("range") == "bytes=0-0"
    assert not {"authorization", "cookie", "x-api-key"} & set(seen["headers"])


@pytest.mark.parametrize("raiser, expect", [
    (lambda u: urllib.error.HTTPError(u, 404, "Not Found", {}, None), "HTTP 404"),
    (lambda u: urllib.error.HTTPError(u, 403, "Forbidden", {}, None), "HTTP 403"),
    (lambda u: urllib.error.URLError("name resolution failed"), "could not be reached"),
    (lambda u: TimeoutError("timed out"), "could not be reached"),
    (lambda u: ConnectionResetError("reset"), "could not be reached"),
])
def test_probe_reports_failures_without_raising(monkeypatch, raiser, expect):
    def fake(request, *a, **k):
        raise raiser(request.full_url)

    monkeypatch.setattr(remote.urllib.request, "urlopen", fake)
    result = remote.probe_item({"url": "https://example.test/a.parquet", "bytes": 10, "sha256": "a" * 64})
    assert result.ok is False and expect in result.detail


def test_probe_detects_published_size_that_differs_from_manifest(tmp_path):
    asset = tmp_path / "a.bin"
    asset.write_bytes(PAYLOAD)
    good = {"url": asset.as_uri(), "bytes": len(PAYLOAD), "sha256": "a" * 64}
    assert remote.probe_item(good).ok
    bad = remote.probe_item({**good, "bytes": len(PAYLOAD) + 1})
    assert bad.ok is False and "differs from the manifest" in bad.detail
    assert remote.probe_item({**good, "url": (tmp_path / "missing.bin").as_uri()}).ok is False


def test_probe_rejects_response_without_confirmed_asset_size(monkeypatch):
    class Resp:
        status = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *a, **k: Resp())
    result = remote.probe_item({"url": "https://example.test/a.parquet", "bytes": 10, "sha256": "a" * 64})
    assert result.ok is False and "did not confirm the asset size" in result.detail


def test_probe_results_are_cached_and_can_be_cleared(monkeypatch):
    calls = []

    def fake(request, *a, **k):
        calls.append(1)
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(remote.urllib.request, "urlopen", fake)
    remote.clear_probe_cache()
    item = {"url": "https://example.test/a.parquet", "bytes": 10, "sha256": "a" * 64}
    remote.probe_cached(item), remote.probe_cached(item)
    assert len(calls) == 1
    remote.clear_probe_cache()
    remote.probe_cached(item)
    assert len(calls) == 2


# A release that does exist ----------------------------------------------------------------------------------

def test_published_release_is_offered_but_nothing_downloads_until_the_click(deployed, monkeypatch, tmp_path):
    _publish_locally(tmp_path, monkeypatch)
    availability = ss.check_availability(_entry(), verify_remote=True)
    assert availability.status == ss.DOWNLOADABLE and availability.download_verified is True
    assert "verified as published" in availability.reason
    app = _open()
    assert not app.exception
    assert any(b.label == "Download sample data" for b in app.button)
    assert any("Nothing is downloaded until you press the button" in i.value for i in app.info)
    assert not (deployed / "data").exists()                                     # nothing was downloaded yet
    assert not list((tmp_path / "tmp").rglob("*.parquet"))
    assert len(app.get("file_uploader")) == 0                                   # sample mode selected; upload is one click away
    radio = next(r for r in app.radio if r.label == "Input method")
    assert not radio.disabled and "Upload CSV" in radio.options


def test_published_asset_with_wrong_size_is_not_offered(deployed, monkeypatch, tmp_path):
    _publish_locally(tmp_path, monkeypatch, size_delta=3)
    availability = ss.check_availability(_entry(), verify_remote=True)
    assert availability.status == ss.UNAVAILABLE
    assert any("differs from the manifest" in f for f in availability.probe_failures)


def test_missing_individual_asset_does_not_make_its_cohort_downloadable(deployed, monkeypatch, tmp_path):
    manifest = _publish_locally(tmp_path, monkeypatch)
    missing_rel = _entry().sample_sources[0]["matrix_file"]
    missing_url = "https://example.test/missing-rna.parquet"
    manifest[missing_rel]["url"] = missing_url
    remote.MANIFEST.write_text(json.dumps(manifest))
    real_urlopen = remote.urllib.request.urlopen

    def partial_release(request, *args, **kwargs):
        url = request if isinstance(request, str) else request.full_url
        if url == missing_url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return real_urlopen(request, *args, **kwargs)

    monkeypatch.setattr(remote.urllib.request, "urlopen", partial_release)
    remote.clear_probe_cache()
    one_cohort = _entry()
    one_cohort.sample_sources = one_cohort.sample_sources[:1]
    incomplete = ss.check_availability(one_cohort, verify_remote=True)
    availability = ss.check_availability(_entry(), verify_remote=True)

    assert incomplete.status == ss.UNAVAILABLE
    assert any("rna_expression.parquet: HTTP 404" in failure for failure in incomplete.probe_failures)
    assert availability.status == ss.DOWNLOADABLE
    assert availability.download_verified is True
    assert any("rna_expression.parquet: HTTP 404" in failure for failure in availability.probe_failures)
    assert "TCGA-COAD" in availability.missing_datasets


def test_failed_download_after_probe_is_reported_accurately_and_leaves_no_files(deployed, monkeypatch, tmp_path):
    _publish_locally(tmp_path, monkeypatch, sha_ok=False)
    app = _open()
    next(b for b in app.button if b.label == "Download sample data").click()
    app.run()
    assert not app.exception
    assert any("could not be downloaded" in e.value and "checksum mismatch" in e.value for e in app.error)
    assert not list(deployed.rglob("*.part")) and not list((tmp_path / "tmp").rglob("*.part"))
    assert not list(deployed.rglob("*.parquet"))


def test_successful_download_after_probe_makes_samples_available(deployed, monkeypatch, tmp_path):
    manifest = _publish_locally(tmp_path, monkeypatch)
    entry = _entry()
    ids = ["TCGA-AA-0001-01", "TCGA-AA-0001-11"]
    matrix_rel = "data/interim/tissue/rna_expression.parquet"
    deploy_rel = remote.DEPLOYMENT_MANIFESTS["data/interim/tissue/sample_manifest.parquet"]["deploy"]
    matrix = pd.DataFrame({"sampleID": ids, "g1": [1.0, 2.0]})
    manifest_frame = pd.DataFrame({"sampleID": ids, "sample_type": ["Primary Tumor", "Solid Tissue Normal"],
                                   "sample_type_id": [1.0, 11.0], "label": [1, 0], "has_rna": [True, True],
                                   "has_methylation": [True, True]})
    for rel, frame in ((matrix_rel, matrix), (deploy_rel, manifest_frame)):
        asset = tmp_path / "assets" / Path(rel).name
        frame.to_parquet(asset)
        manifest[rel] = {"url": asset.as_uri(), "bytes": asset.stat().st_size, "sha256": hashlib.sha256(asset.read_bytes()).hexdigest()}
    (tmp_path / "published.json").write_text(json.dumps(manifest))
    entry.sample_sources = [s for s in entry.sample_sources if s["dataset"] == "TCGA-COAD"]
    assert ss.check_availability(entry, verify_remote=True).status == ss.DOWNLOADABLE
    ss.fetch_missing(entry)
    assert ss.check_availability(entry, verify_remote=True).status == ss.AVAILABLE
    samples = ss.list_samples(entry)
    assert samples["sample_id"].tolist() == ids and samples["label"].tolist() == ["Primary Tumor", "Solid Tissue Normal"]


def test_fetch_skips_sources_whose_assets_are_not_published(deployed, monkeypatch):
    calls = _http_404(monkeypatch)
    ss.fetch_missing(_entry())                              # nothing is published: probes only, no error, no download
    assert calls and not list(deployed.rglob("*.parquet")) and not list(deployed.rglob("*.part"))


# Build stamp -------------------------------------------------------------------------------------------------

def test_build_id_prefers_environment_then_git_then_unknown(monkeypatch):
    build_info.build_id.cache_clear()
    monkeypatch.setenv(build_info.ENV_BUILD_ID, "abc1234")
    assert build_info.build_id() == "abc1234"
    build_info.build_id.cache_clear()
    monkeypatch.delenv(build_info.ENV_BUILD_ID)
    monkeypatch.setattr(build_info.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("git")))
    assert build_info.build_id() == "unknown"
    build_info.build_id.cache_clear()


def test_page_shows_the_build_stamp(deployed, monkeypatch):
    _http_404(monkeypatch)
    build_info.build_id.cache_clear()
    monkeypatch.setenv(build_info.ENV_BUILD_ID, "2a46f57")
    app = _open()
    build_info.build_id.cache_clear()
    assert any(c.value == "Build 2a46f57" for c in app.caption)
