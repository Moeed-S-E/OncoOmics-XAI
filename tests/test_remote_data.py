"""Remote sample-data publishing: deployment manifests, download integrity, release readiness.

No network is used: downloads read ``file://`` URLs or a stubbed ``urlopen``.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from oncoomics.data import remote
from oncoomics.prediction import sample_sources as ss

REL = "data/interim/tissue/rna_expression.parquet"
PAYLOAD = b"0123456789" * 10


@pytest.fixture
def repo(monkeypatch, tmp_path):
    """An empty repo root, a temp cache of its own, and downloads switched on."""
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(remote, "REPO_ROOT", root)
    monkeypatch.setattr(remote, "MANIFEST", tmp_path / "remote_data.json")
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    monkeypatch.delenv(remote.ENV_DATA_DIR, raising=False)
    monkeypatch.delenv(remote.ENV_BASE_URL, raising=False)
    monkeypatch.setenv(remote.ENV_REMOTE, "on")
    return root


def _serve(tmp_path, repo, payload=PAYLOAD, sha=None, size=None, rel=REL):
    asset = tmp_path / "asset.bin"
    asset.write_bytes(payload)
    remote.MANIFEST.write_text(json.dumps({rel: {
        "url": asset.as_uri(),
        "sha256": sha or hashlib.sha256(PAYLOAD).hexdigest(),
        "bytes": len(PAYLOAD) if size is None else size,
    }}))
    return repo / rel


def _no_partials(root: Path, tmp_path: Path) -> bool:
    return not list(root.rglob("*.part")) and not list((tmp_path / "tmp").rglob("*.part"))


# B. download integrity ------------------------------------------------------------------------------

def test_successful_download_is_atomic_and_verified(repo, tmp_path):
    target = _serve(tmp_path, repo)
    assert remote.download(target).read_bytes() == PAYLOAD
    assert _no_partials(repo, tmp_path)


def test_checksum_mismatch_is_rejected_and_cleaned(repo, tmp_path):
    target = _serve(tmp_path, repo, sha="a" * 64)
    with pytest.raises(FileNotFoundError, match="checksum mismatch"):
        remote.download(target)
    assert not target.exists() and _no_partials(repo, tmp_path)


@pytest.mark.parametrize("declared", [len(PAYLOAD) - 1, len(PAYLOAD) + 1])
def test_byte_size_mismatch_is_rejected_even_with_correct_hash(repo, tmp_path, declared):
    target = _serve(tmp_path, repo, size=declared)
    with pytest.raises(FileNotFoundError, match="size mismatch"):
        remote.download(target)
    assert not target.exists() and _no_partials(repo, tmp_path)


def test_interrupted_download_leaves_nothing_behind(repo, tmp_path, monkeypatch):
    target = _serve(tmp_path, repo)

    class Broken:
        calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            Broken.calls += 1
            if Broken.calls == 1:
                return PAYLOAD[:20]
            raise ConnectionResetError("connection dropped")

    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *a, **k: Broken())
    with pytest.raises(FileNotFoundError, match="could not be downloaded"):
        remote.download(target)
    assert not target.exists() and _no_partials(repo, tmp_path)


def test_truncated_download_without_error_is_caught_by_size(repo, tmp_path, monkeypatch):
    target = _serve(tmp_path, repo)

    class Short:
        done = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            if Short.done:
                return b""
            Short.done = True
            return PAYLOAD[:50]

    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *a, **k: Short())
    with pytest.raises(FileNotFoundError, match="size mismatch"):
        remote.download(target)
    assert not target.exists() and _no_partials(repo, tmp_path)


def test_existing_local_file_is_never_overwritten_or_fetched(repo, tmp_path):
    target = _serve(tmp_path, repo, sha="b" * 64)          # a manifest that would fail if it were used
    target.parent.mkdir(parents=True)
    target.write_bytes(b"local")
    assert remote.download(target) == target and target.read_bytes() == b"local"


def test_missing_and_unlisted_file_fails_clearly(repo):
    with pytest.raises(FileNotFoundError, match="no download source"):
        remote.download(repo / REL)


@pytest.mark.parametrize("entry, message", [
    ("not an object", "must be an object"),
    ({"sha256": "a" * 64, "bytes": 5}, "missing url"),
    ({"url": "https://x/y", "bytes": 5}, "missing sha256"),
    ({"url": "https://x/y", "sha256": "a" * 64}, "missing bytes"),
    ({"url": "http://x/y", "sha256": "a" * 64, "bytes": 5}, "url must be"),
    ({"url": "ftp://x/y", "sha256": "a" * 64, "bytes": 5}, "url must be"),
    ({"url": "https://x/y", "sha256": "XYZ", "bytes": 5}, "sha256 must be"),
    ({"url": "https://x/y", "sha256": "A" * 64, "bytes": 5}, "sha256 must be"),
    ({"url": "https://x/y", "sha256": "a" * 64, "bytes": 0}, "bytes must be"),
    ({"url": "https://x/y", "sha256": "a" * 64, "bytes": "5"}, "bytes must be"),
    ({"url": "https://x/y", "sha256": "a" * 64, "bytes": True}, "bytes must be"),
])
def test_invalid_manifest_entries_fail_clearly(repo, entry, message):
    remote.MANIFEST.write_text(json.dumps({REL: entry}))
    with pytest.raises(remote.ManifestError, match=message):
        remote.remote_item(repo / REL)
    with pytest.raises(remote.ManifestError):
        remote.download(repo / REL)
    assert _no_partials(repo, repo.parent)


def test_invalid_manifest_file_fails_clearly(repo):
    remote.MANIFEST.write_text("{not json")
    with pytest.raises(remote.ManifestError, match="not valid JSON"):
        remote.remote_item(repo / REL)
    remote.MANIFEST.write_text("[]")
    with pytest.raises(remote.ManifestError, match="JSON object"):
        remote.remote_item(repo / REL)


def test_invalid_remote_manifest_does_not_affect_csv_only_page(repo):
    remote.MANIFEST.write_text(json.dumps({REL: {"url": "https://x/y"}}))

    def render_lab():
        from oncoomics.portal import theme
        from oncoomics.portal.prediction_page import render_prediction_lab

        theme.inject_theme()
        render_prediction_lab()

    app = AppTest.from_function(render_lab, default_timeout=180).run()
    assert not app.exception
    assert len(app.get("file_uploader")) == 1


# C. release readiness -------------------------------------------------------------------------------

def test_allowlist_has_unique_names_and_no_original_manifests():
    names = [Path(p).name for p in remote.PUBLISHED]
    assert len(names) == len(set(names))
    assert len(remote.PUBLISHED_MATRICES) == 4
    assert len(remote.DEPLOYMENT_MANIFESTS) == 4
    assert len(remote.PUBLISHED) == 8
    assert not set(remote.DEPLOYMENT_MANIFESTS) & set(remote.PUBLISHED)
    assert all(spec["deploy"] in remote.PUBLISHED for spec in remote.DEPLOYMENT_MANIFESTS.values())
    assert not any("methylation_expression" in p for p in remote.PUBLISHED)


def test_committed_manifest_matches_allowlist_and_asset_names():
    data = json.loads(Path(remote.MANIFEST).read_text())
    assert set(data) == set(remote.PUBLISHED)
    for rel, item in data.items():
        assert item["url"] == (f"https://github.com/{remote.GITHUB_REPO}/releases/download/"
                               f"{remote.RELEASE_TAG}/{Path(rel).name}")
        remote._validate_item(rel, item)


@pytest.mark.skipif(not all((remote.REPO_ROOT / p).exists() for p in remote.PUBLISHED),
                    reason="local data files not present")
def test_manifest_hashes_and_sizes_match_local_files():
    assert remote.check_release_readiness() == []


def test_readiness_flags_url_and_hash_problems(repo):
    good = {"url": f"https://github.com/{remote.GITHUB_REPO}/releases/download/{remote.RELEASE_TAG}/zzz.parquet",
            "sha256": "a" * 64, "bytes": 5}
    problems = remote.check_release_readiness({remote.PUBLISHED[0]: good})
    assert any("does not match asset name" in p for p in problems)
    assert any("manifest keys differ" in p for p in problems)


# A. privacy-minimised deployment manifests ----------------------------------------------------------

def _original_frames():
    tissue = pd.DataFrame({
        "sampleID": ["TCGA-AA-0001-01", "TCGA-AA-0001-11", "TCGA-BB-0002-01"],
        "bcr_patient_barcode": ["TCGA-AA-0001", "TCGA-AA-0001", "TCGA-BB-0002"],
        "sample_type": ["Primary Tumor", "Solid Tissue Normal", "Primary Tumor"],
        "sample_type_id": [1.0, 11.0, 1.0], "label": [1, 0, 1], "has_rna": [True] * 3, "has_methylation": [True] * 3})
    cfdna = pd.DataFrame({
        "gsm": ["GSM1", "GSM2"], "title": ["P1", "P2"], "disease state": ["Colorectal cancer patient", "Healthy individual"],
        "crc grade": ["Stage_I", None], "tissue": ["Plasma"] * 2, "label": [1, 0], "has_m_tag": [True, False],
        "stage": ["Stage_I", "Normal"]}, index=pd.Index(["P1", "P2"], name="sample_id"))
    g44 = pd.DataFrame({"group": ["healthy_normal", "tumor"], "label": [0, 1]}, index=pd.Index(["GSM9", "GSM8"], name="sampleID"))
    g39 = pd.DataFrame({"label": [1, 0], "tnm_stage": ["4", None], "group": ["tumor", "normal"]},
                       index=pd.Index(["GSM7", "GSM6"], name="sampleID"))
    return dict(zip(remote.DEPLOYMENT_MANIFESTS, [tissue, cfdna, g44, g39]))


def test_deployment_manifests_drop_identifiers_and_keep_everything_else(repo):
    frames = _original_frames()
    hashes = {}
    for rel, frame in frames.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    remote.build_deployment_manifests()
    for rel, spec in remote.DEPLOYMENT_MANIFESTS.items():
        out = pd.read_parquet(repo / spec["deploy"])
        original = frames[rel]
        assert not ({"bcr_patient_barcode", "gsm", "title"} & set(out.columns))
        assert list(out.columns) == spec["columns"]
        pd.testing.assert_frame_equal(out, original[spec["columns"]])      # values, order and index unchanged
        assert out.index.equals(original.index)
        assert hashlib.sha256((repo / rel).read_bytes()).hexdigest() == hashes[rel]   # original untouched


def test_deployment_manifest_build_fails_when_expected_column_missing(repo):
    frames = _original_frames()
    rel = "data/interim/tissue/sample_manifest.parquet"
    for r, frame in frames.items():
        (repo / r).parent.mkdir(parents=True, exist_ok=True)
        (frame.drop(columns=["label"]) if r == rel else frame).to_parquet(repo / r)
    with pytest.raises(SystemExit, match="expected columns not found"):
        remote.build_deployment_manifests()


@pytest.mark.skipif(not all((remote.REPO_ROOT / s["deploy"]).exists() for s in remote.DEPLOYMENT_MANIFESTS.values()),
                    reason="deployment manifests not built locally")
def test_real_deployment_manifests_are_minimal_and_equal_to_originals():
    for rel, spec in remote.DEPLOYMENT_MANIFESTS.items():
        out = pd.read_parquet(remote.REPO_ROOT / spec["deploy"])
        assert not ({"bcr_patient_barcode", "gsm", "title"} & (set(out.columns) | {out.index.name}))
        original = pd.read_parquet(remote.REPO_ROOT / rel)
        pd.testing.assert_frame_equal(out, original[spec["columns"]])


# Consumers: the picker works from the deployment manifest alone --------------------------------------

def test_sample_picker_reads_deployment_manifest_when_original_absent(tmp_path):
    base = tmp_path / "site"
    matrix_rel = "data/interim/tissue/rna_expression.parquet"
    orig_rel = "data/interim/tissue/sample_manifest.parquet"
    ids = ["TCGA-AA-0001-01", "TCGA-AA-0001-11", "TCGA-BB-0002-01"]
    (base / "data/interim/tissue").mkdir(parents=True)
    (base / "data/deploy").mkdir(parents=True)
    pd.DataFrame(np.arange(6.0).reshape(3, 2), columns=["g1", "g2"], index=pd.Index(ids, name="sampleID")).reset_index() \
        .to_parquet(base / matrix_rel)
    frames = _original_frames()
    frames[orig_rel][list(remote.DEPLOYMENT_MANIFESTS[orig_rel]["columns"])].to_parquet(
        base / remote.DEPLOYMENT_MANIFESTS[orig_rel]["deploy"])
    entry = {"model_id": "m", "training_dataset": "t", "class_labels": {"0": "Normal", "1": "Tumor"},
             "sample_sources": [{"dataset": "TCGA-COAD", "matrix_file": matrix_rel, "manifest_file": orig_rel,
                                 "id_column": "sampleID", "label_column": "label"}]}
    assert ss.check_availability(entry, base_dir=base).status == ss.AVAILABLE
    samples = ss.list_samples(entry, base_dir=base)
    assert samples["sample_id"].tolist() == ids                                  # order preserved
    assert samples["label"].tolist() == ["Tumor", "Normal", "Tumor"]            # labels unchanged
    frame = ss.load_sample_frame(entry, [ids[1]], features=["g1", "g2"], base_dir=base)
    assert list(frame.columns) == ["g1", "g2"] and frame.attrs["sample_info"]["label"].tolist() == ["Normal"]


def test_missing_manifest_is_fetched_as_deployment_copy_not_original(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(ss, "REPO_ROOT", repo)
    entry = {"sample_sources": [{"dataset": "TCGA-COAD", "matrix_file": REL,
                                 "manifest_file": "data/interim/tissue/sample_manifest.parquet"}]}
    deploy = remote.DEPLOYMENT_MANIFESTS["data/interim/tissue/sample_manifest.parquet"]["deploy"]
    remote.MANIFEST.write_text(json.dumps({
        REL: {"url": (tmp_path / "x").as_uri(), "sha256": "a" * 64, "bytes": 5},
        deploy: {"url": (tmp_path / "y").as_uri(), "sha256": "a" * 64, "bytes": 7}}))
    availability = ss.check_availability(entry)
    assert availability.status == ss.DOWNLOADABLE
    assert deploy in availability.missing and "data/interim/tissue/sample_manifest.parquet" not in availability.missing


# Final review: index preservation on the real manifests, joins, precedence, path interactions -----------

REAL_MATRIX = {
    "data/interim/tissue/sample_manifest.parquet": ("data/interim/tissue/rna_expression.parquet", "sampleID"),
    "data/interim/liquid_biopsy/gse124600_manifest.parquet": ("data/interim/liquid_biopsy/gse124600_log1p_umepm.parquet", "sample_id"),
    "data/interim/external_rna/gse44076_manifest.parquet": ("data/interim/external_rna/gse44076_gene_expression.parquet", "sampleID"),
    "data/interim/external_rna/gse39582_manifest.parquet": ("data/interim/external_rna/gse39582_gene_expression.parquet", "sampleID"),
}
_REAL = all((remote.REPO_ROOT / p).exists() for rel, (m, _) in REAL_MATRIX.items() for p in (rel, m, remote.DEPLOYMENT_MANIFESTS[rel]["deploy"]))
needs_real = pytest.mark.skipif(not _REAL, reason="local research data or deployment manifests not present")


@needs_real
@pytest.mark.parametrize("rel", sorted(REAL_MATRIX))
def test_real_deployment_manifest_preserves_index_exactly(rel):
    spec = remote.DEPLOYMENT_MANIFESTS[rel]
    original = pd.read_parquet(remote.REPO_ROOT / rel)
    deploy = pd.read_parquet(remote.REPO_ROOT / spec["deploy"])
    pd.testing.assert_index_equal(deploy.index, original.index, exact=True)     # values, order, dtype, name
    assert deploy.index.name == original.index.name and deploy.index.dtype == original.index.dtype
    assert len(deploy) == len(original)
    pd.testing.assert_frame_equal(deploy, original[spec["columns"]], check_exact=True)


@needs_real
@pytest.mark.parametrize("rel", sorted(REAL_MATRIX))
def test_real_matrix_ids_join_deployment_manifest_one_to_one(rel):
    import pyarrow.parquet as pq

    matrix, id_col = REAL_MATRIX[rel]
    deploy = pd.read_parquet(remote.REPO_ROOT / remote.DEPLOYMENT_MANIFESTS[rel]["deploy"])
    manifest_ids = [str(x) for x in (deploy[id_col] if id_col in deploy.columns else deploy.index)]
    matrix_ids = [str(x) for x in pq.ParquetFile(remote.REPO_ROOT / matrix).read(columns=[id_col]).column(id_col).to_pylist()]
    assert len(set(manifest_ids)) == len(manifest_ids)
    assert set(matrix_ids) == set(manifest_ids)


def _site(tmp_path, labels_original=None):
    """A deployment tree: matrix plus deployment manifest, optionally an original manifest with other labels."""
    base = tmp_path / "site"
    matrix = "data/interim/tissue/rna_expression.parquet"
    original = "data/interim/tissue/sample_manifest.parquet"
    deploy = remote.DEPLOYMENT_MANIFESTS[original]["deploy"]
    ids = ["TCGA-AA-0001-01", "TCGA-AA-0001-11", "TCGA-BB-0002-01"]
    (base / "data/interim/tissue").mkdir(parents=True)
    (base / "data/deploy").mkdir(parents=True)
    pd.DataFrame({"sampleID": ids, "g1": [1.0, 2.0, 3.0], "g2": [4.0, 5.0, 6.0]}).to_parquet(base / matrix)
    frame = _original_frames()[original]
    frame[remote.DEPLOYMENT_MANIFESTS[original]["columns"]].to_parquet(base / deploy)
    if labels_original is not None:
        changed = frame.copy()
        changed["label"] = labels_original
        changed.to_parquet(base / original)
    entry = {"model_id": "m", "training_dataset": "t", "class_labels": {"0": "Normal", "1": "Tumor"},
             "sample_sources": [{"dataset": "TCGA-COAD", "matrix_file": matrix, "manifest_file": original,
                                 "id_column": "sampleID", "label_column": "label"}]}
    return base, entry, ids


def test_local_original_manifest_is_preferred_over_deployment_copy(tmp_path):
    base, entry, ids = _site(tmp_path, labels_original=[0, 0, 0])      # original disagrees with the deployment copy
    assert ss.list_samples(entry, base_dir=base)["label"].tolist() == ["Normal"] * 3
    (base / "data/interim/tissue/sample_manifest.parquet").unlink()
    assert ss.list_samples(entry, base_dir=base)["label"].tolist() == ["Tumor", "Normal", "Tumor"]


def test_data_dir_with_base_dir_outside_repo_and_no_originals(tmp_path, monkeypatch, repo):
    base, entry, ids = _site(tmp_path)
    elsewhere = tmp_path / "empty_base"
    elsewhere.mkdir()
    monkeypatch.setattr(ss, "REPO_ROOT", repo)
    monkeypatch.setenv(remote.ENV_REMOTE, "off")
    assert ss.check_availability(entry, base_dir=elsewhere).status == ss.UNAVAILABLE
    monkeypatch.setenv(remote.ENV_DATA_DIR, str(base / "data"))
    assert ss.check_availability(entry, base_dir=elsewhere).status == ss.AVAILABLE
    assert ss.list_samples(entry, base_dir=elsewhere)["sample_id"].tolist() == ids
    frame = ss.load_sample_frame(entry, [ids[1]], features=["g2", "g1"], base_dir=elsewhere)
    assert list(frame.columns) == ["g2", "g1"] and frame.attrs["sample_info"]["label"].tolist() == ["Normal"]


def test_deployed_repo_without_originals_or_research_data_uses_data_dir(tmp_path, monkeypatch, repo):
    base, entry, ids = _site(tmp_path)
    monkeypatch.setattr(ss, "REPO_ROOT", repo)                          # deployed checkout: nothing under data/
    monkeypatch.setenv(remote.ENV_DATA_DIR, str(base / "data"))
    monkeypatch.setenv(remote.ENV_REMOTE, "off")
    assert ss.check_availability(entry).status == ss.AVAILABLE
    assert ss.list_samples(entry)["label"].tolist() == ["Tumor", "Normal", "Tumor"]
    assert not (repo / "data").exists()                                 # nothing was written into the checkout


def test_download_cache_is_used_after_a_fetch_and_not_refetched(tmp_path, monkeypatch, repo):
    monkeypatch.setattr(ss, "REPO_ROOT", repo)
    target = _serve(tmp_path, repo)
    cache_copy = remote.download(target)
    assert cache_copy.read_bytes() == PAYLOAD
    (tmp_path / "asset.bin").unlink()                                    # a second fetch would now fail
    assert remote.locate(target) == cache_copy and remote.download(target) == cache_copy


def test_read_only_location_falls_back_to_temp_cache(tmp_path, monkeypatch, repo):
    import os

    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    target = _serve(tmp_path, repo)
    repo.chmod(0o500)
    try:
        got = remote.download(target)
    finally:
        repo.chmod(0o700)
    assert got.read_bytes() == PAYLOAD and str(got).startswith(str(tmp_path / "tmp"))
    assert not target.exists() and _no_partials(repo, tmp_path)


def test_symlinked_data_folder_still_maps_to_repo_relative_path(tmp_path, repo):
    real = tmp_path / "storage"
    (real / "interim").mkdir(parents=True)
    (repo / "data").symlink_to(real)
    assert remote._rel(repo / "data/interim/x.parquet") == "data/interim/x.parquet"


def test_originals_are_never_in_manifest_or_asset_names():
    data = json.loads(Path(remote.MANIFEST).read_text())
    original_names = {Path(o).name for o in remote.DEPLOYMENT_MANIFESTS}
    assert not set(data) & set(remote.DEPLOYMENT_MANIFESTS)
    assert not original_names & {Path(k).name for k in data}
    assert not original_names & {Path(i["url"]).name for i in data.values()}


@needs_real
def test_readiness_reads_each_deployment_manifest_once(monkeypatch):
    reads = []
    real = pd.read_parquet
    monkeypatch.setattr(remote.pd, "read_parquet", lambda path, *a, **k: (reads.append(Path(path).name), real(path, *a, **k))[1])
    assert remote.check_release_readiness() == []
    deploy_names = [Path(s["deploy"]).name for s in remote.DEPLOYMENT_MANIFESTS.values()]
    assert sorted(reads) == sorted(deploy_names)                         # exactly one read each


# Final pre-commit review additions ---------------------------------------------------------------------------

@pytest.mark.parametrize("base", ["http://mirror.example/data", "ftp://mirror.example/data", "mirror.example/data", "javascript:alert(1)//"])
def test_base_url_override_must_use_an_allowed_scheme(repo, monkeypatch, base):
    _serve(repo.parent, repo)
    monkeypatch.setenv(remote.ENV_BASE_URL, base)
    with pytest.raises(remote.ManifestError, match="url must be"):
        remote.remote_item(repo / REL)


def test_base_url_override_with_https_is_used_and_still_checksum_verified(repo, monkeypatch, tmp_path):
    _serve(tmp_path, repo)
    monkeypatch.setenv(remote.ENV_BASE_URL, "https://mirror.example/data/")
    item = remote.remote_item(repo / REL)
    assert item["url"] == "https://mirror.example/data/rna_expression.parquet"
    assert item["sha256"] == hashlib.sha256(PAYLOAD).hexdigest() and item["bytes"] == len(PAYLOAD)


def test_downloads_send_no_credentials(repo, tmp_path, monkeypatch):
    target = _serve(tmp_path, repo)
    seen = {}
    real = remote.urllib.request.urlopen

    def spy(request, *a, **k):
        seen["type"] = type(request).__name__           # a bare URL string: no Request object, so no headers added
        return real(request, *a, **k)

    monkeypatch.setattr(remote.urllib.request, "urlopen", spy)
    remote.download(target)
    assert seen["type"] == "str"


def test_deployment_manifest_build_is_byte_deterministic(repo):
    for rel, frame in _original_frames().items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(repo / rel)
    remote.build_deployment_manifests()
    first = {s["deploy"]: (repo / s["deploy"]).read_bytes() for s in remote.DEPLOYMENT_MANIFESTS.values()}
    remote.build_deployment_manifests()
    assert first == {s["deploy"]: (repo / s["deploy"]).read_bytes() for s in remote.DEPLOYMENT_MANIFESTS.values()}
