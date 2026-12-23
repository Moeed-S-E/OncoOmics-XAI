"""Fetch large, git-ignored data files from a GitHub Release when they are missing locally.

``configs/remote_data.json`` maps a repo-relative path to a release asset URL, a SHA-256 and a byte size.
Files that already exist locally are never touched, so local development is unaffected.

Sample manifests are published only as *deployment manifests*: copies reduced to the columns the portal
needs, without patient barcodes, GSM accessions or descriptive titles. The original research manifests
stay in ``data/interim/`` and are never uploaded. See ``docs/deployment.md``.

Maintainer commands (publication itself stays a manual ``gh release create``)::

    uv run python -m oncoomics.data.remote build-deploy-manifests
    uv run python -m oncoomics.data.remote publish    # rebuilds deployment manifests, writes the manifest, prints gh command
    uv run python -m oncoomics.data.remote check      # verifies manifest against the local files, no network
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "configs" / "remote_data.json"
GITHUB_REPO = "Moeed-S-E/OncoOmics-XAI"
RELEASE_TAG = "data-v1"
DEPLOY_DIR = "data/deploy"

# Original research manifest -> (deployment manifest, columns kept, in this order).
# The sample id (a column or the index) is always kept: it is the key that joins a manifest row to its matrix
# row and to the model's training-sample list. Everything not listed here is dropped.
#   * ``bcr_patient_barcode``: patient identifier, needed only for patient-grouped training (not run in the portal).
#   * ``gsm`` / ``title`` (GSE124600): ``title`` equals the index, so nothing is lost; ``gsm`` is an accession.
# Labels, sample types, stages and group columns are kept unchanged although the picker reads only the label.
DEPLOYMENT_MANIFESTS: dict[str, dict] = {
    "data/interim/tissue/sample_manifest.parquet": {
        "deploy": f"{DEPLOY_DIR}/tissue_sample_manifest_deploy.parquet",
        "columns": ["sampleID", "sample_type", "sample_type_id", "label", "has_rna", "has_methylation"],
    },
    "data/interim/liquid_biopsy/gse124600_manifest.parquet": {
        "deploy": f"{DEPLOY_DIR}/gse124600_manifest_deploy.parquet",
        "columns": ["disease state", "crc grade", "tissue", "label", "has_m_tag", "stage"],   # index sample_id kept
    },
    "data/interim/external_rna/gse44076_manifest.parquet": {
        "deploy": f"{DEPLOY_DIR}/gse44076_manifest_deploy.parquet",
        "columns": ["group", "label"],                                                        # index sampleID kept
    },
    "data/interim/external_rna/gse39582_manifest.parquet": {
        "deploy": f"{DEPLOY_DIR}/gse39582_manifest_deploy.parquet",
        "columns": ["label", "tnm_stage", "group"],                                           # index sampleID kept
    },
}
FORBIDDEN_COLUMNS = {"bcr_patient_barcode", "gsm", "title"}

# Matrices published as they are (feature values only; row keys are the sample ids).
PUBLISHED_MATRICES = [
    "data/interim/tissue/rna_expression.parquet",
    "data/interim/liquid_biopsy/gse124600_log1p_umepm.parquet",
    "data/interim/external_rna/gse44076_gene_expression.parquet",
    "data/interim/external_rna/gse39582_gene_expression.parquet",
]
# The upload allowlist: matrices plus deployment manifests. Original manifests are never in it.
PUBLISHED = PUBLISHED_MATRICES + [v["deploy"] for v in DEPLOYMENT_MANIFESTS.values()]

ENV_DATA_DIR = "ONCOOMICS_DATA_DIR"      # directory that replaces the repo's ``data/`` folder
ENV_REMOTE = "ONCOOMICS_REMOTE_DATA"      # set to "off" to forbid downloads
ENV_BASE_URL = "ONCOOMICS_DATA_BASE_URL"  # replaces the release URL prefix in the manifest
DOWNLOAD_TIMEOUT_S = 60
ALLOWED_SCHEMES = {"https", "file"}       # file: is for tests and local mirrors
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """The remote-data manifest or one of its entries is malformed."""


def deployment_manifest_for(rel: str) -> str | None:
    """Repo-relative deployment manifest that stands in for original manifest ``rel``, if one is defined."""
    spec = DEPLOYMENT_MANIFESTS.get(rel)
    return spec["deploy"] if spec else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_item(rel: str, item: object) -> dict:
    if not isinstance(item, dict):
        raise ManifestError(f"{rel}: entry must be an object")
    missing = [k for k in ("url", "sha256", "bytes") if k not in item]
    if missing:
        raise ManifestError(f"{rel}: entry is missing {', '.join(missing)}")
    url, sha, size = item["url"], item["sha256"], item["bytes"]
    if not isinstance(url, str) or urllib.parse.urlparse(url).scheme not in ALLOWED_SCHEMES:
        raise ManifestError(f"{rel}: url must be a string using one of {sorted(ALLOWED_SCHEMES)}")
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        raise ManifestError(f"{rel}: sha256 must be 64 lowercase hex characters")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ManifestError(f"{rel}: bytes must be a positive integer")
    return item


def _load_manifest() -> dict:
    if not MANIFEST.exists():
        return {}
    try:
        data = json.loads(MANIFEST.read_text())
    except json.JSONDecodeError as error:
        raise ManifestError(f"{MANIFEST.name} is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ManifestError(f"{MANIFEST.name} must be a JSON object keyed by repo-relative path")
    return data


def _rel(path: Path, root: Path | None = None) -> str | None:
    """``path`` relative to ``root`` (default: the repository), or None when it lies outside it.

    The unresolved path is tried first so a ``data/`` folder that is a symlink still maps to ``data/...``.
    """
    root = Path(root) if root is not None else REPO_ROOT
    path = Path(path)
    for p, r in ((path, root), (path.resolve(), root.resolve())):
        try:
            return p.relative_to(r).as_posix()
        except ValueError:
            continue
    return None


def _candidates(rel: str, root: Path | None = None) -> list[Path]:
    """Places a root-relative data file may live, most specific first: configured data dir, root, download cache."""
    out = []
    data_dir = os.environ.get(ENV_DATA_DIR)
    if data_dir and rel.startswith("data/"):
        out.append(Path(data_dir).expanduser() / rel[len("data/"):])
    out.append((Path(root) if root is not None else REPO_ROOT) / rel)
    out.append(Path(tempfile.gettempdir()) / "oncoomics-data" / rel)
    return out


def locate(path: Path, root: Path | None = None) -> Path | None:
    """Existing local copy of ``path`` (the path itself, then data dir, root, download cache), or None.

    ``root`` is the directory ``path`` is relative to when it was built (the repository by default).
    """
    path = Path(path)
    if path.exists():
        return path
    rel = _rel(path, root)
    return next((c for c in _candidates(rel, root) if c.exists()), None) if rel else None


def remote_item(path: Path, root: Path | None = None) -> dict | None:
    """Validated manifest entry for ``path`` if downloading is allowed and the file is listed.

    Raises ManifestError when the file is listed but its entry is invalid.
    """
    if os.environ.get(ENV_REMOTE, "on").lower() in {"off", "0", "false", "no"}:
        return None
    rel = _rel(path, root)
    if not rel:
        return None
    raw = _load_manifest().get(rel)
    if raw is None:
        return None
    item = dict(_validate_item(rel, raw))
    if os.environ.get(ENV_BASE_URL):
        item["url"] = os.environ[ENV_BASE_URL].rstrip("/") + "/" + Path(rel).name
        _validate_item(rel, item)      # the override must meet the same scheme rule as manifest URLs
    return item


def _fetch(item: dict, tmp: str) -> None:
    """Stream ``item['url']`` into ``tmp``; abort as soon as more than the declared bytes arrive."""
    declared = item["bytes"]
    written = 0
    with urllib.request.urlopen(item["url"], timeout=DOWNLOAD_TIMEOUT_S) as resp, open(tmp, "wb") as out:  # noqa: S310
        while chunk := resp.read(1 << 20):
            written += len(chunk)
            if written > declared:
                raise OSError(f"size mismatch: more than the declared {declared} bytes arrived")
            out.write(chunk)
    if written != declared:
        raise OSError(f"size mismatch: received {written} bytes, declared {declared}")
    if _sha256(Path(tmp)) != item["sha256"]:
        raise OSError("checksum mismatch")


def download(path: Path, root: Path | None = None) -> Path:
    """Download ``path`` from the manifest, verifying byte size and SHA-256. Atomic.

    The file appears at its final location only after both checks pass, and the temporary file is removed on
    every failure. Raises FileNotFoundError when the download fails and ManifestError for an invalid entry. An
    existing local copy is returned untouched. Writes to the configured data dir or the repo, falling back to the
    system temp directory when that location is read-only.
    """
    existing = locate(path, root)
    if existing:
        return existing
    item = remote_item(path, root)
    rel = _rel(path, root)
    if not item or not rel:
        raise FileNotFoundError(f"{path} is missing and no download source is configured")
    last: Exception | None = None
    for target in _candidates(rel, root):
        tmp = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")
            os.close(fd)
            _fetch(item, tmp)
            os.replace(tmp, target)
            return target
        except PermissionError as error:   # read-only location: try the next one
            last = error
        except Exception as error:
            raise FileNotFoundError(f"{path} could not be downloaded: {error}") from error
        finally:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
    raise FileNotFoundError(f"{path} could not be downloaded: {last}")


# Release probe -------------------------------------------------------------------------------------------

PROBE_TIMEOUT_S = 8
PROBE_TTL_S = 120


@dataclass(frozen=True)
class ProbeResult:
    ok: bool
    detail: str
    status: int | None = None


def probe_item(item: dict) -> ProbeResult:
    """Check that a manifest asset is actually published and has the declared size, without downloading it.

    Sends one request for the first byte (``Range: bytes=0-0``) and closes the connection without reading the body.
    No credentials are sent, so a private asset reports as not found. ``ok`` is False for HTTP errors, unreachable
    hosts and a size that differs from the manifest. Never raises.
    """
    try:
        request = urllib.request.Request(item["url"], headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=PROBE_TIMEOUT_S) as resp:   # noqa: S310
            status = getattr(resp, "status", None) or 200
            content_range = resp.headers.get("Content-Range") or ""
            length = resp.headers.get("Content-Length") or ""
        total = None
        if status == 206:
            if "/" in content_range and content_range.rsplit("/", 1)[1].isdigit():
                total = int(content_range.rsplit("/", 1)[1])
        elif length.isdigit():
            total = int(length)
    except urllib.error.HTTPError as error:
        return ProbeResult(False, f"HTTP {error.code}", error.code)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
        reason = getattr(error, "reason", error)
        return ProbeResult(False, f"could not be reached ({reason})")
    if total is None:
        return ProbeResult(False, "response did not confirm the asset size", status)
    if total != item["bytes"]:
        return ProbeResult(False, f"published size {total} differs from the manifest ({item['bytes']})", status)
    return ProbeResult(True, "published", status)


_PROBE_CACHE: dict[str, tuple[float, ProbeResult]] = {}


def probe_cached(item: dict) -> ProbeResult:
    """``probe_item`` with a short in-process cache so page reruns do not repeat network requests."""
    key = f"{item['url']}|{item['bytes']}"
    hit = _PROBE_CACHE.get(key)
    now = time.monotonic()
    if hit and now - hit[0] < PROBE_TTL_S:
        return hit[1]
    result = probe_item(item)
    _PROBE_CACHE[key] = (now, result)
    return result


def clear_probe_cache() -> None:
    _PROBE_CACHE.clear()


# Maintainer tooling --------------------------------------------------------------------------------------

def build_deployment_manifests() -> list[Path]:
    """Write each deployment manifest from its original. Row order, index and retained values are unchanged.

    The original files are only read. Fails if a retained column is absent or a forbidden one would be kept.
    """
    written = []
    for rel, spec in DEPLOYMENT_MANIFESTS.items():
        src = REPO_ROOT / rel
        if not src.exists():
            sys.exit(f"Missing original manifest: {rel}")
        frame = pd.read_parquet(src)
        absent = [c for c in spec["columns"] if c not in frame.columns]
        if absent:
            sys.exit(f"{rel}: expected columns not found: {absent}")
        leaked = FORBIDDEN_COLUMNS & set(spec["columns"])
        if leaked:
            sys.exit(f"{rel}: forbidden columns in allowlist: {sorted(leaked)}")
        out = frame[spec["columns"]]
        dest = REPO_ROOT / spec["deploy"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(dest)
        written.append(dest)
    return written


def _expected_manifest() -> dict:
    out = {}
    for rel in PUBLISHED:
        f = REPO_ROOT / rel
        if not f.exists():
            sys.exit(f"Missing local file: {rel}")
        out[rel] = {
            "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/{f.name}",
            "sha256": _sha256(f),
            "bytes": f.stat().st_size,
        }
    return out


def check_release_readiness(manifest: dict | None = None) -> list[str]:
    """Problems that would break the first release. Empty list means ready. No network access."""
    problems: list[str] = []
    names = [Path(r).name for r in PUBLISHED]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        problems.append(f"duplicate asset file names: {dupes}")
    originals = set(DEPLOYMENT_MANIFESTS)
    if originals & set(PUBLISHED):
        problems.append(f"original manifests are in the upload allowlist: {sorted(originals & set(PUBLISHED))}")
    manifest = _load_manifest() if manifest is None else manifest
    if set(manifest) != set(PUBLISHED):
        problems.append(f"manifest keys differ from allowlist: {sorted(set(manifest) ^ set(PUBLISHED))}")
    for rel in PUBLISHED:
        item = manifest.get(rel)
        if item is None:
            continue
        try:
            _validate_item(rel, item)
        except ManifestError as error:
            problems.append(str(error))
            continue
        expected_url = f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/{Path(rel).name}"
        if item["url"] != expected_url:
            problems.append(f"{rel}: url {item['url']} does not match asset name {expected_url}")
        local = REPO_ROOT / rel
        if local.exists():
            if local.stat().st_size != item["bytes"]:
                problems.append(f"{rel}: declared bytes differ from the local file")
            elif _sha256(local) != item["sha256"]:
                problems.append(f"{rel}: sha256 differs from the local file")
        else:
            problems.append(f"{rel}: local file missing, cannot verify")
    for orig, spec in DEPLOYMENT_MANIFESTS.items():
        dep = REPO_ROOT / spec["deploy"]
        if dep.exists():
            frame = pd.read_parquet(dep)   # one read: columns and index name come from the same frame
            leaked = (set(frame.columns) | {frame.index.name}) & FORBIDDEN_COLUMNS
            if leaked:
                problems.append(f"{spec['deploy']}: contains forbidden columns {sorted(leaked)}")
    return problems


def publish() -> None:
    """Rebuild deployment manifests, write ``configs/remote_data.json`` and print the (manual) gh command."""
    build_deployment_manifests()
    manifest = _expected_manifest()
    MANIFEST.parent.mkdir(exist_ok=True)
    problems = check_release_readiness(manifest)
    if problems:
        sys.exit("Not release-ready:\n  " + "\n  ".join(problems))
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {MANIFEST.relative_to(REPO_ROOT)}. Nothing was uploaded. To publish, run this yourself:\n")
    print(f"gh release create {RELEASE_TAG} --repo {GITHUB_REPO} --title 'Portal sample data' "
          f"--notes 'Public TCGA-COAD and GEO derived matrices for the portal sample picker.' \\\n  "
          + " \\\n  ".join(PUBLISHED))


def check() -> None:
    problems = check_release_readiness()
    if problems:
        sys.exit("Not release-ready:\n  " + "\n  ".join(problems))
    print(f"OK: {len(PUBLISHED)} assets, unique names, URLs, sizes and hashes match the local files.")


if __name__ == "__main__":
    commands = {"publish": publish, "check": check, "build-deploy-manifests": build_deployment_manifests}
    if len(sys.argv) == 2 and sys.argv[1] in commands:
        commands[sys.argv[1]]()
    else:
        sys.exit(f"usage: python -m oncoomics.data.remote {{{'|'.join(commands)}}}")
