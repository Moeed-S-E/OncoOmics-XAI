"""Fetch large, git-ignored data files from a GitHub Release when they are missing locally.

``configs/remote_data.json`` maps a repo-relative path to a release asset URL and a SHA-256.
Files that already exist locally are never touched, so local development is unaffected.

Publish (maintainer, once per data change)::

    uv run python -m oncoomics.data.remote publish        # writes the manifest, prints the gh commands
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "configs" / "remote_data.json"
GITHUB_REPO = "Moeed-S-E/OncoOmics-XAI"
RELEASE_TAG = "data-v1"
# Files the hosted portal needs for the "existing sample" picker. Methylation (788 MB) is deliberately excluded.
PUBLISHED = [
    "data/interim/tissue/rna_expression.parquet",
    "data/interim/tissue/sample_manifest.parquet",
    "data/interim/liquid_biopsy/gse124600_log1p_umepm.parquet",
    "data/interim/liquid_biopsy/gse124600_manifest.parquet",
    "data/interim/external_rna/gse44076_gene_expression.parquet",
    "data/interim/external_rna/gse44076_manifest.parquet",
    "data/interim/external_rna/gse39582_gene_expression.parquet",
    "data/interim/external_rna/gse39582_manifest.parquet",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest() -> dict:
    if not MANIFEST.exists():
        return {}
    return json.loads(MANIFEST.read_text())


ENV_DATA_DIR = "ONCOOMICS_DATA_DIR"      # directory that replaces the repo's ``data/`` folder
ENV_REMOTE = "ONCOOMICS_REMOTE_DATA"      # set to "off" to forbid downloads
ENV_BASE_URL = "ONCOOMICS_DATA_BASE_URL"  # replaces the release URL prefix in the manifest
DOWNLOAD_TIMEOUT_S = 60


def _rel(path: Path) -> str | None:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return None


def _candidates(rel: str) -> list[Path]:
    """Places a repo-relative data file may live, most specific first."""
    out = []
    data_dir = os.environ.get(ENV_DATA_DIR)
    if data_dir and rel.startswith("data/"):
        out.append(Path(data_dir).expanduser() / rel[len("data/"):])
    out.append(REPO_ROOT / rel)
    out.append(Path(tempfile.gettempdir()) / "oncoomics-data" / rel)
    return out


def locate(path: Path) -> Path | None:
    """Existing local copy of ``path`` (configured data dir, repo, then download cache), or None."""
    path = Path(path)
    if path.exists():
        return path
    rel = _rel(path)
    return next((c for c in _candidates(rel) if c.exists()), None) if rel else None


def remote_item(path: Path) -> dict | None:
    """Manifest entry for ``path`` if downloading is allowed and the file is listed."""
    if os.environ.get(ENV_REMOTE, "on").lower() in {"off", "0", "false", "no"}:
        return None
    rel = _rel(path)
    item = _load_manifest().get(rel) if rel else None
    if item and os.environ.get(ENV_BASE_URL):
        item = {**item, "url": os.environ[ENV_BASE_URL].rstrip("/") + "/" + Path(rel).name}
    return item


def download(path: Path) -> Path:
    """Download ``path`` from the manifest (checksum verified). Raises FileNotFoundError on any failure.

    Writes next to the configured data dir or the repo copy; falls back to the system temp directory
    when that location is read-only.
    """
    existing = locate(path)
    if existing:
        return existing
    item = remote_item(path)
    rel = _rel(path)
    if not item or not rel:
        raise FileNotFoundError(f"{path} is missing and no download source is configured")
    last: Exception | None = None
    for target in _candidates(rel):
        tmp = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")
            os.close(fd)
            with urllib.request.urlopen(item["url"], timeout=DOWNLOAD_TIMEOUT_S) as resp, open(tmp, "wb") as out:  # noqa: S310
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            if _sha256(Path(tmp)) != item["sha256"]:
                raise OSError("checksum mismatch")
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


def publish() -> None:
    manifest, names = {}, []
    for rel in PUBLISHED:
        f = REPO_ROOT / rel
        if not f.exists():
            sys.exit(f"Missing local file: {rel}")
        manifest[rel] = {
            "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/{f.name}",
            "sha256": _sha256(f),
            "bytes": f.stat().st_size,
        }
        names.append(rel)
    if len({Path(r).name for r in names}) != len(names):
        sys.exit("Asset file names must be unique.")
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {MANIFEST.relative_to(REPO_ROOT)}. Upload the files with:\n")
    print(f"gh release create {RELEASE_TAG} --repo {GITHUB_REPO} --title 'Portal sample data' "
          f"--notes 'Public TCGA-COAD and GEO derived matrices for the portal sample picker.' \\\n  "
          + " \\\n  ".join(names))


if __name__ == "__main__":
    if sys.argv[1:] == ["publish"]:
        publish()
    else:
        sys.exit("usage: python -m oncoomics.data.remote publish")
