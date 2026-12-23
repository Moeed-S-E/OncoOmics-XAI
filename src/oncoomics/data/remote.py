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


def ensure_local(path: Path) -> Path:
    """Return ``path``; download it first if it is missing and listed in the manifest.

    Raises FileNotFoundError when the file is missing and cannot be fetched.
    """
    path = Path(path)
    if path.exists():
        return path
    try:
        rel = path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        raise FileNotFoundError(path)
    item = _load_manifest().get(rel)
    if not item:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    os.close(fd)
    try:
        with urllib.request.urlopen(item["url"], timeout=120) as resp, open(tmp, "wb") as out:  # noqa: S310
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        if _sha256(Path(tmp)) != item["sha256"]:
            raise OSError(f"Checksum mismatch for {rel}")
        os.replace(tmp, path)
    except Exception as error:
        raise FileNotFoundError(f"{path} is missing and could not be downloaded: {error}") from error
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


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
