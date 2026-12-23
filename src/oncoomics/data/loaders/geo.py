"""GEO download helpers.

Moved unchanged from the pre-migration external validation scripts:
``is_valid_gzip`` and ``download_if_missing`` from ``external_validation.py``
(GSE42752), and ``fetch_with_resume`` and ``download_gzip`` from
``external_validation_gse39582.py``. Cohort-specific parsers stay in their
evaluation modules because each GEO series labels samples differently.

Every helper reuses a complete cached file and downloads only when the file
is missing or truncated.
"""

from __future__ import annotations

import gzip
import http.client
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)


def is_valid_gzip(path: Path) -> bool:
    """Return True if ``path`` decompresses completely."""
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except (OSError, EOFError):
        return False


def download_if_missing(url: str, dest: Path) -> None:
    """Download over HTTPS to a temp file, so an interrupted run never leaves a partial file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if is_valid_gzip(dest):
            logger.info(f"Using cached {dest}")
            return
        logger.info(f"Cached {dest} is incomplete; downloading again.")
        dest.unlink()

    logger.info(f"Downloading {url} -> {dest} ...")
    partial = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, partial)
    if not is_valid_gzip(partial):
        partial.unlink()
        raise OSError(f"Download of {url} was incomplete. Run the script again.")
    partial.rename(dest)
    logger.info("Download complete.")


def fetch_with_resume(url: str, partial: Path, max_attempts: int = 10) -> None:
    """Download url into partial, resuming after dropped connections."""
    for attempt in range(1, max_attempts + 1):
        have = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        if have:
            request.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                mode = "ab" if response.status == 206 else "wb"
                expected = int(response.headers.get("Content-Length", -1))
                received = 0
                with open(partial, mode) as out:
                    try:
                        while chunk := response.read(1 << 16):
                            out.write(chunk)
                            received += len(chunk)
                    except http.client.IncompleteRead as err:
                        out.write(err.partial)
                        raise
                # A closed connection can end a fixed-size body without any error
                if 0 <= expected != received:
                    raise OSError(f"got {received} of {expected} bytes")
            return
        except urllib.error.HTTPError as err:
            if err.code == 416:  # already have the whole file
                return
            if err.code in (404, 403):
                raise
        except (http.client.IncompleteRead, OSError) as err:
            logger.info(
                f"  attempt {attempt}/{max_attempts} interrupted ({err.__class__.__name__}); retrying..."
            )
        time.sleep(min(2 * attempt, 15))
    raise OSError(f"Could not finish downloading {url}")


def download_gzip(urls: list[str], dest: Path) -> Path:
    """Download the first working URL to dest. A complete cached file is reused."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and is_valid_gzip(dest):
        logger.info(f"Using cached {dest}")
        return dest
    dest.unlink(missing_ok=True)

    partial = dest.with_suffix(dest.suffix + ".part")
    for url in urls:
        logger.info(f"Downloading {url} ...")
        try:
            fetch_with_resume(url, partial)
        except OSError as err:
            logger.info(f"  failed: {err}")
            partial.unlink(missing_ok=True)
            continue
        if is_valid_gzip(partial):
            partial.rename(dest)
            return dest
        partial.unlink(missing_ok=True)
    raise OSError(
        f"Could not download {dest.name}. Download it in a browser from {urls[0]} "
        f"and save it as {dest}."
    )
