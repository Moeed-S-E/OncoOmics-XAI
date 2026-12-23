"""Which commit is this app running? Shown as a small caption so a deployment can be checked against the repository."""
from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from pathlib import Path

ENV_BUILD_ID = "ONCOOMICS_BUILD_ID"
REPO_ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def build_id() -> str:
    """Short commit of the checkout this code runs from, else ``$ONCOOMICS_BUILD_ID``, else ``unknown``.

    The environment variable wins so a build system can state the commit when the checkout has no ``.git``.
    """
    explicit = os.environ.get(ENV_BUILD_ID, "").strip()
    if explicit:
        return explicit[:40]
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short=7", "HEAD"],
                             capture_output=True, text=True, timeout=3, check=True)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"
