"""Logging setup.

Modules log through ``logging.getLogger(__name__)``. Entry points call
:func:`configure_logging` once, which by default prints bare messages to
stdout, so console output looks like the earlier ``print`` output.
"""

from __future__ import annotations

import logging
import sys

from oncoomics.core.config import project_config


def configure_logging(level: str | int | None = None) -> None:
    """Configure the root logger for command-line use.

    ``level`` defaults to ``logging.level`` in ``configs/project.yaml``.
    """
    settings = project_config().get("logging", {})
    logging.basicConfig(
        level=level or settings.get("level", "INFO"),
        format=settings.get("format", "%(message)s"),
        stream=sys.stdout,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Return a module logger."""
    return logging.getLogger(name)
