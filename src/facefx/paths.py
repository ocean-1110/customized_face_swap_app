"""Project directories. Everything the app writes stays under the project root."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Root of the project (override with FACEFX_HOME, used by the tests)."""
    override = os.environ.get("FACEFX_HOME")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[2]


def models_dir() -> Path:
    return project_root() / "models"


def reports_dir() -> Path:
    return project_root() / "reports"


def config_dir() -> Path:
    return project_root() / "config"


def cache_dir() -> Path:
    """OpenVINO compiled-model cache (cuts GPU start-up time after the first run)."""
    return project_root() / ".ov_cache"
