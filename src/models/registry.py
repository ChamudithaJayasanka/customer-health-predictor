"""Model artifact persistence helpers using joblib."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.config import CONFIG
from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_artifact(obj: Any, filename: str, artifacts_dir: Path | None = None) -> Path:
    """Serialize a model or preprocessing artifact to ``artifacts/``."""
    target_dir = artifacts_dir or CONFIG.paths.artifacts_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / filename
    joblib.dump(obj, output_path)
    logger.info("Saved artifact to %s", output_path)
    return output_path


def load_artifact(filename: str, artifacts_dir: Path | None = None) -> Any:
    """Load a serialized artifact from ``artifacts/``."""
    target_dir = artifacts_dir or CONFIG.paths.artifacts_dir
    artifact_path = target_dir / filename
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artifact not found: {artifact_path}")
    logger.info("Loaded artifact from %s", artifact_path)
    return joblib.load(artifact_path)
