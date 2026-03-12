from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from backend.config import settings


def load_model_artifact() -> dict[str, Any]:
    path = Path(settings.model_path)
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError(f"Invalid model artifact at: {path}")
    return artifact


def load_model():
    # Backwards-compatible convenience: return the fitted estimator
    return load_model_artifact()["model"]