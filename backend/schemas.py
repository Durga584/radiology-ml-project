from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class PredictResponse(BaseModel):
    filename: str
    prediction: Any
    confidence: float = Field(ge=0.0, le=1.0)
    model_version: str | None = None


class PredictionRow(BaseModel):
    id: int
    filename: str
    prediction: str
    confidence: float | None = None
    created_at: datetime | None = None

