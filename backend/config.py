from __future__ import annotations

import os


class Settings:
    def __init__(self) -> None:
        self.api_host = os.getenv("API_HOST", "127.0.0.1")
        self.api_port = int(os.getenv("API_PORT", "8000"))
        self.model_path = os.getenv("MODEL_PATH", "backend/model/model.joblib")
        self.sqlite_path = os.getenv("SQLITE_PATH", "predictions.db")
        self.cors_allow_origins = os.getenv("CORS_ALLOW_ORIGINS", "*")


settings = Settings()

