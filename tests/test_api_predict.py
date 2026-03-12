import importlib
import os
from pathlib import Path

import cv2
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from backend.ml.features import extract_hog_features
from backend.ml.preprocess import preprocess_bgr_to_gray


def _write_dummy_artifact(path: Path) -> None:
    # Small model that supports predict_proba
    # Match the same feature dimensionality as the real pipeline (HOG on 128x128)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    feats = extract_hog_features(preprocess_bgr_to_gray(img))
    n_features = int(feats.size)

    X = np.random.RandomState(0).randn(40, n_features).astype(np.float32)
    y = np.array(["A"] * 20 + ["B"] * 20)
    base = LogisticRegression(max_iter=200)
    clf = CalibratedClassifierCV(base, cv=3)
    clf.fit(X, y)

    artifact = {
        "model": clf,
        "class_names": ["A", "B"],
        "preprocess": {"image_size": (128, 128)},
        "hog": {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2)},
        "trained_at": "test",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


@pytest.fixture()
def client(tmp_path: Path):
    model_path = tmp_path / "model.joblib"
    db_path = tmp_path / "predictions.db"
    _write_dummy_artifact(model_path)

    os.environ["MODEL_PATH"] = str(model_path)
    os.environ["SQLITE_PATH"] = str(db_path)
    os.environ["CORS_ALLOW_ORIGINS"] = "*"

    # Import after env vars so settings picks them up
    import backend.main as main  # noqa: F401

    importlib.reload(main)
    return TestClient(main.app)


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_and_persist(client: TestClient):
    # Create a valid PNG image in-memory
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok is True
    files = {"file": ("test.png", buf.tobytes(), "image/png")}

    r = client.post("/predict", files=files)
    assert r.status_code == 200
    data = r.json()
    assert "prediction" in data
    assert isinstance(data["confidence"], float)
    assert 0.0 <= data["confidence"] <= 1.0

    r2 = client.get("/predictions?limit=10&offset=0")
    assert r2.status_code == 200
    rows = r2.json()
    assert len(rows) >= 1
    assert rows[0]["filename"] == "test.png"

