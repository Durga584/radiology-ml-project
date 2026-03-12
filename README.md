## Radiology ML Project (ML + Backend Portfolio)

This project demonstrates an end-to-end **ML pipeline + production-style backend API** for radiology image classification (example classes: `NORMAL` vs `PNEUMONIA`).

### What’s included
- **Reproducible ML pipeline**: dataset → preprocessing → HOG features → calibrated classifier → metrics + saved artifact
- **FastAPI inference service**: `/predict` (multipart image upload), `/health`, `/predictions` (SQLite persistence)
- **SQLite database**: stores filename, prediction, confidence, and timestamp
- **Simple UI**: `frontend/index.html` that calls the API
- **Tests**: unit tests + API contract tests (`pytest`)
- **Docker deployment**: `Dockerfile` + `docker-compose.yml`

### Repository layout
- `backend/`: FastAPI service + model loading + SQLite repository
- `backend/ml/`: shared preprocessing + feature extraction used by both training and serving
- `ml/pipelines/train.py`: training + calibration + metrics export
- `frontend/index.html`: minimal browser UI
- `tests/`: pytest suite

### Quickstart (local)
Install deps:

```bash
python -m pip install -r requirements.txt
```

Train a model (expects folders like `dataset/train/NORMAL/*.jpg`, `dataset/train/PNEUMONIA/*.jpg`):

```bash
python -m ml.pipelines.train --dataset-dir dataset/train --output backend/model/model.joblib
```

Run the API:

```bash
uvicorn backend.main:app --reload
```

Open the UI:
- Open `frontend/index.html` in a browser
- Upload an image and click **Predict**

### API endpoints
- `GET /health`
- `POST /predict` (multipart form field name: `file`)
- `GET /predictions?limit=50&offset=0`

Example:

```bash
curl -F "file=@some_xray.png" http://127.0.0.1:8000/predict
```

### Run tests

```bash
python -m pytest -q
```

### Docker (optional)
Build + run:

```bash
docker compose up --build
```

Notes:
- `docker-compose.yml` mounts `./backend/model` so the container can load `backend/model/model.joblib`.
- It also mounts `./predictions.db` so predictions persist across restarts.

