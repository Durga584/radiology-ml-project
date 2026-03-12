from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.model_loader import load_model_artifact
from backend.ml.preprocess import decode_image_bytes, preprocess_bgr_to_gray
from backend.ml.features import extract_hog_features
from backend.repository import init_db, insert_prediction, list_predictions
from backend.logger import log_message
from backend.schemas import PredictResponse, PredictionRow

app = FastAPI()

# Allow frontend (running from file:// or localhost) to call the API
allow_origins = ["*"] if settings.cors_allow_origins.strip() == "*" else [o.strip() for o in settings.cors_allow_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    artifact = load_model_artifact()
    model = artifact["model"]
    model_version = artifact.get("trained_at")
except FileNotFoundError:
    artifact = None
    model = None
    model_version = None

init_db()


@app.get("/")
def home():
    return {"message": "Radiology ML Backend Running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_version": model_version,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    try:
        if model is None:
            raise HTTPException(status_code=503, detail="Model artifact not found. Train/export a model first.")
        contents = await file.read()

        img = decode_image_bytes(contents)

        if img is None:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

        gray = preprocess_bgr_to_gray(img)
        features = extract_hog_features(gray)

        prediction = model.predict([features])[0]

        probability = float(model.predict_proba([features]).max())

        insert_prediction(file.filename, str(prediction), probability)
        log_message(f"File: {file.filename} Prediction: {prediction} Confidence: {probability}")

        return PredictResponse(
            filename=file.filename,
            prediction=prediction,
            confidence=probability,
            model_version=model_version,
        )
    except HTTPException:
        # Re-raise explicit HTTP errors
        raise
    except Exception as e:
        log_message(f"Error processing file {file.filename}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error while processing the image.")


@app.get("/predictions", response_model=list[PredictionRow])
def predictions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    return list_predictions(limit=limit, offset=offset)