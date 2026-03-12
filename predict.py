import joblib

from backend.ml.features import extract_hog_features
from preprocessing import preprocess_image

artifact = joblib.load("backend/model/model.joblib")
model = artifact["model"]

image_path = "test_image.jpeg"

image = preprocess_image(image_path)
features = extract_hog_features(image)

prediction = model.predict([features])[0]
confidence = float(model.predict_proba([features]).max())

print("Prediction:", prediction)
print("Confidence:", confidence)