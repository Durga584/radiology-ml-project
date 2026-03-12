from backend.ml.features import extract_hog_features
from backend.ml.preprocess import preprocess_bgr_to_gray


def preprocess_image(img):
    return preprocess_bgr_to_gray(img)


def extract_features(image):
    return extract_hog_features(image)