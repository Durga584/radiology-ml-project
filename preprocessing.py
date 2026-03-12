import cv2

from backend.ml.preprocess import preprocess_bgr_to_gray


def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at path: {image_path}")
    return preprocess_bgr_to_gray(img)