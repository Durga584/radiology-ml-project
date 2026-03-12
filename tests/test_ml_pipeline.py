import numpy as np

from backend.ml.features import extract_hog_features
from backend.ml.preprocess import preprocess_bgr_to_gray


def test_preprocess_and_hog_output_shape_is_stable():
    # Deterministic synthetic image
    img_bgr = np.zeros((256, 256, 3), dtype=np.uint8)
    img_bgr[64:192, 64:192, :] = 255

    gray = preprocess_bgr_to_gray(img_bgr)
    feats = extract_hog_features(gray)

    assert feats.ndim == 1
    assert feats.size > 0

