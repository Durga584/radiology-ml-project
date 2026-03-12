from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessConfig:
    image_size: tuple[int, int] = (128, 128)


DEFAULT_PREPROCESS_CONFIG = PreprocessConfig()


def decode_image_bytes(image_bytes: bytes) -> np.ndarray | None:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img


def preprocess_bgr_to_gray(img_bgr: np.ndarray, config: PreprocessConfig = DEFAULT_PREPROCESS_CONFIG) -> np.ndarray:
    img = cv2.resize(img_bgr, config.image_size)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray

