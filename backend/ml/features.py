from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from skimage.feature import hog


@dataclass(frozen=True)
class HogConfig:
    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (8, 8)
    cells_per_block: tuple[int, int] = (2, 2)


DEFAULT_HOG_CONFIG = HogConfig()


def extract_hog_features(gray_image: np.ndarray, config: HogConfig = DEFAULT_HOG_CONFIG) -> np.ndarray:
    features, _ = hog(
        gray_image,
        orientations=config.orientations,
        pixels_per_cell=config.pixels_per_cell,
        cells_per_block=config.cells_per_block,
        visualize=True,
    )
    return features


def hog_config_dict(config: HogConfig = DEFAULT_HOG_CONFIG) -> dict:
    return asdict(config)

