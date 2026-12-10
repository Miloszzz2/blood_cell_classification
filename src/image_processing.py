"""
Moduł image_processing.py
Wczytywanie obrazów, konwersje przestrzeni barw oraz segmentacja jądra komórkowego
metodą progowania Otsu na kanale zielonym.
"""

from pathlib import Path
from typing import Optional, Tuple, Union
import cv2
import numpy as np


def load_image(
    image_path: Union[str, Path],
    target_size: Optional[Tuple[int, int]] = None,
) -> Optional[np.ndarray]:
    """Wczytuje obraz z dysku w przestrzeni RGB (opcjonalnie skaluje do target_size)."""
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        return None

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if target_size is not None:
        img_rgb = cv2.resize(img_rgb, target_size)
    return img_rgb


def segment_nucleus(
    image_rgb: np.ndarray,
    apply_morphology: bool = False,
) -> Tuple[float, np.ndarray]:
    """Tworzy binarną maskę jądra komórkowego za pomocą progowania Otsu na kanale zielonym.

    Zwraca krotkę (wyznaczony_próg, maska_binarna_0_255).
    """
    green_channel = image_rgb[:, :, 1]
    thresh_val, mask = cv2.threshold(
        green_channel, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    if apply_morphology:
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return float(thresh_val), mask
