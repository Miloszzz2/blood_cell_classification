"""
Moduł feature_extraction.py
Ekstrakcja cech geometrycznych (Otsu), kolorystycznych (RGB/HSV) i teksturalnych (GLCM)
zgodna z tabelą cech w data/features/.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from tqdm import tqdm

from src.image_processing import load_image, segment_nucleus


def extract_color_features(image_rgb: np.ndarray) -> Dict[str, float]:
    """Ekstrahuje statystyki kolorystyczne RGB i HSV z obrazu komórki."""
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    return {
        "mean_R": float(np.mean(image_rgb[:, :, 0])),
        "mean_G": float(np.mean(image_rgb[:, :, 1])),
        "mean_B": float(np.mean(image_rgb[:, :, 2])),
        "std_R": float(np.std(image_rgb[:, :, 0])),
        "mean_H": float(np.mean(hsv[:, :, 0])),
        "mean_S": float(np.mean(hsv[:, :, 1])),
    }


def extract_morphological_features(binary_mask: np.ndarray) -> Dict[str, float]:
    """Ekstrahuje pole, obwód i okrągłość największego konturu jądra."""
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return {"area": 0.0, "perimeter": 0.0, "circularity": 0.0}

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    perimeter = float(cv2.arcLength(largest, True))
    circularity = (4.0 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": float(circularity),
    }


def extract_texture_features(image_rgb: np.ndarray) -> Dict[str, float]:
    """Ekstrahuje cechy tekstury GLCM (kontrast oraz jednorodność)."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256)
    return {
        "glcm_contrast": float(graycoprops(glcm, "contrast")[0, 0]),
        "glcm_homogeneity": float(graycoprops(glcm, "homogeneity")[0, 0]),
    }


def extract_all_features(
    image_path: Union[str, Path],
    label: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Wyznacza komplet 11 cech numerycznych dla pojedynczego obrazu leukocytu."""
    image_rgb = load_image(image_path)
    if image_rgb is None:
        return None

    _, mask = segment_nucleus(image_rgb)
    features: Dict[str, Any] = {}
    features.update(extract_morphological_features(mask))
    features.update(extract_color_features(image_rgb))
    features.update(extract_texture_features(image_rgb))

    if label is not None:
        features["label"] = label
    features["filepath"] = str(image_path)
    return features


def build_features_table(split_df: pd.DataFrame, desc: str = "Ekstrakcja cech") -> pd.DataFrame:
    """Przetwarza DataFrame ze ścieżkami (filepath, label) i zwraca tabelę cech."""
    rows = []
    for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=desc):
        feats = extract_all_features(row["filepath"], label=row["label"])
        if feats is not None:
            rows.append(feats)
    return pd.DataFrame(rows)
