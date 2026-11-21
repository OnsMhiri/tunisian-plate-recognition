"""
Enhancement module for ANPR Phase 1: Adaptive Vehicle Crop Preprocessing.
Implements the exact resolution-dependent enhancement strategy from
anpr_phase1_detection_clean.ipynb (Cell 19).
"""

from typing import Tuple
import cv2
import numpy as np


def enhance_vehicle_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Aiguillage adaptatif selon la résolution du véhicule :
    - < 80 px   : Agrandissement propre Lanczos x2 + débruitage bilatéral doux (pas de sharpening destructeur)
    - 80-160 px : Débruitage bilatéral + CLAHE doux adapté
    - > 160 px  : Contraste local standard

    Preserves the exact algorithm and parameters from anpr_phase1_detection_clean.ipynb.

    Args:
        crop_bgr: BGR vehicle crop image patch (NumPy array).

    Returns:
        Enhanced BGR image as a NumPy array.
    """
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return crop_bgr

    h, w = crop_bgr.shape[:2]
    max_dim = max(h, w)

    if max_dim < 80:
        # Petits crops (< 80 px) : Agrandissement propre Lanczos x2 + débruitage bilatéral doux
        upscaled = cv2.resize(crop_bgr, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
        return cv2.bilateralFilter(upscaled, d=5, sigmaColor=20, sigmaSpace=20)

    elif max_dim <= 160:
        # Crops moyens (80-160 px) : Débruitage bilatéral + CLAHE doux adapté + netteté contrôlée
        denoised = cv2.bilateralFilter(crop_bgr, d=5, sigmaColor=25, sigmaSpace=25)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        tile_x = max(2, min(4, w // 20))
        tile_y = max(2, min(4, h // 20))
        clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(tile_x, tile_y))
        l_enh = clahe.apply(l)
        enhanced = cv2.cvtColor(cv2.merge((l_enh, a, b)), cv2.COLOR_LAB2BGR)
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
        return cv2.addWeighted(enhanced, 1.15, blurred, -0.15, 0)

    else:
        # Grands crops (> 160 px) : Contraste local standard (CLAHE sur canal L)
        lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        l_enh = clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l_enh, a, b)), cv2.COLOR_LAB2BGR)


def get_enhancement_strategy(crop_bgr: np.ndarray) -> Tuple[str, str]:
    """
    Returns a human-readable description and badge label of the adaptive enhancement
    applied to the given crop based on its maximum dimension.

    Args:
        crop_bgr: BGR vehicle crop image.

    Returns:
        Tuple of (strategy_name, description).
    """
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return "Unknown", "Empty crop"

    h, w = crop_bgr.shape[:2]
    max_dim = max(h, w)

    if max_dim < 80:
        return (
            "Small (< 80px)",
            "Lanczos 2x Super-Resolution + Soft Bilateral Filter (prevents speckled noise)",
        )
    elif max_dim <= 160:
        return (
            "Medium (80-160px)",
            "Bilateral Denoising + Dynamic CLAHE (proportional tiles) + Unsharp Mask",
        )
    else:
        return (
            "Large (> 160px)",
            "Standard Local Contrast CLAHE (8x8 tiles, clip 1.5)",
        )
