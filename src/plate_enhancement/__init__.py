"""
Package initialization for ANPR Phase 3: License Plate Enhancement (SRGAN / Real-ESRGAN).
"""

from .config import REAL_ESRGAN_PATH, REAL_ESRGAN_URL, SCALE_FACTOR
from .enhancer import PlateEnhancer, clahe_bgr
from .ocr import PlateOCR

__all__ = [
    "PlateEnhancer",
    "PlateOCR",
    "clahe_bgr",
    "REAL_ESRGAN_PATH",
    "REAL_ESRGAN_URL",
    "SCALE_FACTOR",
]
