"""
Package initialization for ANPR Phase 2: License Plate Detection.
"""

from .config import (
    PLATE_CONF_THRES,
    PLATE_CROP_PADDING,
    PLATE_IMAGE_SIZE,
    PLATE_MODEL_PATH,
)
from .detector import PlateDetector

__all__ = [
    "PlateDetector",
    "PLATE_CONF_THRES",
    "PLATE_CROP_PADDING",
    "PLATE_IMAGE_SIZE",
    "PLATE_MODEL_PATH",
]
