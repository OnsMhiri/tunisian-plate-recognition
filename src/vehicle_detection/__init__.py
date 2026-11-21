"""
Vehicle Detection and Enhancement Package (Phase 1).
Exposes the core configuration, detector, cropping, and enhancement APIs.
"""

from .config import (
    BASE_DIR,
    COCO_CLASS_NAMES,
    COCO_VEHICLE_CLASSES,
    CONF_THRES,
    CROP_PADDING,
    CROPS_DIR,
    DEVICE,
    IMAGE_SIZE,
    MIN_VEHICLE_SIZE,
    MODEL_NAME,
    OUTPUTS_DIR,
)
from .cropping import crop_detected_vehicles
from .detector import VehicleDetector
from .enhancement import enhance_vehicle_crop, get_enhancement_strategy

__all__ = [
    # Config
    "BASE_DIR",
    "OUTPUTS_DIR",
    "CROPS_DIR",
    "MODEL_NAME",
    "IMAGE_SIZE",
    "CONF_THRES",
    "COCO_VEHICLE_CLASSES",
    "COCO_CLASS_NAMES",
    "MIN_VEHICLE_SIZE",
    "CROP_PADDING",
    "DEVICE",
    # Detector
    "VehicleDetector",
    # Cropping
    "crop_detected_vehicles",
    # Enhancement
    "enhance_vehicle_crop",
    "get_enhancement_strategy",
]
