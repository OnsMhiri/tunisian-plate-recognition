"""
Configuration module for ANPR Phase 1: Vehicle Detection and Crop Enhancement.
Centralizes all global pipeline settings, thresholds, and class definitions
validated in the reference notebook (anpr_phase1_detection_clean.ipynb).
"""

from pathlib import Path
from typing import Dict, List, Tuple
import torch

# Base directory paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
CROPS_DIR: Path = OUTPUTS_DIR / "vehicle_crops"

# YOLOv8 Model Configuration
# Uses official pretrained YOLOv8s weights downloaded automatically by Ultralytics
MODEL_NAME: str = "yolov8s.pt"

# Optimal inference resolution validated in benchmark notebook (640x640 px)
IMAGE_SIZE: int = 640

# Minimum confidence threshold for YOLOv8 vehicle detection
CONF_THRES: float = 0.25

# COCO vehicle class IDs targeted for ANPR Phase 1:
# 2: car, 3: motorcycle, 5: bus, 7: truck
COCO_VEHICLE_CLASSES: List[int] = [2, 3, 5, 7]

# Human-readable labels for COCO vehicle classes
COCO_CLASS_NAMES: Dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Minimum vehicle dimensions (min_width, min_height) in pixels.
# Bounding boxes smaller than 40x40 px are discarded because license plates
# represent ~10% of vehicle width and are unreadable for OCR below this size.
MIN_VEHICLE_SIZE: Tuple[int, int] = (40, 40)

# Safety margin added around each detected vehicle crop (5% on each axis)
CROP_PADDING: float = 0.05

# Compute device selection (GPU if CUDA is available, otherwise CPU)
DEVICE: str = "cuda:0" if torch.cuda.is_available() else "cpu"
