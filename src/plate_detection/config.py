"""
Configuration module for ANPR Phase 2: License Plate Detection.
Centralizes settings and thresholds for plate localization within vehicle crops.
"""

from pathlib import Path
from typing import Tuple
import torch

BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
PLATE_CROPS_DIR: Path = OUTPUTS_DIR / "plate_crops"

# Plate detection model weights (defaults to best.pt in models or runs if trained, fallback yolov8s.pt)
PLATE_MODEL_PATH: Path = BASE_DIR / "models" / "best_lp_yolo.pt"

# Minimum confidence threshold for plate detection
PLATE_CONF_THRES: float = 0.25

# Inference image size
PLATE_IMAGE_SIZE: int = 640

# Margin padding added around detected license plate (8% on each axis for comfortable width)
PLATE_CROP_PADDING: float = 0.08

# Compute device selection
DEVICE: str = "cuda:0" if torch.cuda.is_available() else "cpu"
