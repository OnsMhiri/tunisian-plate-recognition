"""
Configuration module for ANPR Phase 3: License Plate Enhancement (SRGAN / Real-ESRGAN).
Centralizes model paths, download URLs, and super-resolution parameters.
"""

from pathlib import Path
import torch

BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
MODELS_DIR: Path = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Pretrained Real-ESRGAN weights URL and local path
REAL_ESRGAN_URL: str = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
REAL_ESRGAN_PATH: Path = MODELS_DIR / "RealESRGAN_x4plus.pth"

# CRNN CTC OCR weights
CRNN_PATH: Path = MODELS_DIR / "crnn_ctc_best.pth"
CRNN_ROOT_PATH: Path = BASE_DIR / "crnn_ctc_best.pth"

# Scale factor for super-resolution (4x)
SCALE_FACTOR: int = 4

# Device configuration
DEVICE: str = "cuda:0" if torch.cuda.is_available() else "cpu"
