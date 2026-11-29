"""
Enhancer module for ANPR Phase 3: License Plate Enhancement.
Implements Real-ESRGAN (SRGAN x4) and CLAHE enhancement validated in notebook v2.
"""

from pathlib import Path
from typing import Optional, Union
import urllib.request
import cv2
import numpy as np
import torch

from .config import DEVICE, REAL_ESRGAN_PATH, REAL_ESRGAN_URL, SCALE_FACTOR
from .models import RRDBNet


def clahe_bgr(img: np.ndarray, clip_limit: float = 3.0, grid_size: int = 4) -> np.ndarray:
    """Applies Contrast Limited Adaptive Histogram Equalization on BGR image."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size)).apply(g)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


class PlateEnhancer:
    """
    Super-resolution plate enhancer implementing Real-ESRGAN (SRGAN)
    and CLAHE preprocessing from anpr_phase3_lp_enhancement_SRGAN_v2.ipynb.
    """

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        auto_download: bool = True,
    ) -> None:
        self.device = device if device is not None else DEVICE
        self.weights_path = Path(weights_path) if weights_path else REAL_ESRGAN_PATH
        self.model: Optional[torch.nn.Module] = None

        # Check weights and load model
        if auto_download and not self.weights_path.exists():
            try:
                self.weights_path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(REAL_ESRGAN_URL, str(self.weights_path))
            except Exception:
                pass

        if self.weights_path.exists():
            try:
                # 1. Try loading via spandrel if installed
                from spandrel import ModelLoader
                self.model = ModelLoader().load_from_file(str(self.weights_path)).to(self.device).eval()
            except Exception:
                try:
                    # 2. Try loading via native RRDBNet PyTorch
                    net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32)
                    loadnet = torch.load(str(self.weights_path), map_location=self.device)
                    state_dict = loadnet.get("params_ema", loadnet.get("params", loadnet))
                    net.load_state_dict(state_dict, strict=True)
                    net.to(self.device).eval()
                    self.model = net
                except Exception:
                    self.model = None

    def enhance(self, plate_bgr: np.ndarray, method: str = "realesrgan") -> np.ndarray:
        """
        Enhances a cropped license plate image.

        Args:
            plate_bgr: Input BGR plate crop.
            method: 'realesrgan', 'clahe', or 'bicubic'.

        Returns:
            Enhanced BGR image (4x upscaled).
        """
        if plate_bgr is None or plate_bgr.size == 0:
            return plate_bgr

        h, w = plate_bgr.shape[:2]

        if method == "bicubic":
            return cv2.resize(plate_bgr, (w * SCALE_FACTOR, h * SCALE_FACTOR), interpolation=cv2.INTER_CUBIC)

        if method == "clahe":
            bic = cv2.resize(plate_bgr, (w * SCALE_FACTOR, h * SCALE_FACTOR), interpolation=cv2.INTER_CUBIC)
            return clahe_bgr(bic)

        # Method: Real-ESRGAN / SRGAN
        if self.model is not None:
            try:
                with torch.no_grad():
                    img_rgb = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)
                    x = (
                        torch.from_numpy(img_rgb)
                        .permute(2, 0, 1)
                        .float()
                        .div(255.0)
                        .unsqueeze(0)
                        .to(self.device)
                    )
                    y = self.model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                    out_bgr = cv2.cvtColor((y * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
                    return out_bgr
            except Exception:
                pass

        # Fallback if Real-ESRGAN weights not available: CLAHE + Bicubic
        bic = cv2.resize(plate_bgr, (w * SCALE_FACTOR, h * SCALE_FACTOR), interpolation=cv2.INTER_CUBIC)
        return clahe_bgr(bic)
