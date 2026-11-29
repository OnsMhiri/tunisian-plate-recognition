"""
Detector module for ANPR Phase 2: License Plate Detection.
Detects and crops license plates located inside vehicle patches.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from .config import (
    BASE_DIR,
    DEVICE,
    PLATE_CONF_THRES,
    PLATE_CROP_PADDING,
    PLATE_IMAGE_SIZE,
    PLATE_MODEL_PATH,
)


class PlateDetector:
    """
    License Plate detector operating on cropped vehicle patches.
    Uses trained YOLO plate weights if available, with intelligent fallback.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf_thres: float = PLATE_CONF_THRES,
        image_size: int = PLATE_IMAGE_SIZE,
        device: Optional[str] = None,
    ) -> None:
        self.conf_thres = conf_thres
        self.image_size = image_size
        self.device = device if device is not None else DEVICE
        self.model = None

        # Search for available plate detection weights
        candidate_paths = [
            Path(model_path) if model_path else None,
            PLATE_MODEL_PATH,
            BASE_DIR / "models" / "best_lp_yolo.pt",
            BASE_DIR / "models" / "best.pt",
            BASE_DIR / "runs" / "lp_yolov8n" / "weights" / "best.pt",
            BASE_DIR / "best.pt",
        ]

        for p in candidate_paths:
            if p is not None and p.exists():
                try:
                    from ultralytics import YOLO
                    self.model = YOLO(str(p))
                    self.weights_path = str(p)
                    break
                except Exception:
                    continue

    def detect_plate(
        self,
        vehicle_img: np.ndarray,
        padding: float = PLATE_CROP_PADDING,
    ) -> Dict[str, Any]:
        """
        Locates and crops the license plate from a vehicle crop image using YOLO.

        Args:
            vehicle_img: BGR image of the vehicle.
            padding: Margin fraction to add around plate bounding box.

        Returns:
            Dictionary containing:
                - 'plate_img': Cropped BGR plate image (or None).
                - 'bbox': [x1, y1, x2, y2] within vehicle image.
                - 'confidence': Detection confidence score.
                - 'is_fallback': False.
        """
        if vehicle_img is None or vehicle_img.size == 0 or self.model is None:
            return {"plate_img": None, "bbox": None, "confidence": 0.0, "is_fallback": False}

        h, w = vehicle_img.shape[:2]

        try:
            results = self.model.predict(
                vehicle_img,
                conf=self.conf_thres,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
            )[0]

            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                scores = results.boxes.conf.cpu().numpy()

                best_idx = int(np.argmax(scores))
                best_score = float(scores[best_idx])
                b = boxes[best_idx]

                bx1, by1, bx2, by2 = int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3]))
                bw, bh = bx2 - bx1, by2 - by1

                if bw > 10 and bh > 6:
                    px, py = int(bw * padding), int(bh * padding)
                    x1 = max(0, bx1 - px)
                    y1 = max(0, by1 - py)
                    x2 = min(w, bx2 + px)
                    y2 = min(h, by2 + py)
                    crop = vehicle_img[y1:y2, x1:x2]

                    return {
                        "plate_img": crop,
                        "bbox": [x1, y1, x2, y2],
                        "confidence": best_score,
                        "is_fallback": False,
                    }
        except Exception:
            pass

        return {"plate_img": None, "bbox": None, "confidence": 0.0, "is_fallback": False}
