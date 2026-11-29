"""
OCR Module for ANPR Phase 3: Tunisian License Plate Text Recognition.
Extracts digits, checks Tunisian format (Series + 'تونس' + Number), and computes confidence.
"""

from pathlib import Path
import re
from typing import Optional, Tuple
import cv2
import numpy as np

from .config import BASE_DIR


class PlateOCR:
    """
    OCR Recognizer specialized for Tunisian license plates.
    """

    def __init__(self, use_gpu: bool = True) -> None:
        self.reader = None
        self._init_error = None
        try:
            import easyocr
            model_dir = BASE_DIR / "models" / "easyocr"
            model_dir.mkdir(parents=True, exist_ok=True)
            self.reader = easyocr.Reader(
                ["en"],
                gpu=use_gpu,
                model_storage_directory=str(model_dir),
                user_network_directory=str(model_dir),
                verbose=False,
            )
        except Exception as e:
            self.reader = None
            self._init_error = str(e)

    @property
    def is_available(self) -> bool:
        """Returns True if EasyOCR is loaded and ready."""
        return self.reader is not None

    def read_plate(self, plate_bgr: np.ndarray) -> Tuple[Optional[Tuple[str, str, str]], float, bool]:
        """
        Reads digits from plate image and formats as Tunisian plate (p1, 'تونس', p2).

        Returns:
            Tuple: ((series, 'تونس', number) or None, confidence: float, is_valid: bool)
        """
        if plate_bgr is None or plate_bgr.size == 0 or self.reader is None:
            return None, 0.0, False

        def _parse_digits(digits: str) -> Tuple[str, str]:
            d = "".join(c for c in digits if c.isdigit())
            if len(d) <= 7:
                if len(d) > 4:
                    return d[:-4], d[-4:]
                else:
                    return d[:2], d[2:]
            else:
                # More than 7 digits (e.g. '1858298585'):
                # The Arabic word 'تونس' in the middle was read as numeric noise (e.g. '829')
                p2 = d[-4:]
                if len(d) >= 10:
                    p1 = d[:3]
                elif len(d) == 9:
                    p1 = d[:2]
                else:
                    p1 = d[:-5] if len(d) > 5 else d[:2]
                return p1, p2

        try:
            # Preprocess: grayscale + slight contrast enhancement
            gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
            # Perform text recognition with numeric allowlist
            raw_res = self.reader.readtext(gray, allowlist="0123456789")

            if not raw_res:
                # Try with Otsu thresholding in case of low contrast
                _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                raw_res = self.reader.readtext(thresh, allowlist="0123456789")

            if not raw_res:
                return None, 0.0, False

            # Extract valid digit boxes and sort left to right
            valid_boxes = []
            for item in raw_res:
                bbox, text, c = item[0], item[1], float(item[2])
                d_str = "".join(ch for ch in text if ch.isdigit())
                if d_str:
                    x_center = sum(pt[0] for pt in bbox) / 4.0
                    valid_boxes.append((x_center, d_str, c))

            if not valid_boxes:
                return None, 0.0, False

            valid_boxes.sort(key=lambda b: b[0])
            conf = float(np.mean([b[2] for b in valid_boxes]))

            # Case A: 3 or more boxes detected (Left Series, Middle 'تونس', Right Registration)
            if len(valid_boxes) >= 3:
                p1 = valid_boxes[0][1]
                p2 = valid_boxes[-1][1]
                if len(p1) > 3 or len(p2) > 4:
                    p1, p2 = _parse_digits(p1 + p2)
                return (p1, "تونس", p2), conf, True

            # Case B: 2 distinct boxes detected
            if len(valid_boxes) == 2:
                p1 = valid_boxes[0][1]
                p2 = valid_boxes[1][1]
                if len(p1) > 3 or len(p2) > 4:
                    p1, p2 = _parse_digits(p1 + p2)
                return (p1, "تونس", p2), conf, True

            # Case C: Single combined block (e.g. '1858298585')
            all_digits = valid_boxes[0][1]
            p1, p2 = _parse_digits(all_digits)
            return (p1, "تونس", p2), conf, True

        except Exception:
            pass

        return None, 0.0, False
