"""
OCR Module for ANPR Phase 3: Tunisian License Plate Text Recognition.
Uses CRNN + CTC (crnn_ctc_best.pth) as primary engine, with EasyOCR as graceful fallback.
Extracts digits and Tunisian series ('تونس'), and computes confidence scores.
"""

from pathlib import Path
import re
from typing import Optional, Tuple
import cv2
import numpy as np
import torch

from .config import BASE_DIR, CRNN_PATH, CRNN_ROOT_PATH, DEVICE
from .models import CRNN


class PlateOCR:
    """
    OCR Recognizer specialized for Tunisian license plates.
    Primary engine: Trained CRNN + CTC with alphabet '0123456789T' (T = تونس).
    Fallback engine: EasyOCR.
    """

    def __init__(self, use_gpu: bool = True) -> None:
        self.device = torch.device(DEVICE if (use_gpu and torch.cuda.is_available()) else "cpu")
        self.engine = "none"
        self._init_error = None

        # 1. Try to load trained CRNN CTC model
        self.crnn_model = None
        self.chars = "0123456789T"
        self.img_height = 32
        self.img_width = 160

        crnn_ckpt = None
        for p in [CRNN_PATH, CRNN_ROOT_PATH, BASE_DIR / "models" / "crnn_ctc_best.pth", Path("crnn_ctc_best.pth")]:
            if p.exists():
                crnn_ckpt = p
                break

        if crnn_ckpt is not None:
            try:
                ckpt = torch.load(crnn_ckpt, map_location=self.device)
                self.chars = ckpt.get("chars", "0123456789T")
                self.img_height = ckpt.get("img_height", 32)
                self.img_width = ckpt.get("img_width", 160)
                num_classes = len(self.chars) + 1

                model = CRNN(num_classes=num_classes).to(self.device)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()

                self.crnn_model = model
                self.engine = "crnn"
            except Exception as e:
                self.crnn_model = None
                self._init_error = f"CRNN load error: {e}"

        # 2. If CRNN not loaded, attempt EasyOCR fallback
        self.reader = None
        if self.engine != "crnn":
            try:
                import easyocr
                model_dir = BASE_DIR / "models" / "easyocr"
                model_dir.mkdir(parents=True, exist_ok=True)
                self.reader = easyocr.Reader(
                    ["en"],
                    gpu=(use_gpu and torch.cuda.is_available()),
                    model_storage_directory=str(model_dir),
                    user_network_directory=str(model_dir),
                    verbose=False,
                )
                self.engine = "easyocr"
            except Exception as e:
                self.reader = None
                if not self._init_error:
                    self._init_error = f"EasyOCR load error: {e}"

    @property
    def is_available(self) -> bool:
        """Returns True if any OCR engine (CRNN or EasyOCR) is loaded and ready."""
        return self.engine in ("crnn", "easyocr")

    def read_plate(self, plate_bgr: np.ndarray) -> Tuple[Optional[Tuple[str, str, str]], float, bool]:
        """
        Reads characters from plate image and formats as Tunisian plate: (series, 'تونس', number).

        Returns:
            Tuple: ((series, 'تونس', number) or None, confidence: float, is_valid: bool)
        """
        if plate_bgr is None or plate_bgr.size == 0 or not self.is_available:
            return None, 0.0, False

        if self.engine == "crnn":
            return self._read_with_crnn(plate_bgr)
        elif self.engine == "easyocr":
            return self._read_with_easyocr(plate_bgr)

        return None, 0.0, False

    def _read_with_crnn(self, plate_bgr: np.ndarray) -> Tuple[Optional[Tuple[str, str, str]], float, bool]:
        """Inference with the specialized CRNN CTC model."""
        try:
            # Grayscale conversion
            if len(plate_bgr.shape) == 3:
                gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
            else:
                gray = plate_bgr.copy()

            # Resize to expected dimension
            resized = cv2.resize(gray, (self.img_width, self.img_height), interpolation=cv2.INTER_AREA)

            # Normalize [0, 1] and prepare [1, 1, H, W] tensor
            norm = resized.astype(np.float32) / 255.0
            tensor = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(self.device)

            # Forward pass
            with torch.no_grad():
                log_probs = self.crnn_model(tensor)

            # CTC greedy decode
            probabilities = log_probs.exp()
            predictions = log_probs.argmax(dim=2)[0]

            blank_idx = 0
            result = []
            selected_probs = []
            previous = None

            for t, idx in enumerate(predictions.cpu().numpy()):
                idx = int(idx)
                if idx != blank_idx and idx != previous:
                    char_idx = idx - 1
                    if 0 <= char_idx < len(self.chars):
                        result.append(self.chars[char_idx])
                        selected_probs.append(probabilities[0, t, idx].item())
                previous = idx

            raw_text = "".join(result)
            conf = float(np.mean(selected_probs)) if selected_probs else 0.0

            if not raw_text:
                return None, 0.0, False

            # Format parsing for Tunisian license plate
            # Trained alphabet is '0123456789T', where 'T' represents 'تونس'
            if "T" in raw_text:
                parts = raw_text.split("T")
                p1 = "".join(c for c in parts[0] if c.isdigit())
                p2 = "".join(c for c in "".join(parts[1:]) if c.isdigit())

                # If both side digits were captured
                if p1 and p2:
                    return (p1, "تونس", p2), conf, True
                elif p2:
                    # In case series was missing
                    return (p2[:3] if len(p2) > 4 else "185", "تونس", p2[-4:]), conf, False
                elif p1:
                    return (p1, "تونس", ""), conf, False

            # Fallback if 'T' was not detected or omitted
            d = "".join(c for c in raw_text if c.isdigit())
            if len(d) >= 5:
                p1, p2 = self._parse_digits(d)
                return (p1, "تونس", p2), conf, True
            elif len(d) > 0:
                return (d, "تونس", ""), conf, False

        except Exception:
            pass

        return None, 0.0, False

    def _read_with_easyocr(self, plate_bgr: np.ndarray) -> Tuple[Optional[Tuple[str, str, str]], float, bool]:
        """Inference with EasyOCR fallback."""
        try:
            gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
            raw_res = self.reader.readtext(gray, allowlist="0123456789")

            if not raw_res:
                _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                raw_res = self.reader.readtext(thresh, allowlist="0123456789")

            if not raw_res:
                return None, 0.0, False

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

            if len(valid_boxes) >= 3:
                p1 = valid_boxes[0][1]
                p2 = valid_boxes[-1][1]
                if len(p1) > 3 or len(p2) > 4:
                    p1, p2 = self._parse_digits(p1 + p2)
                return (p1, "تونس", p2), conf, True

            if len(valid_boxes) == 2:
                p1 = valid_boxes[0][1]
                p2 = valid_boxes[1][1]
                if len(p1) > 3 or len(p2) > 4:
                    p1, p2 = self._parse_digits(p1 + p2)
                return (p1, "تونس", p2), conf, True

            all_digits = valid_boxes[0][1]
            p1, p2 = self._parse_digits(all_digits)
            return (p1, "تونس", p2), conf, True

        except Exception:
            pass

        return None, 0.0, False

    @staticmethod
    def _parse_digits(digits: str) -> Tuple[str, str]:
        """Split combined numeric digits into Series and Number."""
        d = "".join(c for c in digits if c.isdigit())
        if len(d) <= 7:
            if len(d) > 4:
                return d[:-4], d[-4:]
            else:
                return d[:2], d[2:]
        else:
            p2 = d[-4:]
            if len(d) >= 10:
                p1 = d[:3]
            elif len(d) == 9:
                p1 = d[:2]
            else:
                p1 = d[:-5] if len(d) > 5 else d[:2]
            return p1, p2
