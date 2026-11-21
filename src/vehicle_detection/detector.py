"""
Detector module for ANPR Phase 1: Vehicle Detection.
Encapsulates YOLOv8s vehicle detection using Ultralytics with parameters
and classes matching anpr_phase1_detection_clean.ipynb.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
from ultralytics import YOLO

from .config import (
    COCO_CLASS_NAMES,
    COCO_VEHICLE_CLASSES,
    CONF_THRES,
    DEVICE,
    IMAGE_SIZE,
    MIN_VEHICLE_SIZE,
    MODEL_NAME,
)


class VehicleDetector:
    """
    Reusable vehicle detector powered by YOLOv8s.
    Filters detections strictly to COCO vehicle categories (car, motorcycle, bus, truck).
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        conf_thres: float = CONF_THRES,
        image_size: int = IMAGE_SIZE,
        classes: Optional[List[int]] = None,
        device: Optional[Union[str, int]] = None,
    ) -> None:
        """
        Initializes the YOLOv8 vehicle detector.

        Args:
            model_name: Name or path of the model weights (default 'yolov8s.pt').
                        Ultralytics automatically downloads pretrained weights if not present.
            conf_thres: Confidence threshold for predictions (default 0.25).
            image_size: Inference image resolution (default 640).
            classes: Targeted COCO class IDs (default [2, 3, 5, 7]).
            device: Compute device ('cuda:0', 0, or 'cpu').
        """
        self.model_name = model_name
        self.conf_thres = conf_thres
        self.image_size = image_size
        self.classes = classes if classes is not None else COCO_VEHICLE_CLASSES
        self.device = device if device is not None else DEVICE

        # Load pretrained YOLO model (downloads weights if missing)
        self.model = YOLO(self.model_name)

    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Runs vehicle detection on an input image.

        Args:
            image: Input image as a NumPy array (BGR or RGB).

        Returns:
            List of detection dictionaries, each containing:
                - 'bbox': [x1, y1, x2, y2] bounding box coordinates as integers.
                - 'confidence': Prediction confidence score (float).
                - 'class_id': Detected COCO class ID (int).
                - 'class_name': Human-readable vehicle class name (str).
                - 'tag': Vehicle tag e.g. 'V1', 'V2'.
            Returns an empty list if no vehicles are detected.
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return []

        # Predict using YOLOv8 with exact notebook parameters
        results = self.model.predict(
            image,
            classes=self.classes,
            conf=self.conf_thres,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )[0]

        detections: List[Dict[str, Any]] = []

        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            scores = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy().astype(int)

            for idx, (b, s, c) in enumerate(zip(boxes, scores, classes)):
                cls_id = int(c)
                cls_name = COCO_CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                detections.append({
                    "bbox": [int(round(v)) for v in b],
                    "confidence": float(s),
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "tag": f"V{idx + 1}",
                })

        return detections

    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        min_size: Tuple[int, int] = MIN_VEHICLE_SIZE,
        style: str = "purple",
    ) -> np.ndarray:
        """
        Visualizes detections on the image.

        Styles:
        - "purple": Modern sleek style matching ANPR UI dashboard:
          Purple (#7C3AED) bounding boxes with solid filled purple header badges (e.g. 'V1 car 0.94').
        - "classic": Replicates Cell 21 of the benchmark notebook:
          Green boxes (>= min_size) and red boxes (< min_size).

        Args:
            image: Original image (BGR).
            detections: List of detections from detect().
            min_size: Minimum (width, height) threshold.
            style: 'purple' or 'classic'.

        Returns:
            Annotated BGR image copy.
        """
        vis_img = image.copy()
        min_w, min_h = min_size
        h_img, w_img = vis_img.shape[:2]

        # Purple color in BGR (Hex #7C3AED -> RGB (124, 58, 237) -> BGR (237, 58, 124))
        PURPLE_BGR = (237, 58, 124)
        WHITE_BGR = (255, 255, 255)

        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            bw, bh = x2 - x1, y2 - y1
            score = det["confidence"]
            cls_name = det.get("class_name", "vehicle")
            tag = det.get("tag", f"V{idx + 1}")

            is_valid = (bw >= min_w and bh >= min_h)

            if style == "purple":
                box_color = PURPLE_BGR if is_valid else (0, 0, 220)
                # Draw bounding box
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), box_color, 2)

                # Draw solid label badge
                label_text = f"{tag} {cls_name} {score:.2f}"
                font_scale = 0.48
                thickness = 1
                (tw, th), baseline = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )

                badge_y1 = max(0, y1 - th - 8)
                badge_y2 = y1
                badge_x1 = x1
                badge_x2 = min(w_img, x1 + tw + 10)

                # Filled rectangle for label background
                cv2.rectangle(
                    vis_img,
                    (badge_x1, badge_y1),
                    (badge_x2, badge_y2),
                    box_color,
                    cv2.FILLED,
                )
                # Label text
                cv2.putText(
                    vis_img,
                    label_text,
                    (badge_x1 + 5, badge_y2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    WHITE_BGR,
                    thickness,
                    cv2.LINE_AA,
                )

            else:
                # Classic green/red style from notebook Cell 21
                if not is_valid:
                    cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 1)
                else:
                    cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        vis_img,
                        f"{score:.2f} ({bw}x{bh})",
                        (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 0),
                        1,
                    )

        return vis_img
