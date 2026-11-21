"""
Cropping module for ANPR Phase 1: Vehicle Isolation.
Extracts detected vehicle regions with minimum-size filtering and safety padding,
preserving the exact logic from anpr_phase1_detection_clean.ipynb (Cell 9).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

from .config import CROP_PADDING, MIN_VEHICLE_SIZE


def crop_detected_vehicles(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    min_size: Tuple[int, int] = MIN_VEHICLE_SIZE,
    padding: float = CROP_PADDING,
    output_dir: Optional[Union[str, Path]] = None,
    sequence_name: str = "seq",
    frame_number: int = 0,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Extrait les véhicules détectés en filtrant les boîtes trop petites.

    Preserves the exact extraction logic from anpr_phase1_detection_clean.ipynb:
    - Filters out vehicle bounding boxes where width < min_w or height < min_h.
    - Applies proportional padding (default 5%) around the bounding box.
    - Clamps cropped coordinates within image boundaries.
    - Optionally saves cropped vehicle images to disk if output_dir is provided.

    Args:
        image: Source image as a NumPy array (H x W x C).
        detections: List of detection dictionaries with 'bbox', 'confidence', 'class_id'.
        min_size: (min_width, min_height) tuple in pixels (default: (40, 40)).
        padding: Safety margin percentage (default: 0.05).
        output_dir: Optional root directory to save vehicle crops.
        sequence_name: Sequence identifier for folder hierarchy (default: "seq").
        frame_number: Frame index for folder hierarchy (default: 0).

    Returns:
        Tuple of (crops_kept, filtered_count):
            - crops_kept: List of crop dictionaries containing metadata, bounding boxes,
                          crop dimensions, and the extracted image patch.
            - filtered_count: Number of candidate detections rejected due to small dimensions.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return [], 0

    h_img, w_img = image.shape[:2]
    min_w, min_h = min_size
    crops_kept: List[Dict[str, Any]] = []
    filtered_count: int = 0

    base_dir: Optional[Path] = None
    if output_dir is not None:
        base_dir = Path(output_dir) / sequence_name / f"frame_{frame_number:05d}"
        base_dir.mkdir(parents=True, exist_ok=True)

    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox"]
        box_w = x2 - x1
        box_h = y2 - y1

        # Filtre de taille minimale
        if box_w < min_w or box_h < min_h:
            filtered_count += 1
            continue

        # Marge de sécurité (padding 5%)
        pad_x = int(box_w * padding)
        pad_y = int(box_h * padding)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w_img, x2 + pad_x)
        cy2 = min(h_img, y2 + pad_y)

        crop = image[cy1:cy2, cx1:cx2].copy()
        crop_path: Optional[Path] = None
        if base_dir is not None:
            crop_filename = f"veh_{idx:03d}_conf{int(det['confidence'] * 100)}.jpg"
            crop_path = base_dir / crop_filename
            cv2.imwrite(str(crop_path), crop)

        crops_kept.append({
            "sequence": sequence_name,
            "frame_number": frame_number,
            "vehicle_index": idx,
            "bbox": [cx1, cy1, cx2, cy2],
            "original_bbox": [x1, y1, x2, y2],
            "confidence": det["confidence"],
            "class_id": det["class_id"],
            "class_name": det.get("class_name", f"class_{det['class_id']}"),
            "width": cx2 - cx1,
            "height": cy2 - cy1,
            "path": str(crop_path) if crop_path else None,
            "image": crop,
        })

    return crops_kept, filtered_count
