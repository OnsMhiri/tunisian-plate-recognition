# Automatic Number Plate Recognition (ANPR) — Tunisian License Plates

## 1. Project Overview

This repository implements the complete end-to-end Automatic Number Plate Recognition (ANPR) system for Tunisian license plates:
1. **Phase 1 — Vehicle Detection & Adaptive Preprocessing**: Isolates vehicles using YOLOv8s and applies resolution-adapted contrast enhancement.
2. **Phase 2 — License Plate Detection**: Localizes license plates within vehicle patches using specialized YOLO detection with fallback heuristics.
3. **Phase 3 — Super-Resolution Enhancement & OCR**: Restores degraded plate crops using Deep Super-Resolution (Real-ESRGAN / SRGAN / RDCAE / NAFNet) and extracts registration numbers with EasyOCR adhering to the official Tunisian format `[Série] تونس [Numéro]` (e.g. `126 تونس 8991`).

---

## 2. Project Structure

```text
ANPR-Project/
│
├── notebooks/
│   ├── anpr_phase1_detection_clean.ipynb         # Phase 1: Reference YOLOv8s vehicle detection
│   ├── anpr_phase2_lp_detection.ipynb            # Phase 2: License plate detection
│   ├── anpr_phase3_lp_enhancement_SRGAN_v2.ipynb # Phase 3: Real-ESRGAN & SRGAN plate enhancement
│   ├── autoencoderplatesv3-1RDCAE.ipynb          # RDCAE Autoencoder (Medium degradation)
│   ├── autoencoderplatesv3-2RDCAE.ipynb          # RDCAE Autoencoder (Hard degradation)
│   └── autoencoderplatesv3-3RDCAEvsNAFNet.ipynb  # Benchmark: RDCAE vs Pretrained NAFNet SOTA
│
├── src/
│   ├── vehicle_detection/                        # Phase 1 Package
│   │   ├── config.py                             # YOLOv8s parameters & thresholds
│   │   ├── detector.py                           # VehicleDetector class
│   │   ├── cropping.py                           # crop_detected_vehicles
│   │   └── enhancement.py                        # Adaptive vehicle enhancement
│   │
│   ├── plate_detection/                          # Phase 2 Package
│   │   ├── config.py                             # Plate detector parameters
│   │   └── detector.py                           # PlateDetector class with smart cropping
│   │
│   └── plate_enhancement/                        # Phase 3 Package
│       ├── config.py                             # Real-ESRGAN & SRGAN config
│       ├── models.py                             # Pure PyTorch RRDBNet architecture
│       ├── enhancer.py                           # PlateEnhancer (Real-ESRGAN, CLAHE, Bicubic)
│       └── ocr.py                                # PlateOCR & Tunisian plate validation
│
├── app/
│   └── streamlit_app.py                          # Full-featured Streamlit ANPR dashboard
│
├── outputs/                                      # Export directory for batch crops & metrics
├── requirements.txt                              # Core Python dependencies
└── README.md                                     # Project documentation
```

---

## 3. Modular Architecture

### `src/vehicle_detection/config.py`
Centralizes all pipeline configurations without duplicate hardcoding:
- **`MODEL_NAME`**: `"yolov8s.pt"` (Official Ultralytics YOLOv8 small model).
- **`IMAGE_SIZE`**: `640` (Optimal benchmarked inference resolution).
- **`CONF_THRES`**: `0.25` (Confidence cutoff).
- **`COCO_VEHICLE_CLASSES`**: `[2, 3, 5, 7]` (Car, Motorcycle, Bus, Truck).
- **`MIN_VEHICLE_SIZE`**: `(40, 40)` px (Rejection threshold for vehicles too small for OCR).
- **`CROP_PADDING`**: `0.05` (5% safety margin on width and height).
- **`DEVICE`**: Automatically detects `"cuda:0"` if available, otherwise `"cpu"`.

### `src/vehicle_detection/detector.py`
Provides the `VehicleDetector` class:
- Loads the pretrained YOLOv8s model cleanly via `YOLO("yolov8s.pt")`.
- `detect(image)`: Returns structured detections containing `bbox` (`[x1, y1, x2, y2]`), `confidence`, `class_id`, and `class_name`. Handles empty frames safely.
- `draw_detections(image, detections)`: Produces the validation overlay with green boxes for exploitable vehicles ($\ge 40\times 40$ px) and red boxes for discarded vehicles ($< 40\times 40$ px), identical to Cell 21 of the reference notebook.

### `src/vehicle_detection/cropping.py`
Contains `crop_detected_vehicles()`:
- Filters out bounding boxes where $\text{width} < 40$ px or $\text{height} < 40$ px.
- Adds 5% margin padding (`pad_x = int(box_w * 0.05)`, `pad_y = int(box_h * 0.05)`).
- Clamps crop coordinates to image bounds.
- Returns rich metadata (`bbox`, `original_bbox`, `confidence`, `class_id`, dimensions) and the cropped array.

### `src/vehicle_detection/enhancement.py`
Contains the exact 3-tier adaptive enhancement function `enhance_vehicle_crop()`:
- **Small crops ($\max(\text{dim}) < 80$ px):** Lanczos $2\times$ interpolation upscale followed by soft bilateral filter (`d=5, sigmaColor=20, sigmaSpace=20`) to prevent speckled noise without aggressive sharpening.
- **Medium crops ($80 \le \max(\text{dim}) \le 160$ px):** Bilateral denoising (`d=5, sigmaColor=25, sigmaSpace=25`), dynamic CLAHE on the LAB lightness channel with adaptive grid size (`tile = max(2, min(4, dim // 20))`, `clipLimit=1.2`), and controlled unsharp masking.
- **Large crops ($\max(\text{dim}) > 160$ px):** Standard LAB CLAHE with $8\times 8$ grid and `clipLimit=1.5`.

---

## 4. Model Weights Management

- **No manual checkpoint storage:** Model weights (`yolov8s.pt`) are **not** committed to version control.
- **Automatic download:** Ultralytics automatically downloads the official weights from GitHub on the first execution and caches them locally (typically in `~/.cache/ultralytics` or the working directory).
- **`.gitignore` protection:** `.gitignore` includes `*.pt`, `outputs/`, and cache directories to guarantee that model weights and intermediate images are never pushed.

---

## 5. Streamlit Web Application

The interactive web dashboard (`app/streamlit_app.py`) provides:
- **Visual Design:** Light background with a purple primary color (`#7C3AED`) and clean card-based UI.
- **Efficient Caching:** Model loaded only once into memory using `@st.cache_resource`.
- **Pipeline Execution:** Upload a traffic scene, preview the full-scene detection overlay, and inspect each vehicle crop alongside its enhanced version.
- **Informative Metrics:** Displays total raw detections, exploitable crops kept, discarded small detections, and execution time in milliseconds.

---

## 6. Installation & Execution

### Option A: Using `uv` (Recommended)

1. Create a virtual environment:
   ```bash
   uv venv
   ```

2. Activate the virtual environment:
   - **Windows (PowerShell):**
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     source .venv/bin/activate
     ```

3. Install project dependencies:
   ```bash
   uv pip install -r requirements.txt
   ```

4. Launch the Streamlit dashboard:
   ```bash
   streamlit run app/streamlit_app.py
   ```

### Option B: Using Standard `pip`

```bash
python -m venv .venv
# Activate environment
.venv\Scripts\activate      # Windows
# or source .venv/bin/activate # Linux/macOS

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## 7. ANPR Modular Roadmap & Handoff

| Phase | Description | Status | Input | Output |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | **Vehicle Detection & Crop Enhancement** | **Completed** | Full traffic image | Cropped & enhanced vehicle patches |
| **Phase 2** | License Plate Localization | Next (Team Member) | Enhanced vehicle crop | Plate bounding box & crop |
| **Phase 3** | OCR Character Recognition | Next (Team Member) | Cropped license plate | Plate text string & confidence |

The outputs generated by Phase 1 (`crops_kept` dictionary containing both original and enhanced images along with bounding box coordinates) are formatted specifically to serve as direct inputs for Phase 2.
