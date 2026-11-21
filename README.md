# Automatic Number Plate Recognition (ANPR) — Phase 1: Vehicle Detection & Crop Enhancement

## 1. Project Overview

This repository implements **Phase 1** of the Automatic Number Plate Recognition (ANPR) system: **Vehicle Detection & Adaptive Crop Enhancement**.

In a real-world ANPR pipeline, directly attempting to detect tiny license plates on high-resolution full scenes produces excessive false positives and suffers from resolution bottlenecks. Phase 1 isolates vehicles first, filters out unreadable distant vehicles, and applies resolution-adapted image enhancement to prepare the vehicle crops for downstream license plate localization (Phase 2) and character recognition (Phase 3).

All detection parameters, cropping geometry, and enhancement algorithms in this project are strictly preserved from the scientifically benchmarked reference notebook: [`notebooks/anpr_phase1_detection_clean.ipynb`](notebooks/anpr_phase1_detection_clean.ipynb).

---

## 2. Project Structure

```text
ANPR-Project/
│
├── notebooks/
│   └── anpr_phase1_detection_clean.ipynb   # Reference Jupyter notebook (unchanged)
│
├── src/
│   ├── __init__.py                         # Root package initialization
│   └── vehicle_detection/
│       ├── __init__.py                     # Clean package exports
│       ├── config.py                       # Centralized parameters & thresholds
│       ├── detector.py                     # VehicleDetector class (YOLOv8s)
│       ├── cropping.py                     # crop_detected_vehicles function
│       └── enhancement.py                  # Adaptive enhance_vehicle_crop function
│
├── app/
│   └── streamlit_app.py                    # Streamlit web dashboard (#7C3AED theme)
│
├── outputs/                                # Export directory for batch crops & metrics
├── .gitignore                              # Git exclusion rules (ignores *.pt weights)
├── requirements.txt                        # Core Python dependencies
└── README.md                               # Project documentation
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
