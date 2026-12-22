# 🚗 Tunisian License Plate Recognition System (ANPR Vision)

Complete end-to-end deep learning pipeline for automatic license plate recognition (ANPR) from Tunisian traffic images.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [System Architecture](#-system-architecture)
- [Features](#-features)
- [Performance](#-performance)
- [Pipeline & Model Specifications](#-pipeline--model-specifications)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Training](#-training)
- [Notebooks & Experiments](#-notebooks--experiments)
- [Limitations](#-limitations)
- [Future Work](#-future-work)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)

---

## 🎯 Overview

This project implements a modular **three-stage deep learning pipeline** tailored for Tunisian license plates:

1. **Stage 1 — Vehicle Detection & Adaptive Enhancement**: Detects vehicles (`car`, `motorcycle`, `bus`, `truck`) in traffic scenes using **YOLOv8s** and applies resolution-aware contrast enhancement.
2. **Stage 2 — License Plate Detection**: Localizes and crops license plates inside each detected vehicle patch using a custom-trained **YOLOv8** plate detector.
3. **Stage 3 — Super-Resolution & OCR Recognition**: Restores degraded or low-resolution plate crops using **Real-ESRGAN (4× RRDBNet)** / **CLAHE** and extracts the registration number using a trained **CRNN + CTC** model (with **EasyOCR** fallback), formatted to the official Tunisian standard: **`[Série] تونس [Numéro]`** (e.g., `185 تونس 8585`).

---

## 🏗️ System Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│                           INPUT IMAGE                                │
│                         (Traffic Scene)                              │
└──────────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌──────────────────────────────────────────────────────────────────────┐
│ STAGE 1: Vehicle Detection & Adaptive Enhancement                    │
│ • Model: YOLOv8s (COCO classes: car, motorcycle, bus, truck)         │
│ • Input Size: 640×640 | Conf Threshold: 0.25 | Min Size: 40×40 px    │
│ • Adaptive Crop Enhancement: 3-tier Lanczos / Bilateral / LAB CLAHE  │
└──────────────────────────────────────────────────────────────────────┘
                                 │
                    [Cropped Vehicle Patches (+5% pad)]
                                 │
                                 ▼
┌──────────────────────────────────────────────────────────────────────┐
│ STAGE 2: License Plate Detection                                     │
│ • Model: Custom YOLOv8 Plate Detector (best.pt / best_lp_yolo.pt)    │
│ • Input Size: 640×640 | Conf Threshold: 0.25 | Padding: +8%          │
└──────────────────────────────────────────────────────────────────────┘
                                 │
                       [Cropped Plate Images]
                                 │
                                 ▼
┌──────────────────────────────────────────────────────────────────────┐
│ STAGE 3: Super-Resolution Enhancement & OCR                          │
│ • Enhancement: Real-ESRGAN x4 (RRDBNet), Bicubic + CLAHE, Bicubic x4 │
│ • Primary OCR: Custom CRNN + CTC (160×32 gray, alphabet 0123456789T) │
│ • Fallback OCR: EasyOCR (craft_mlt_25k + english_g2)                 │
└──────────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌──────────────────────────────────────────────────────────────────────┐
│                   OUTPUT: "185 تونس 8585"                            │
│              (Official Tunisian Plate Format)                        │
└──────────────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

### Core Pipeline
- **Three-stage modular architecture** (`src/vehicle_detection`, `src/plate_detection`, `src/plate_enhancement`)
- **Tunisian Arabic plate support** — maps the CRNN `'T'` token directly to **"تونس"** and splits into `(Série, تونس, Numéro)`
- **Dual OCR engine** — trained PyTorch **CRNN + CTC** (`crnn_ctc_best.pth`) as primary engine with **EasyOCR** automatic fallback
- **4× Deep Super-Resolution** — **Real-ESRGAN (`RealESRGAN_x4plus.pth`)** via pure PyTorch `RRDBNet` / `spandrel`, alongside `Bicubic + CLAHE` and `Bicubic x4`
- **Adaptive 3-tier vehicle preprocessing** — automatically selects Lanczos upscaling, bilateral denoising, and LAB CLAHE grid sizes based on crop dimensions
- **GPU & CPU compatible** — automatic `cuda:0` detection with seamless CPU fallback

### Interactive Web Application (`app/streamlit_app.py`)
- **3-column ANPR Vision dashboard** — side-by-side layout displaying Input & Stepper, Stage 1 results, and Stages 2 + 3 results without excessive scrolling
- **Live pipeline stepper** — tracks completion of Vehicle Detection, Plate Detection, and SRGAN & OCR
- **Interactive Settings popover** — tune YOLO vehicle confidence, minimum vehicle size, crop padding, plate confidence, and super-resolution method in real time
- **Before/After toggles** — switch between Original and Enhanced views for both vehicles (Stage 1) and license plates (Stage 3)
- **Official Tunisian plate badge rendering** — dark plate preview showing `[Série] تونس [Numéro]` with confidence scores and validation status

### Research & Benchmarking Notebooks
- **Model comparisons** — PSNR & SSIM benchmarks comparing **SRGAN / Real-ESRGAN**, **RDCAE** (Residual Deep Convolutional Autoencoder), and **NAFNet**
- **End-to-end OCR evaluation** — benchmarking CRNN accuracy across Original, Bicubic, CLAHE, and Real-ESRGAN outputs

---

## 📊 Performance

### Vehicle Detection (Stage 1)
| Metric | Value |
| :--- | :--- |
| **Model** | `YOLOv8s` (Ultralytics Pretrained COCO) |
| **Target Classes** | `car` (2), `motorcycle` (3), `bus` (5), `truck` (7) |
| **Input Resolution** | `640 × 640` |
| **Minimum Exploitable Crop** | `40 × 40 px` (smaller boxes filtered out) |

### Plate Detection (Stage 2)
Evaluated on **142 Tunisian license plate test images** in `notebooks/anpr_phase2_lp_detection_v2.ipynb` (Tesla T4 GPU):

| Metric | Value |
| :--- | :--- |
| **Model** | `YOLOv8n` (`3,132,707` params, `8.6 GFLOPs`) |
| **mAP@50** | `99.9%` (`0.999`) |
| **mAP@50-95** | `74.2%` (`0.742`) |
| **Precision** | `100.0%` (`1.000`) |
| **Recall** | `97.1%` (`0.971`) |
| **Inference Speed** | `~4.6 ms` / image (`1.3 ms` pre + `4.6 ms` infer + `1.6 ms` post) |
| **Custom Test Eval (142 plates)** | `141 TP`, `6 FP`, `1 FN` (`95.9%` Precision, `99.3%` Recall) |

### Super-Resolution & Enhancement (Stage 3)
Measured on degraded Tunisian license plate test splits (`142` plates for RDCAE/NAFNet; `real-esrgan-with-ocr-model.ipynb` & `SRGAN_v1` for Real-ESRGAN):

| Method / Notebook | PSNR (dB) | SSIM | Notes |
| :--- | :--- | :--- | :--- |
| **Bicubic** (`SRGAN_v1`) | `19.90` | `0.728` | Baseline interpolation |
| **CLAHE** (`SRGAN_v1`) | `15.96` | `0.626` | Contrast-only enhancement |
| **Real-ESRGAN x4** (`SRGAN_v1` / `OCR notebook`) | `19.58` – `26.34` | `0.743` – `0.917` | Sharp edge & character restoration |
| **RDCAE** (`autoencoderplatesv3-1RDCAE`, Medium deg.) | `28.53` *(vs `26.29` degraded)* | `0.920` *(vs `0.879`)* | `5.83M` params |
| **RDCAE** (`autoencoderplatesv3-2RDCAE`, Hard deg.) | `22.11` *(vs `19.55` degraded)* | `0.806` *(vs `0.654`)* | PSNR improved on `81.7%` of plates |

### OCR Recognition (Stage 3)
Evaluated with **CRNN + CTC** (`crnn_ctc_best.pth`, alphabet `'0123456789T'`) in `notebooks/real-esrgan-with-ocr-model.ipynb`:

| Input Enhancement | CRNN Mean Confidence |
| :--- | :--- |
| **Original** | `0.703` |
| **Bicubic** | `0.704` |
| **CLAHE** | `0.733` |
| **Real-ESRGAN x4** | `0.733` *(improves readability on degraded plates)* |

---

## 📊 Pipeline & Model Specifications

### Stage 1: Vehicle Detection (`src/vehicle_detection`)
| Parameter | Value |
| :--- | :--- |
| **Model** | `yolov8s.pt` (Ultralytics YOLOv8 Small) |
| **Target Classes** | COCO `[2: car, 3: motorcycle, 5: bus, 7: truck]` |
| **Inference Size** | `640 × 640` |
| **Confidence Threshold** | `0.25` (configurable in UI) |
| **Min Exploitable Size** | `40 × 40 px` |
| **Crop Padding** | `5%` on each axis |

### Stage 2: Plate Detection (`src/plate_detection`)
| Parameter | Value |
| :--- | :--- |
| **Model** | Custom YOLOv8 (`best.pt` / `models/best_lp_yolo.pt`) |
| **Inference Size** | `640 × 640` |
| **Confidence Threshold** | `0.25` (configurable in UI) |
| **Crop Padding** | `8%` on each axis |

### Stage 3: Super-Resolution & OCR (`src/plate_enhancement`)
| Component | Details |
| :--- | :--- |
| **Super-Resolution** | `RealESRGAN_x4plus.pth` (`RRDBNet`, 4× scale) / `CLAHE` / `Bicubic` |
| **Primary OCR** | `CRNN` (VGG-style CNN + 2-layer BiLSTM + CTC Loss) |
| **CRNN Input** | `160 × 32` Grayscale, normalized `[0.0, 1.0]` |
| **CRNN Alphabet** | `'0123456789T'` (`T` → `تونس`, `blank_idx = 0`) |
| **Fallback OCR** | `EasyOCR` (`en` numeric allowlist + Otsu thresholding fallback) |

---

## 🚀 Installation

### Prerequisites
- Python **3.9 or higher**
- 8 GB RAM minimum (16 GB recommended)
- NVIDIA GPU with CUDA optional (runs on CPU automatically if unavailable)
- Windows, Linux, or macOS

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/tunisian-license-plate-recognition.git
cd tunisian-license-plate-recognition
```

### Step 2: Create Virtual Environment & Install Dependencies

Using `uv` (recommended) or standard `venv`:
```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

**Core dependencies (`requirements.txt`):**
- `torch>=2.0.0`, `torchvision>=0.15.0`
- `ultralytics>=8.0.0` (YOLOv8)
- `opencv-python>=4.8.0`, `Pillow>=9.5.0`
- `numpy<2.0.0,>=1.24.0` (pinned `<2.0.0` for EasyOCR/SciPy compatibility)
- `streamlit>=1.30.0` (Web Dashboard)
- `spandrel>=0.3.0` (Real-ESRGAN weight loading)
- `easyocr>=1.7.0` (Fallback OCR engine)

### Step 3: Model Weights
Ensure the pretrained/trained weights are placed in the following paths:
```text
├── yolov8s.pt                       # Stage 1 vehicle detector (auto-downloaded by Ultralytics if missing)
├── best.pt                          # Stage 2 plate detector weights
└── models/
    ├── crnn_ctc_best.pth            # Stage 3 trained CRNN CTC OCR model
    ├── RealESRGAN_x4plus.pth        # Stage 3 4× Super-Resolution weights (auto-downloaded if missing)
    └── easyocr/                     # EasyOCR fallback weights (craft_mlt_25k.pth, english_g2.pth)
```

---

## ⚡ Quick Start

### Run the Streamlit Web Application
```bash
streamlit run app/streamlit_app.py
```
Then open your browser at: **http://localhost:8501**

### Using the Dashboard
1. **Upload Image**: Drag and drop or browse a traffic scene (`.jpg`, `.jpeg`, `.png`).
2. **Configure Settings** *(optional)*: Click **Settings** in the top-right bar to adjust YOLO confidence thresholds, minimum vehicle size, padding, or the super-resolution method (`Real-ESRGAN (SRGAN x4)`, `Bicubic + CLAHE`, or `Bicubic x4`).
3. **Start Recognition**: Click **▶ Start Recognition** to run all 3 stages.
4. **Inspect Results**:
   - **Stage 1 (Center)**: Annotated scene + detected vehicle cards (toggle between `Original` and `Enhanced`).
   - **Stage 2 (Top Right)**: Vehicle thumbnail paired with its cropped license plate and detection confidence.
   - **Stage 3 (Bottom Right)**: Enhanced plate crop + formatted Tunisian plate badge (`[Série] تونس [Numéro]`) + OCR confidence.


---

## 📁 Project Structure

```text
computerVision/
├── app/
│   └── streamlit_app.py                            # 3-column ANPR Vision Streamlit dashboard
│
├── src/
│   ├── vehicle_detection/                          # Phase 1: Vehicle Detection & Crop Enhancement
│   │   ├── config.py                               # YOLOv8s settings, COCO classes, thresholds
│   │   ├── detector.py                             # VehicleDetector class & bounding box overlays
│   │   ├── cropping.py                             # Size filtering & padded vehicle cropping
│   │   └── enhancement.py                          # 3-tier adaptive crop enhancement
│   │
│   ├── plate_detection/                            # Phase 2: License Plate Localization
│   │   ├── config.py                               # Plate YOLO thresholds & padding
│   │   └── detector.py                             # PlateDetector class
│   │
│   └── plate_enhancement/                          # Phase 3: Super-Resolution & OCR
│       ├── config.py                               # Real-ESRGAN & CRNN checkpoint paths
│       ├── models.py                               # Pure PyTorch RRDBNet & CRNN architectures
│       ├── enhancer.py                             # PlateEnhancer (Real-ESRGAN, CLAHE, Bicubic)
│       └── ocr.py                                  # PlateOCR (CRNN + CTC primary, EasyOCR fallback)
│
├── notebooks/                                      # Training & Benchmarking Notebooks
│   ├── anpr_phase1_detection.ipynb
│   ├── anpr_phase2_lp_detection_v2.ipynb
│   ├── anpr_phase3_lp_enhancement_SRGAN_v1.ipynb
│   ├── anpr_phase3_lp_enhancement_SRGAN_v2.ipynb
│   └── real-esrgan-with-ocr-model.ipynb
│
├── models/                                         # Saved model weights (CRNN, Real-ESRGAN, EasyOCR)
├── outputs/                                        # Generated crops & intermediate outputs
├── best.pt                                         # Trained Stage 2 plate detection weights
├── yolov8s.pt                                      # Stage 1 YOLOv8s weights
├── crnn_ctc_best.pth                               # Stage 3 CRNN CTC weights
├── demo.mp4                                        # Sample traffic video
├── requirements.txt                                # Python dependencies
└── README.md                                       # Project documentation
```

---

## 🏋️ Training

### 1. Vehicle Detection Training (Stage 1)
Stage 1 uses the **official pretrained `YOLOv8s` weights** (`yolov8s.pt`) on the COCO dataset without custom retraining, filtered to vehicle classes `[2: car, 3: motorcycle, 5: bus, 7: truck]` in `src/vehicle_detection/config.py`.
- **Reference Notebook**: `notebooks/anpr_phase1_detection.ipynb`
- **Resolution / Threshold**: `imgsz=640`, `conf=0.25`, `min_size=(40, 40)`, `padding=5%`

### 2. Plate Detection Training (Stage 2)
Trained on a custom Tunisian license plate dataset (`train` / `val` / `test` split of `142` test images) using Ultralytics `YOLOv8n`:
- **Notebook**: `notebooks/anpr_phase2_lp_detection_v2.ipynb`
- **Configuration**: `model="yolov8n.pt"`, `epochs=100`, `imgsz=640`, `batch=16`, `device=0` (Tesla T4)
- **Output**: `best.pt` (copied to repo root / `models/best_lp_yolo.pt`)

### 3. Super-Resolution & OCR Training (Stage 3)
- **Real-ESRGAN (`RealESRGAN_x4plus.pth`)**: Uses pretrained 4× RRDBNet weights (`67.0 MB`) for zero-shot super-resolution.
- **RDCAE Autoencoder** (`notebooks/autoencoderplatesv3-1RDCAE.ipynb`, `2RDCAE.ipynb`): `5,834,627` parameters, input `64 × 232`, trained for `40` epochs (`batch=16`).
- **NAFNet Fine-Tuning** (`notebooks/autoencoderplatesv3-3RDCAEvsNAFNet.ipynb`): Pretrained `NAFNet-GoPro-width32` (`16.78M` trainable params), fine-tuned for `25` epochs.
- **CRNN + CTC OCR** (`crnn_ctc_best.pth`, evaluated in `notebooks/real-esrgan-with-ocr-model.ipynb`): VGG-style CNN + 2-layer BiLSTM (`hidden_size=128`), `160 × 32` grayscale input, alphabet `'0123456789T'` (`12` classes including CTC blank).

---

## 📓 Notebooks & Experiments

| Notebook | Purpose |
| :--- | :--- |
| `anpr_phase1_detection.ipynb` | Phase 1 vehicle detection benchmarks & 3-tier adaptive enhancement |
| `anpr_phase2_lp_detection*.ipynb` | Phase 2 YOLOv8 license plate detection training & validation |
| `anpr_phase3_lp_enhancement_SRGAN_v1.ipynb` / `v2.ipynb` | Real-ESRGAN / SRGAN super-resolution experiments for license plates |
| `autoencoderplatesv3-1RDCAE.ipynb` / `2RDCAE.ipynb` | Residual Deep Convolutional Autoencoder (RDCAE) for medium & hard degradations |
| `autoencoderplatesv3-3RDCAEvsNAFNet.ipynb` | PSNR & SSIM benchmark comparing RDCAE vs. NAFNet |
| `anpr_phase3_lp_enhancement_SRGAN_RDCAE.ipynb` | Combined PSNR & SSIM comparison of SRGAN vs. RDCAE |
| `real-esrgan-with-ocr-model.ipynb` | End-to-end CRNN CTC evaluation across Original, Bicubic, CLAHE, and Real-ESRGAN |

---

## ⚠️ Limitations

- **Small / Distant Vehicles**: Bounding boxes smaller than `40 × 40 px` are intentionally discarded in Stage 1 because license plates become too low-resolution for reliable OCR.
- **Severe Motion Blur & Extreme Angles**: Fast-moving vehicles or oblique plate angles can still cause missing or merged digits even after 4× super-resolution.
- **Single-Image Dashboard**: The current Streamlit interface processes one uploaded traffic image at a time (video stream tracking is not yet wired into the UI).
- **Special Plate Formats**: The CRNN alphabet (`'0123456789T'`) is specialized for standard Tunisian `[Série] تونس [Numéro]` plates; non-standard or two-line plates may require post-processing adjustments.


---


## Authors

**Emna Mnejja**  
Data Engineering student, Faculty of Sciences of Sfax

[GitHub](https://github.com/EmnaMnejja6) · [LinkedIn](https://www.linkedin.com/in/emna-mnejja/)

**Ons Mhiri**  
Data Engineering student, Faculty of Sciences of Sfax

[GitHub](https://github.com/OnsMhiri) · [LinkedIn](https://www.linkedin.com/in/ons-mhiri/)