# Notebooks

## Phase 1 — Vehicle Detection

- `phase1_vehicule_detection/anpr_phase1_detection.ipynb`: Detects vehicles and crops them with YOLOv8s.

## Phase 2 — License Plate Detection

- `phase2_lp_detection/anpr_phase2_lp_detection.ipynb`: Prepares the dataset, trains YOLOv8n, and evaluates plate detection.
- `phase2_lp_detection/anpr_phase2_lp_detection_v2.ipynb`: Adds a second training dataset with duplicate and data-leak checks.

## Phase 3 — License Plate Enhancement

### AE

- `phase3_lp_enhancement/AE/anpr_phase3_lp_enhancement_RDCAE.ipynb`: Prepares crops and degraded-to-clean pairs for RDCAE training.
- `phase3_lp_enhancement/AE/anpr_phase3_lp_enhancement_RDCAE_v2.ipynb`: Another RDCAE training/experiment iteration.
- `phase3_lp_enhancement/AE/anpr_phase3_lp_enhancement_RDCAE_vs_NAFNet.ipynb`: Compares RDCAE and NAFNet enhancement.

### GAN

- `phase3_lp_enhancement/GAN/anpr_phase3_lp_enhancement_SRGAN_v1.ipynb`: Compares pretrained Real-ESRGAN with classical baselines using artificial degradation.
- `phase3_lp_enhancement/GAN/anpr_phase3_lp_enhancement_SRGAN_v2.ipynb`: Compares OCR readability on real crops enhanced by Real-ESRGAN and baselines.
- `phase3_lp_enhancement/GAN/anpr_phase3_lp_enhancement_SRGAN_RDCAE.ipynb`: Benchmarks classical methods, RDCAE, and Real-ESRGAN.

## Phase 4 — OCR

- `phase4_ocr/anpr_phase4_ocr.ipynb`: Trains a CRNN + CTC model to recognize license plate text.

## Standalone Notebook

- `real-esrgan-with-ocr-model.ipynb`: Enhances real plate crops with Real-ESRGAN and compares OCR results.

## Possible duplicates

- The Phase 2 `v2` notebook is an extended version of the original.
- The AE RDCAE and RDCAE v2 notebooks are highly similar experiment iterations.
- `real-esrgan-with-ocr-model.ipynb` and `phase3_lp_enhancement/GAN/anpr_phase3_lp_enhancement_SRGAN_v2.ipynb` have overlapping goals and similar content.
