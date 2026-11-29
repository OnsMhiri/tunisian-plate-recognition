"""
ANPR Vision - Tunisian license plate recognition (Streamlit)

Complete 3-Stage End-to-End Pipeline:
  - Stage 1  Vehicle Detection  (YOLOv8s) - Original/Enhanced toggle,
             annotated scene, "N vehicles detected", crop cards with confidence + size
  - Stage 2  Plate Detection    (Phase 2 YOLO Plate Detector) - Vehicle patch | Plate crop | Confidence
  - Stage 3  Plate Enhancement (Phase 3 Real-ESRGAN / SRGAN & EasyOCR) - Enhanced plate | Plate text | Validity

Layout: 3 columns, everything visible in ONE view (no page scroll, no inner scroll)
  [ Upload + steps ] [ Stage 1 ] [ Stage 2 + Stage 3 ]
"""

import base64
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Phase 1: Vehicle Detection
from src.vehicle_detection.config import (
    CONF_THRES,
    CROP_PADDING,
    DEVICE,
    IMAGE_SIZE,
    MIN_VEHICLE_SIZE,
    MODEL_NAME,
)
from src.vehicle_detection.cropping import crop_detected_vehicles
from src.vehicle_detection.detector import VehicleDetector
from src.vehicle_detection.enhancement import enhance_vehicle_crop

# Phase 2: Plate Detection
from src.plate_detection import (
    PLATE_CONF_THRES,
    PLATE_CROP_PADDING,
    PLATE_IMAGE_SIZE,
    PlateDetector,
)

# Phase 3: Plate Enhancement & OCR
from src.plate_enhancement import PlateEnhancer, PlateOCR

st.set_page_config(
    page_title="ANPR Vision — Tunisian License Plate Recognition",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# CSS Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Amiri:wght@700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: #111827; }
.stApp { background: #FAFAFC; }
header[data-testid="stHeader"] { display:none; }

/* ---------- Fixed top bar ---------- */
.st-key-anpr_header {
  position:fixed; top:0; left:0; right:0; width:100%; z-index:1000;
  background:rgba(255,255,255,.96); backdrop-filter:blur(8px);
  border-bottom:1px solid #E5E7EB;
  padding:10px 1.2rem;
}
.st-key-anpr_header [data-testid="stHorizontalBlock"] { flex-wrap:nowrap !important; align-items:center; gap:.5rem; }
.st-key-anpr_header [data-testid="stColumn"] { min-width:0 !important; }
.brand { display:flex; align-items:center; gap:14px; }
.brand-icon { width:46px; height:46px; border-radius:50%; background:#7C3AED; color:#fff;
  display:flex; align-items:center; justify-content:center; flex-shrink:0; }
.brand-icon svg { width:24px; height:24px; }
.brand-title { font-size:1.1rem; font-weight:700; margin:0; line-height:1.2; color:#111827; }
.brand-sub { font-size:.88rem; color:#6B7280; margin:0; }
.status-badge { display:inline-flex; align-items:center; gap:10px; font-size:.95rem; color:#6B7280; white-space:nowrap; }
.status-dot { width:11px; height:11px; border-radius:50%; background:#9CA3AF; }
.status-badge.ok .status-dot { background:#10B981; }
.st-key-anpr_header button[data-testid="stPopoverButton"],
.st-key-anpr_header [data-testid="stPopover"] > button {
  background:#fff !important; color:#111827 !important; border:1px solid #E5E7EB !important;
  border-radius:12px !important; padding:8px 18px !important; font-weight:500 !important;
  box-shadow:0 1px 2px rgba(0,0,0,.06) !important; width:auto !important; }
@media (max-width:640px){ .brand-sub{display:none;} .status-badge span.t{display:none;} }

/* ---------- Cards, buttons, uploader ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background:#fff; border:1px solid #E5E7EB !important; border-radius:18px !important;
  box-shadow:0 1px 3px rgba(0,0,0,.04); }
.card-title { font-size:1.1rem; font-weight:700; margin-bottom:6px; }
.card-sub { font-size:.88rem; color:#6B7280; margin-bottom:8px; }

section[data-testid="stFileUploaderDropzone"], div[data-testid="stFileUploaderDropzone"] {
  border:2px dashed #D8B4FE; background:#FBF7FF; border-radius:14px; padding:14px; }
div[data-testid="stFileUploaderDropzone"] button {
  border-radius:10px; border:1px solid #7C3AED; color:#7C3AED; background:#fff; }

div.stButton > button[kind="primary"], div.stButton > button {
  background:linear-gradient(135deg,#A855F7,#7C3AED) !important; color:#fff !important; border:none !important;
  border-radius:12px !important; padding:12px 28px !important; font-weight:600 !important; font-size:1.02rem !important;
  box-shadow:0 4px 14px rgba(124,58,237,.28) !important; width:100%; }
div.stButton > button:hover { background:linear-gradient(135deg,#9333EA,#6D28D9) !important; }

/* ---------- Badges & steps ---------- */
.badge { display:inline-flex; align-items:center; gap:4px; padding:3px 12px; border-radius:9999px;
  font-size:.75rem; font-weight:600; background:#DEF7EC; color:#03543F; border:1px solid #BCF0DA; white-space:nowrap; }
.badge.pending { background:#F3F4F6; color:#4B5563; border-color:#E5E7EB; }

.stepper-card { background:#fff; border:1px solid #E5E7EB; border-radius:16px; padding:8px 16px;
  margin:10px 0 6px; box-shadow:0 1px 3px rgba(0,0,0,.04); }
.step-row { display:flex; align-items:center; gap:12px; padding:7px 0; }
.step-circle { width:38px; height:38px; border-radius:50%; background:#7C3AED; color:#fff; font-size:1rem;
  display:flex; align-items:center; justify-content:center; flex-shrink:0;
  box-shadow:0 4px 10px rgba(124,58,237,.25); }
.step-circle.pending { background:#E5E7EB; color:#9CA3AF; box-shadow:none; }
.step-title { font-size:.9rem; font-weight:700; flex:1; }

/* ---------- Hero (left column) ---------- */
.hero-title { font-size:1.45rem; font-weight:800; letter-spacing:-.03em; margin:2px 0 4px; }
.hero-desc { font-size:.85rem; color:#4B5563; margin-bottom:10px; line-height:1.4; }

/* ---------- Stage cards ---------- */
.stage-head { display:flex; justify-content:space-between; align-items:flex-start; }
.stage-tag { font-size:.72rem; font-weight:800; letter-spacing:.06em; text-transform:uppercase; color:#7C3AED; }
.stage-name { font-size:1.1rem; font-weight:700; margin:0; }
.muted { color:#6B7280; font-size:.85rem; }
.placeholder { background:#F3F4F6; border-radius:12px; color:#6B7280; text-align:center; padding:12vh 0; }

.scene-img { width:100%; max-height:34vh; object-fit:contain; background:#F3F4F6;
  border-radius:12px; border:1px solid #E5E7EB; display:block; }
.count-line { font-size:1rem; margin:8px 0; }
.count-line b { font-size:1.2rem; }

.grid { display:grid; gap:10px; }
.grid-4 { grid-template-columns:repeat(auto-fill, minmax(120px, 1fr)); }
.grid-2 { grid-template-columns:1fr; gap:8px; }

.vcard { border:1px solid #E5E7EB; border-radius:12px; overflow:hidden; background:#fff; }
.vcard img { width:100%; height:70px; object-fit:cover; display:block; background:#E5E7EB; }
.vmeta { padding:6px 8px; font-size:.74rem; color:#374151; }
.vmeta .tag { font-weight:700; font-size:.85rem; }
.vmeta .row { display:flex; justify-content:space-between; margin-top:3px; color:#6B7280; }
.vmeta .row b { color:#111827; }
.low { color:#B45309 !important; }

.pcard { border:1px solid #E5E7EB; background:#F9FAFB; border-radius:14px; padding:8px 12px; display:flex;
  align-items:center; justify-content:space-between; gap:10px; box-shadow:0 1px 3px rgba(0,0,0,.04); }
.pcard img.veh { width:90px; height:60px; object-fit:cover; border-radius:8px; border:1px solid #E5E7EB; }
.pcard img.plt { height:44px; width:auto; max-width:180px; object-fit:contain; border-radius:6px;
  border:1.5px solid #D1D5DB; background:#0B0F19; padding:3px; display:block; margin-left:auto; }
.noplate { color:#9CA3AF; font-size:.85rem; }

.ocr-row { border:1px solid #E5E7EB; background:#FAFAFC; border-radius:12px; padding:8px 12px; display:flex;
  align-items:center; justify-content:space-between; gap:8px; margin-bottom:6px; flex-wrap:wrap; }
.ocr-left { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.ocr-left img { height:40px; width:auto; max-width:150px; object-fit:contain; border-radius:6px;
  border:1.5px solid #D1D5DB; background:#0B0F19; padding:2px; display:block; }

.tn-plate { background:#0A0A0A; color:#fff; border:2px solid #374151; border-radius:8px; padding:4px 12px;
  font-weight:800; font-size:1.05rem; letter-spacing:2px; display:inline-flex; align-items:center; gap:8px;
  box-shadow:0 2px 6px rgba(0,0,0,.25); }
.tn-plate .ar { font-family:'Amiri',serif; font-size:1.15rem; font-weight:700; letter-spacing:0; }

/* ---------- Layout 3 colonnes : TOUT sur un seul écran, aucun scroll ---------- */
.block-container, [data-testid="stMainBlockContainer"] {
  max-width:100% !important; width:100% !important;
  padding-top:4.6rem !important; padding-bottom:.6rem !important;
  padding-left:1rem !important; padding-right:1rem !important;
}
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { height:100vh; overflow:hidden !important; }
[data-testid="stMainBlockContainer"] { height:100vh; overflow:hidden !important; }
.st-key-col_left, .st-key-col_mid, .st-key-col_right {
  height:calc(100vh - 5.3rem); overflow:hidden !important; gap:.5rem !important; }
.st-key-col_left [data-testid="stVerticalBlock"], .st-key-col_mid [data-testid="stVerticalBlock"],
.st-key-col_right [data-testid="stVerticalBlock"] { gap:.45rem !important; }
.st-key-col_right > [data-testid="stElementContainer"], .st-key-col_mid > [data-testid="stElementContainer"] { min-height:0; }

/* compact widgets */
div[data-testid="stRadio"] label p { font-size:.8rem !important; }
div[data-testid="stRadio"] { margin:-4px 0 0; }
div[data-testid="stFileUploaderDropzone"] { padding:8px 10px !important; }
div[data-testid="stFileUploaderDropzoneInstructions"] small { display:none; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:14px !important; }
div[data-testid="stVerticalBlockBorderWrapper"] > div { padding:.55rem .75rem !important; }
div.stButton > button { padding:8px 18px !important; font-size:.95rem !important; }

/* compact stage content (sizes in vh so everything fits whatever the screen) */
.hero-title { font-size:1.25rem; }
.hero-desc { font-size:.8rem; margin-bottom:4px; }
.stepper-card { padding:2px 12px; margin:0; }
.step-row { padding:4px 0; gap:10px; }
.step-circle { width:30px; height:30px; font-size:.85rem; }
.placeholder { padding:6vh 0; }
.scene-img { max-height:32vh; }
.count-line { margin:4px 0; font-size:.9rem; } .count-line b { font-size:1.05rem; }
.grid-4 { grid-template-columns:repeat(auto-fill, minmax(105px, 1fr)); gap:8px; max-height:24vh; overflow:hidden; }
.vcard img { height:9vh; min-height:48px; }
.vmeta { padding:4px 6px; font-size:.7rem; }
.pcard { padding:5px 10px; }
.pcard img.veh { width:72px; height:6.2vh; min-height:40px; }
.pcard img.plt { height:5vh; min-height:32px; }
.ocr-row { padding:5px 10px; margin-bottom:4px; flex-wrap:nowrap; }
.ocr-left img { height:4.6vh; min-height:30px; }
.more { font-size:.75rem; color:#6B7280; text-align:center; padding:2px 0; }
.stage-name { font-size:1rem; }

/* ---------- Largeurs des colonnes : 320px | 60% | 40% du reste ---------- */
@media (min-width:1000px){
  [data-testid="stHorizontalBlock"]:has(.st-key-col_left) > [data-testid="stColumn"]:nth-child(1) {
    flex:0 0 320px !important; width:320px !important; min-width:320px !important; max-width:320px !important;
  }
  [data-testid="stHorizontalBlock"]:has(.st-key-col_left) > [data-testid="stColumn"]:nth-child(2) {
    flex:6 1 0 !important; width:auto !important; min-width:0 !important;
  }
  [data-testid="stHorizontalBlock"]:has(.st-key-col_left) > [data-testid="stColumn"]:nth-child(3) {
    flex:4 1 0 !important; width:auto !important; min-width:0 !important;
  }
}


/* ---------- Carte de gauche (comme la capture) ---------- */
.hero-title { font-size:1.5rem !important; line-height:1.45; margin:0 0 4px !important; }
.hero-desc { font-size:.85rem !important; color:#6B7280; margin-bottom:10px !important; }
.step-circle { background:#7C3AED !important; color:#fff !important; }
.badge.pending { background:#F1F5F9; color:#64748B; border-color:#F1F5F9; }
.stepper-card { padding:6px 16px !important; border-radius:14px; }
.step-row { padding:9px 0 !important; }
.step-circle { width:34px !important; height:34px !important; }

/* uploader = une seule boite pointillée "Upload a traffic image" */
div[data-testid="stFileUploaderDropzone"] { padding:12px 14px !important; align-items:center; gap:10px; background:#fff !important; }
div[data-testid="stFileUploaderDropzone"] > svg,
div[data-testid="stFileUploaderDropzoneInstructions"] > svg,
div[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] svg { display:none !important; }
div[data-testid="stFileUploaderDropzoneInstructions"] > div { display:flex; align-items:center; gap:12px; }
div[data-testid="stFileUploaderDropzoneInstructions"] > div > span { font-size:0 !important; }
div[data-testid="stFileUploaderDropzoneInstructions"] > div > span::before { content:"🖼"; font-size:1.2rem; color:#7C3AED; margin-right:12px; }
div[data-testid="stFileUploaderDropzoneInstructions"] > div > span::after { content:"Upload a traffic image"; font-size:1rem; font-weight:500; color:#111827; }
div[data-testid="stFileUploaderDropzoneInstructions"] small { display:none !important; }
div[data-testid="stFileUploaderDropzone"] button { padding:4px 10px !important; font-size:.78rem !important; }
div.stButton > button:disabled { background:#C4B5FD !important; color:#fff !important; opacity:.85; box-shadow:none !important; }

/* ---------- Stage 1 / 2+3 : meme hauteur, toute la page ---------- */
.st-key-col_mid, .st-key-col_right { display:flex !important; flex-direction:column; }
.st-key-col_mid > *, .st-key-col_right > * { flex:1 1 0 !important; min-height:0 !important; }
.st-key-col_mid [data-testid="stLayoutWrapper"], .st-key-col_right [data-testid="stLayoutWrapper"],
.st-key-col_mid [data-testid="stVerticalBlockBorderWrapper"], .st-key-col_right [data-testid="stVerticalBlockBorderWrapper"] {
  height:100% !important; min-height:0 !important; }
.st-key-col_mid [data-testid="stVerticalBlockBorderWrapper"] > div,
.st-key-col_right [data-testid="stVerticalBlockBorderWrapper"] > div { height:100%; overflow:hidden; }
.scene-img { max-height:42vh !important; }
.grid-4 { max-height:28vh !important; }
.vcard img { height:11vh !important; }
.placeholder { padding:18vh 0 !important; }

/* ---------- Hauteur exacte : Stage 1 = Stage 2 + Stage 3, sur toute la page ---------- */
.st-key-col_mid > *, .st-key-col_right > * { flex:none !important; }
.st-key-col_mid [data-testid="stVerticalBlockBorderWrapper"] { height:calc(100vh - 5.3rem) !important; }
.st-key-col_right [data-testid="stVerticalBlockBorderWrapper"] { height:calc((100vh - 5.3rem - .5rem) / 2) !important; }
.st-key-col_mid [data-testid="stLayoutWrapper"], .st-key-col_right [data-testid="stLayoutWrapper"] { height:auto !important; }

/* ---------- Images jamais rognées (contain au lieu de cover) ---------- */
.vcard img { object-fit:contain !important; background:#0B0F19 !important; height:12vh !important; }
.pcard img.veh { object-fit:contain !important; background:#F3F4F6; width:96px !important; height:7vh !important; }
.pcard img.plt, .ocr-left img { object-fit:contain !important; }
.ocr-left img { max-width:180px !important; height:5vh !important; }
.scene-img { object-fit:contain !important; max-height:44vh !important; }

/* ================= Alignement garanti : Stage 1 = Stage 2 + Stage 3 (grille) ================= */
.st-key-col_mid, .st-key-col_right {
  display:grid !important; height:calc(100dvh - 5.3rem) !important; gap:.5rem !important;
  grid-template-columns:minmax(0,1fr); align-items:stretch; }
.st-key-col_mid   { grid-template-rows:minmax(0,1fr) !important; }
.st-key-col_right { grid-template-rows:minmax(0,1fr) minmax(0,1fr) !important; }
.st-key-col_mid > *, .st-key-col_right > * { height:100% !important; min-height:0 !important; flex:none !important; }
.st-key-col_mid [data-testid="stVerticalBlockBorderWrapper"],
.st-key-col_right [data-testid="stVerticalBlockBorderWrapper"] { height:100% !important; box-sizing:border-box; overflow:hidden; }
.st-key-col_mid [data-testid="stLayoutWrapper"], .st-key-col_right [data-testid="stLayoutWrapper"] { height:100% !important; }

/* ================= Colonne gauche : jamais rognée ================= */
.st-key-col_left { height:calc(100dvh - 5.3rem) !important; overflow:visible !important; }
div[data-testid="stFileUploaderDropzone"] { flex-direction:row !important; flex-wrap:nowrap !important; min-height:0 !important;
  padding:10px 14px !important; background:#fff !important; justify-content:flex-start !important; }
div[data-testid="stFileUploaderDropzone"] button { display:none !important; }   /* toute la boite reste cliquable */
div[data-testid="stFileUploaderDropzoneInstructions"] { margin:0 !important; }
div[data-testid="stFileUploaderDropzone"] > div { width:auto !important; }
@media (max-height:820px){ .st-key-col_left { zoom:.9; } }
@media (max-height:700px){ .st-key-col_left { zoom:.8; } }

/* ================= Cartes Stage : hauteurs EXACTES via leur propre classe ================= */
:root { --H: calc(100dvh - 5.3rem); --gap: .5rem; }
.st-key-col_mid, .st-key-col_right {
  display:flex !important; flex-direction:column !important; height:var(--H) !important; gap:var(--gap) !important; }
.st-key-col_mid > *, .st-key-col_right > * { flex:none !important; height:auto !important; }
.st-key-stage1, .st-key-stage2, .st-key-stage3 {
  box-sizing:border-box !important; overflow:hidden !important; background:#fff !important;
  border:1px solid #E5E7EB !important; border-radius:14px !important; padding:.55rem .75rem !important;
  box-shadow:0 1px 3px rgba(0,0,0,.04); gap:.35rem !important; }
.st-key-stage1 { height:var(--H) !important; }
.st-key-stage2, .st-key-stage3 { height:calc((var(--H) - var(--gap)) / 2) !important; }

/* titres : annule le style h3 de Streamlit */
h3.stage-name { font-size:1rem !important; font-weight:700 !important; margin:0 !important; padding:0 !important; line-height:1.3 !important; }
[data-testid="stMarkdownContainer"] .stage-tag { font-size:.7rem !important; }
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] * { font-family:'Inter',sans-serif; }
.tn-plate .ar { font-family:'Amiri',serif !important; }

/* contenu compact (fenetres basses) */
.scene-img { max-height:36vh !important; }
.grid-4 { max-height:22vh !important; }
.vcard img { height:10vh !important; }
@media (max-height:700px){
  .grid-2 > .pcard:nth-child(n+3), .ocr-row:nth-child(n+3) { display:none; }
  .scene-img { max-height:30vh !important; }
  .vcard img { height:8vh !important; min-height:40px; }
  .pcard img.veh { height:5.5vh !important; }
}

/* ================= Design tokens du site Lovable (oklch) ================= */
:root {
  --radius: 0.625rem;
  --background: oklch(0.985 0.004 290);
  --foreground: oklch(0.129 0.042 264.695);
  --card: oklch(1 0 0);
  --card-foreground: oklch(0.129 0.042 264.695);
  --success: oklch(0.6 0.15 155);
  --success-soft: oklch(0.95 0.05 155);
  --plate: oklch(0.18 0.01 260);
  --plate-foreground: oklch(0.98 0 0);
  --popover: oklch(1 0 0);
  --popover-foreground: oklch(0.129 0.042 264.695);
  --primary: oklch(0.55 0.24 295);
  --primary-foreground: oklch(0.99 0 0);
  --secondary: oklch(0.968 0.007 247.896);
  --secondary-foreground: oklch(0.208 0.042 265.755);
  --muted: oklch(0.968 0.007 247.896);
  --muted-foreground: oklch(0.554 0.046 257.417);
  --accent: oklch(0.968 0.007 247.896);
  --accent-foreground: oklch(0.208 0.042 265.755);
  --destructive: oklch(0.577 0.245 27.325);
  --destructive-foreground: oklch(0.984 0.003 247.858);
  --border: oklch(0.929 0.013 255.508);
  --input: oklch(0.929 0.013 255.508);
  --ring: oklch(0.704 0.04 256.788);
  --chart-1: oklch(0.646 0.222 41.116);
  --chart-2: oklch(0.6 0.118 184.704);
  --chart-3: oklch(0.398 0.07 227.392);
  --chart-4: oklch(0.828 0.189 84.429);
  --chart-5: oklch(0.769 0.188 70.08);
  --radius-xl: calc(var(--radius) + 4px);
}

/* application des tokens */
html, body, [class*="css"], .stApp { color:var(--foreground); }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:var(--background) !important; }
.st-key-anpr_header { background:color-mix(in oklab, var(--card) 96%, transparent) !important; border-bottom:1px solid var(--border) !important; }
.brand-icon, .step-circle { background:var(--primary) !important; color:var(--primary-foreground) !important; }
.brand-title, .card-title, .stage-name, .step-title, .hero-title { color:var(--foreground) !important; }
.brand-sub, .muted, .hero-desc, .noplate, .more { color:var(--muted-foreground) !important; }
.status-badge { color:var(--muted-foreground); }
.status-badge.ok .status-dot { background:var(--success); }
.stage-tag { color:var(--primary) !important; }

/* cartes */
div[data-testid="stVerticalBlockBorderWrapper"], .stepper-card, .st-key-stage1, .st-key-stage2, .st-key-stage3,
.vcard, .pcard, .ocr-row {
  background:var(--card) !important; border:1px solid var(--border) !important; color:var(--card-foreground); }
div[data-testid="stVerticalBlockBorderWrapper"], .stepper-card, .st-key-stage1, .st-key-stage2, .st-key-stage3 { border-radius:var(--radius-xl) !important; }
.vcard, .pcard, .ocr-row { border-radius:var(--radius) !important; background:var(--card) !important; }
.pcard, .ocr-row { background:var(--muted) !important; }

/* badges */
.badge { background:var(--success-soft) !important; color:var(--success) !important; border-color:var(--success-soft) !important; }
.badge.pending { background:var(--secondary) !important; color:var(--muted-foreground) !important; border-color:var(--secondary) !important; }
.low { color:var(--chart-5) !important; }

/* placeholders / images */
.placeholder, .scene-img { background:var(--muted) !important; color:var(--muted-foreground) !important; border-radius:var(--radius-xl) !important; border-color:var(--border) !important; }
.pcard img.plt, .ocr-left img { background:var(--plate) !important; border:1.5px solid var(--border) !important; }

/* plaque */
.tn-plate { background:var(--plate) !important; color:var(--plate-foreground) !important; border:2px solid var(--border) !important; }

/* upload + bouton */
section[data-testid="stFileUploaderDropzone"], div[data-testid="stFileUploaderDropzone"] {
  border:2px dashed color-mix(in oklab, var(--primary) 40%, transparent) !important; background:var(--card) !important; border-radius:var(--radius-xl) !important; }
div.stButton > button { background:var(--primary) !important; color:var(--primary-foreground) !important; border-radius:var(--radius-xl) !important; box-shadow:none !important; }
div.stButton > button:hover { background:color-mix(in oklab, var(--primary) 90%, black) !important; }
div.stButton > button:disabled { background:var(--primary) !important; opacity:.5 !important; }
div[data-testid="stRadio"] input:checked + div, div[data-testid="stRadio"] [aria-checked="true"] > div:first-child { background-color:var(--primary) !important; border-color:var(--primary) !important; }
.st-key-anpr_header [data-testid="stPopover"] > button { background:var(--card) !important; color:var(--foreground) !important; border:1px solid var(--border) !important; border-radius:var(--radius-xl) !important; }

/* ================= CORRECTIF FINAL : Streamlit donne flex:1 1 0 aux conteneurs -> on le neutralise ================= */
:root { --top: 106px; --H: calc(100dvh - var(--top) - 12px); --gap: .5rem; }
.st-key-col_left, .st-key-col_mid, .st-key-col_right { flex:none !important; height:var(--H) !important; }
[data-testid="stLayoutWrapper"]:has(> .st-key-col_left),
[data-testid="stLayoutWrapper"]:has(> .st-key-col_mid),
[data-testid="stLayoutWrapper"]:has(> .st-key-col_right) { flex:none !important; height:var(--H) !important; }
.st-key-stage1, .st-key-stage2, .st-key-stage3 { flex:none !important; }
[data-testid="stLayoutWrapper"]:has(> .st-key-stage1),
[data-testid="stLayoutWrapper"]:has(> .st-key-stage2),
[data-testid="stLayoutWrapper"]:has(> .st-key-stage3) { flex:none !important; height:auto !important; }
.st-key-stage1 { height:var(--H) !important; }
.st-key-stage2, .st-key-stage3 { height:calc((var(--H) - var(--gap)) / 2) !important; }
[data-testid="stFileUploaderDropzone"] { flex-direction:row !important; flex-wrap:nowrap !important; }
[data-testid="stFileUploaderDropzone"] button { display:none !important; }

/* remonte le contenu sous l'en-tete + evite que le titre des cartes soit ecrase */
.block-container, [data-testid="stMainBlockContainer"] { padding-top:2.6rem !important; }
:root { --top: 74px; }
.st-key-stage1 > *, .st-key-stage2 > *, .st-key-stage3 > * { flex-shrink:0 !important; }
.st-key-stage1 [data-testid="stElementContainer"], .st-key-stage2 [data-testid="stElementContainer"],
.st-key-stage3 [data-testid="stElementContainer"] { flex-shrink:0 !important; min-height:fit-content; }

/* Streamlit applique margin-bottom:-1rem au dernier enfant d'un markdown : ca ecrasait le titre de Stage 2 */
[data-testid="stMarkdownContainer"] > .stage-head { margin-bottom:.15rem !important; padding-bottom:.1rem; }

/* ================= Typographie identique a Tailwind / Lovable ================= */
html, body, .stApp, [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] * ,
.stApp button, .stApp label, .stApp input {
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
.tn-plate .ar { font-family:'Amiri',serif !important; }
.hero-title { font-size:1.125rem !important; font-weight:700 !important; line-height:1.75rem !important; letter-spacing:0 !important; margin:0 !important; }
.hero-desc { font-size:.75rem !important; line-height:1rem !important; margin:.25rem 0 .5rem !important; }
.brand-title { font-size:1rem !important; font-weight:700 !important; line-height:1.25 !important; }
.brand-sub { font-size:.875rem !important; }
.status-badge { font-size:.875rem !important; }
h3.stage-name { font-size:1rem !important; font-weight:600 !important; line-height:1.5rem !important; }
[data-testid="stMarkdownContainer"] .stage-tag { font-size:.75rem !important; font-weight:700 !important; letter-spacing:.025em !important; line-height:1rem; }
.step-title { font-size:.875rem !important; font-weight:500 !important; }
.badge { font-size:.75rem !important; font-weight:500 !important; padding:2px 8px !important; }
div[data-testid="stRadio"] label p { font-size:.875rem !important; font-weight:400 !important; }
div.stButton > button p { font-size:.875rem !important; font-weight:500 !important; }
div[data-testid="stFileUploaderDropzoneInstructions"] > div > span::after { font-size:.875rem !important; font-weight:400 !important; }
.count-line, .count-line b { font-size:.875rem !important; }

/* la typo est maintenant plus petite : plus besoin de reduire la colonne gauche, largeur = Lovable (340px) */
.st-key-col_left { zoom:1 !important; }
@media (min-width:1000px){
  [data-testid="stHorizontalBlock"]:has(.st-key-col_left) > [data-testid="stColumn"]:nth-child(1) {
    flex:0 0 340px !important; width:340px !important; min-width:340px !important; max-width:340px !important; }
}

/* ================= Moins de vide : contenu plus grand + espacements ================= */
/* espace entre la description et la boite d'upload (padding : Streamlit annule les marges du dernier enfant) */
.hero-desc { padding-bottom:1rem !important; }
/* scene Stage 1 : remplit la hauteur disponible, laisse de la place aux vignettes */
.scene-img { width:100% !important; height:calc(var(--H) - 330px) !important; min-height:120px; max-height:none !important; margin-bottom:1.5rem !important; }
.count-line { margin:0 0 .35rem !important; }
.grid-4 { grid-template-columns:repeat(auto-fill, minmax(130px, 1fr)) !important; max-height:none !important; }
.vcard img { height:13vh !important; }
/* Stage 2 / 3 : lignes plus grandes */
.pcard { padding:8px 12px !important; }
.pcard img.veh { width:130px !important; height:9vh !important; min-height:48px; }
.pcard img.plt { height:7vh !important; max-width:220px !important; min-height:36px; }
.ocr-row { padding:8px 12px !important; }
.ocr-left img { height:6.5vh !important; min-height:34px; max-width:220px !important; }
.tn-plate { font-size:1.2rem !important; padding:6px 14px !important; }
@media (max-height:700px){
  .pcard img.veh { height:7vh !important; width:100px !important; }
  .pcard img.plt { height:5.5vh !important; }
  .ocr-left img { height:5vh !important; }
  .vcard img { height:9vh !important; }
}

/* ================= Espacements + scroll dans les stages (plusieurs vehicules) ================= */
.st-key-stage2 .stage-head { padding-bottom:.7rem !important; }          /* espace apres "Plate Detection" */
.count-line { padding-bottom:.7rem !important; }                          /* espace apres "N vehicles detected" */

.st-key-stage1, .st-key-stage2, .st-key-stage3 { overflow-y:auto !important; overflow-x:hidden !important; scrollbar-width:thin; scrollbar-color:#CBD5E1 transparent; }
.st-key-stage1::-webkit-scrollbar, .st-key-stage2::-webkit-scrollbar, .st-key-stage3::-webkit-scrollbar { width:6px; }
.st-key-stage1::-webkit-scrollbar-thumb, .st-key-stage2::-webkit-scrollbar-thumb, .st-key-stage3::-webkit-scrollbar-thumb { background:#CBD5E1; border-radius:4px; }
/* on n'efface plus les lignes en trop sur les petits ecrans : elles defilent */
.grid-2 > .pcard:nth-child(n+3) { display:flex !important; }
.ocr-row:nth-child(n+3) { display:flex !important; }

/* icone de la marque plus petite */
.brand-icon { width:34px !important; height:34px !important; }
.brand-icon svg { width:18px !important; height:18px !important; }
.brand { gap:10px !important; }

/* en-tete : icone + titre centres verticalement dans la barre (annule la marge -1rem de Streamlit) */
.st-key-anpr_header [data-testid="stMarkdownContainer"] > * { margin-bottom:0 !important; }
.st-key-anpr_header [data-testid="stMarkdownContainer"] p { margin:0 !important; }
.st-key-anpr_header [data-testid="stColumn"], .st-key-anpr_header [data-testid="stColumn"] > div { justify-content:center; }

.brand, .status-badge { position:relative; top:-7px; }   /* recentre verticalement dans la barre */
</style>
""",
    unsafe_allow_html=True,
)


MAX_CARDS = 100  # pas de limite : les cartes defilent (scroll) si beaucoup de vehicules
MAX_ROWS = 100   # idem pour Stage 2 / Stage 3


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def b64(img_bgr: np.ndarray, quality: int = 85, max_w: int = 1400) -> str:
    """BGR image -> data URI so it can live inside HTML cards."""
    if img_bgr is None or img_bgr.size == 0:
        return ""
    h, w = img_bgr.shape[:2]
    if w > max_w:
        img_bgr = cv2.resize(img_bgr, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def clean_tunisian_plate(p1: str, ar: str, p2: str) -> Tuple[str, str, str]:
    """Ensures Tunisian plate strictly displays [Série] تونس [Numéro] with no noise."""
    d = "".join(c for c in f"{p1 or ''}{p2 or ''}" if c.isdigit())
    if len(d) >= 7:
        reg = d[-4:]
        series = d[:3] if (len(d) >= 10 or int(d[:3]) <= 350) else d[:2]
        return series, "تونس", reg
    elif len(d) >= 4:
        return (d[:-4] or d[:2]), "تونس", (d[-4:] or d[2:])
    return p1 or "", "تونس", p2 or ""


def plate_html(p1: str, ar: str, p2: str) -> str:
    p1_clean, ar_clean, p2_clean = clean_tunisian_plate(p1, ar, p2)
    return f'<div class="tn-plate"><span>{p1_clean}</span><span class="ar">{ar_clean}</span><span>{p2_clean}</span></div>'


# -----------------------------------------------------------------------------
# Model Loaders (Cached in Memory)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_vehicle_detector(model_name: str, conf_thres: float, image_size: int, device: str) -> VehicleDetector:
    return VehicleDetector(model_name=model_name, conf_thres=conf_thres, image_size=image_size, device=device)


@st.cache_resource(show_spinner=False)
def get_plate_detector(model_path: Optional[str], conf_thres: float, image_size: int, device: str) -> PlateDetector:
    return PlateDetector(model_path=model_path, conf_thres=conf_thres, image_size=image_size, device=device)


@st.cache_resource(show_spinner=False)
def get_plate_enhancer(device: str) -> PlateEnhancer:
    return PlateEnhancer(device=device)


@st.cache_resource(show_spinner=False)
def get_plate_ocr(use_gpu: bool) -> PlateOCR:
    return PlateOCR(use_gpu=use_gpu)


# -----------------------------------------------------------------------------
# Pipeline Execution: Stages 2 (Plate Detection) & 3 (SRGAN Enhancement + OCR)
# -----------------------------------------------------------------------------
def run_plate_stages(
    crops: List[Dict[str, Any]],
    plate_detector: PlateDetector,
    plate_enhancer: PlateEnhancer,
    plate_ocr: PlateOCR,
    enhancement_method: str = "realesrgan",
) -> List[Dict[str, Any]]:
    out = []
    for c in crops:
        # Stage 2: Detect plate within vehicle crop
        p_det = plate_detector.detect_plate(c["image"])
        plate_img = p_det["plate_img"]
        det_conf = p_det["confidence"]

        if plate_img is not None and plate_img.size > 0:
            # Stage 3: Super-Resolution / Enhancement (Real-ESRGAN / SRGAN, CLAHE, Bicubic)
            enhanced_plate = plate_enhancer.enhance(plate_img, method=enhancement_method)

            # Stage 3: OCR Reading and validation against Tunisian format
            text_tuple, ocr_conf, is_valid = plate_ocr.read_plate(enhanced_plate)

            out.append({
                "plate_img": plate_img,
                "enhanced_plate": enhanced_plate,
                "det_conf": det_conf,
                "text": text_tuple,
                "ocr_conf": ocr_conf,
                "valid": is_valid,
                "is_fallback": p_det.get("is_fallback", False),
            })
        else:
            out.append({
                "plate_img": None,
                "enhanced_plate": None,
                "det_conf": 0.0,
                "text": None,
                "ocr_conf": 0.0,
                "valid": False,
                "is_fallback": False,
            })
    return out


# -----------------------------------------------------------------------------
# Results rendering (one function per stage)
# -----------------------------------------------------------------------------
def stage_header(tag: str, title: str, done: bool) -> str:
    badge = '<span class="badge">✓ Completed</span>' if done else '<span class="badge pending">Waiting</span>'
    return (
        f'<div class="stage-head"><div><div class="stage-tag">{tag}</div>'
        f'<h3 class="stage-name">{title}</h3></div>{badge}</div>'
    )


def render_stage1(res: Optional[Dict[str, Any]]) -> None:
    with st.container(border=True, key="stage1"):
        st.markdown(stage_header("Stage 1", "Vehicle Detection", res is not None), unsafe_allow_html=True)
        view = st.radio(
            "View", ["Original", "Enhanced"], horizontal=True, label_visibility="collapsed", key="view_s1"
        )
        if res is None:
            st.markdown('<div class="placeholder">No image yet</div>', unsafe_allow_html=True)
            return

        crops = res["crops"]
        st.markdown(
            f'<img class="scene-img" src="{b64(res["vis_bgr"])}" alt="Detected vehicles"/>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="count-line"><b>{len(crops)}</b> vehicles detected</div>', unsafe_allow_html=True
        )
        cards = ""
        for c in crops[:MAX_CARDS]:
            img = c["image"] if view == "Original" else c["enhanced_image"]
            h, w = c["image"].shape[:2]
            conf = c["confidence"]
            low = " low" if conf < 0.5 else ""
            cards += f"""<div class="vcard"><img src="{b64(img, max_w=500)}"/>
              <div class="vmeta"><div><span class="tag">{c['tag']}</span> {c['class_name']}</div>
              <div class="row"><span>Confidence</span><b class="{low}">{conf * 100:.0f}%</b></div>
              <div class="row"><span>Size</span><b>{w}×{h}px</b></div></div></div>"""
        extra = len(crops) - MAX_CARDS
        more = f'<div class="more">+{extra} more vehicles</div>' if extra > 0 else ""
        st.markdown(f'<div class="grid grid-4">{cards}</div>{more}', unsafe_allow_html=True)


def render_stage2(res: Optional[Dict[str, Any]]) -> None:
    with st.container(border=True, key="stage2"):
        st.markdown(stage_header("Stage 2", "Plate Detection", res is not None), unsafe_allow_html=True)
        if res is None:
            st.markdown('<div class="muted">Results appear after recognition.</div>', unsafe_allow_html=True)
            return

        cards = ""
        pairs = list(zip(res["crops"], res["plates"]))
        for c, p in pairs[:MAX_ROWS]:
            left = f"""<div style="display:flex;align-items:center;gap:10px;">
                <img class="veh" src="{b64(c['image'], max_w=500)}"/>
                <div><b>{c['tag']}</b><div class="muted">{c['class_name']}</div></div></div>"""
            if p["plate_img"] is not None:
                source_label = " (Heuristic)" if p.get("is_fallback") else ""
                right = f"""<div style="text-align:right"><img class="plt" src="{b64(p['plate_img'], max_w=500)}"/>
                  <div style="font-size:.76rem;color:#4B5563;margin-top:4px">Confidence
                  <b style="color:#059669">{int(p['det_conf'] * 100)}%{source_label}</b></div></div>"""
            else:
                right = '<div class="noplate">⊘ No plate detected</div>'
            cards += f'<div class="pcard">{left}{right}</div>'
        extra = len(pairs) - MAX_ROWS
        more = f'<div class="more">+{extra} more vehicles</div>' if extra > 0 else ""
        st.markdown(f'<div class="grid grid-2">{cards}</div>{more}', unsafe_allow_html=True)


def render_stage3(res: Optional[Dict[str, Any]]) -> None:
    with st.container(border=True, key="stage3"):
        st.markdown(stage_header("Stage 3", "SRGAN &amp; OCR", res is not None), unsafe_allow_html=True)
        plate_view = st.radio(
            "Plate View", ["Enhanced (SRGAN)", "Original crop"], horizontal=True,
            label_visibility="collapsed", key="view_s3",
        )
        if res is None:
            st.markdown('<div class="muted">Results appear after recognition.</div>', unsafe_allow_html=True)
            return

        rows = ""
        with_plate = [(c, p) for c, p in zip(res["crops"], res["plates"]) if p["plate_img"] is not None]
        for c, p in with_plate[:MAX_ROWS]:

            use_enh = plate_view == "Enhanced (SRGAN)" and p["enhanced_plate"] is not None
            show_img = p["enhanced_plate"] if use_enh else p["plate_img"]

            if p.get("text") is not None:
                ocr_badge = plate_html(*p["text"])
                status_badge = (
                    '<span class="badge">✓ Valid Tunisian format</span>'
                    if p.get("valid")
                    else '<span class="badge pending">Format check</span>'
                )
                conf_text = (
                    f'<div class="muted" style="margin-top:4px">OCR confidence '
                    f'<b>{int(p["ocr_conf"] * 100)}%</b></div>'
                )
            else:
                ocr_badge = '<div class="noplate">⚠️ EasyOCR non installé</div>'
                status_badge = '<span class="badge pending">OCR en attente</span>'
                conf_text = '<div class="muted">pip install easyocr</div>'

            rows += f"""<div class="ocr-row"><div class="ocr-left">
                <b style="color:#6B7280">{c['tag']}</b>
                <img src="{b64(show_img, max_w=500)}"/>
                {ocr_badge}</div>
              <div style="text-align:right">{status_badge}{conf_text}</div></div>"""
        extra = len(with_plate) - MAX_ROWS
        if extra > 0:
            rows += f'<div class="more">+{extra} more plates</div>'
        st.markdown(rows or '<div class="noplate">No plates to display.</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------
def main() -> None:
    has_run = "results" in st.session_state

    # ---- Top Bar -------------------------------------------------------------
    scan_icon = (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
        '<path d="M7 12h10"/></svg>'
    )
    with st.container(key="anpr_header"):
        c_brand, c_status, c_settings = st.columns([6, 4, 2], vertical_alignment="center")
        with c_brand:
            st.markdown(
                f"""<div class="brand"><div class="brand-icon">{scan_icon}</div><div>
                <p class="brand-title">ANPR Vision</p><p class="brand-sub">Tunisian license plate recognition</p>
                </div></div>""",
                unsafe_allow_html=True,
            )
        with c_status:
            cls, txt = ("ok", "All 3 Stages Connected") if has_run else ("", "Ready to Process")
            st.markdown(
                f'<div style="text-align:right"><span class="status-badge {cls}">'
                f'<span class="status-dot"></span><span class="t">{txt}</span></span></div>',
                unsafe_allow_html=True,
            )
        with c_settings:
            with st.popover(":material/tune: Settings"):
                st.markdown("<b>Phase 1 : Vehicle Detection</b>", unsafe_allow_html=True)
                conf_threshold = st.slider("YOLO vehicle confidence", 0.10, 0.90, float(CONF_THRES), 0.05)
                min_dim = st.number_input("Min vehicle size (px)", 20, 200, int(MIN_VEHICLE_SIZE[0]), 5)
                padding = st.slider("Crop padding", 0.0, 0.15, float(CROP_PADDING), 0.01)

                st.markdown("<b>Phase 2 : Plate Detection</b>", unsafe_allow_html=True)
                plate_conf = st.slider("Plate confidence", 0.10, 0.90, float(PLATE_CONF_THRES), 0.05)

                st.markdown("<b>Phase 3 : Enhancement &amp; OCR</b>", unsafe_allow_html=True)
                enh_method_label = st.selectbox(
                    "Super-Resolution Method",
                    ["Real-ESRGAN (SRGAN x4)", "Bicubic + CLAHE", "Bicubic x4"],
                    index=0,
                )
                method_map = {
                    "Real-ESRGAN (SRGAN x4)": "realesrgan",
                    "Bicubic + CLAHE": "clahe",
                    "Bicubic x4": "bicubic",
                }
                selected_enh_method = method_map[enh_method_label]

    # ---- 3 colonnes : import | Stage 1 | Stages 2 + 3 --------------------------
    col_input, col_mid, col_right = st.columns(3, gap="small")

    # ===== GAUCHE : import + étapes =====
    with col_input, st.container(key="col_left"):
        with st.container(border=True):
            st.markdown(
                """<div class="hero-title">Automatic Number Plate Recognition</div>
                <div class="hero-desc">Detect vehicles (YOLOv8s), locate plates, enhance them (SRGAN) and read Tunisian plate numbers with OCR.</div>""",
                unsafe_allow_html=True,
            )
            uploaded = st.file_uploader(
                "Upload a traffic image", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
            )
            sample_path = PROJECT_ROOT / "sample_traffic.png"
            use_sample = False
            if uploaded is None and sample_path.exists():
                use_sample = st.checkbox("Use bundled sample image (sample_traffic.png)")
            start = st.button(
                "▷  Start Recognition", disabled=(uploaded is None and not use_sample)
            )

        label = "✓ Completed" if has_run else "Waiting"
        pend = "" if has_run else " pending"
        steps = [
            ("🚗", "1", "Vehicle Detection"),
            ("▭", "2", "Plate Detection"),
            ("⛶", "3", "SRGAN & OCR"),
        ]
        steps_html = "".join(
            f'<div class="step-row"><div class="step-circle">{ic}</div>'
            f'<div class="step-title">{n}. {t}</div><div class="badge{pend}">{label}</div></div>'
            for ic, n, t in steps
        )
        st.markdown(f'<div class="stepper-card">{steps_html}</div>', unsafe_allow_html=True)

    # ===== EXÉCUTION DU PIPELINE (avant l'affichage des résultats) =====
    if start:
        image_bgr: Optional[np.ndarray] = None
        if uploaded is not None:
            data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
            image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        elif use_sample:
            image_bgr = cv2.imread(str(sample_path))

        if image_bgr is None:
            st.toast("Please upload a traffic image first.", icon="⚠️")
        else:
            with st.spinner("Running 3-stage ANPR pipeline…"):
                t0 = time.time()

                # Stage 1: Vehicle Detection
                detector = get_vehicle_detector(MODEL_NAME, float(conf_threshold), IMAGE_SIZE, DEVICE)
                detections = detector.detect(image_bgr)
                crops, filtered = crop_detected_vehicles(
                    image=image_bgr,
                    detections=detections,
                    min_size=(int(min_dim), int(min_dim)),
                    padding=padding,
                )
                crops = [
                    {**c, "tag": f"V{i + 1}", "enhanced_image": enhance_vehicle_crop(c["image"])}
                    for i, c in enumerate(crops)
                ]
                vis_bgr = detector.draw_detections(
                    image_bgr, detections, min_size=(int(min_dim), int(min_dim)), style="purple"
                )

                # Stages 2 & 3: Plate Detection and SRGAN Enhancement + OCR
                plate_detector = get_plate_detector(None, float(plate_conf), PLATE_IMAGE_SIZE, DEVICE)
                plate_enhancer = get_plate_enhancer(DEVICE)
                plate_ocr = get_plate_ocr(use_gpu=("cuda" in DEVICE))

                plates = run_plate_stages(
                    crops=crops,
                    plate_detector=plate_detector,
                    plate_enhancer=plate_enhancer,
                    plate_ocr=plate_ocr,
                    enhancement_method=selected_enh_method,
                )

            st.session_state["results"] = {
                "crops": crops,
                "plates": plates,
                "vis_bgr": vis_bgr,
                "filtered": filtered,
                "elapsed_ms": (time.time() - t0) * 1000,
                "enh_method": selected_enh_method,
            }
            st.rerun()

    res = st.session_state.get("results")

    # Les stages n'apparaissent qu'apres le clic sur "Start Recognition"
    if res:
        # ===== MILIEU : Stage 1 =====
        with col_mid, st.container(key="col_mid"):
            render_stage1(res)

        # ===== DROITE : Stages 2 et 3 =====
        with col_right, st.container(key="col_right"):
            render_stage2(res)
            render_stage3(res)


if __name__ == "__main__":
    main()