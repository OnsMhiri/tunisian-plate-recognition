"""
ANPR Vision - Tunisian license plate recognition (Streamlit)

Layout follows https://screenshot-to-sight-7459.lovable.app/
  - Top bar: brand, backend status badge, Settings popover
  - Hero + upload card (drag & drop, JPG/JPEG/PNG) + Start Recognition
  - Horizontal 3-step stepper
  - Results: demo banner + 3 numbered stage cards
      Stage 1  Vehicle Detection  (LIVE: YOLOv8s) - Original/Enhanced toggle,
               annotated scene, "N vehicles detected", crop cards with confidence + size
      Stage 2  Plate Detection    (DEMO placeholder) - vehicle | plate crop | confidence
      Stage 3  OCR Recognition    (DEMO placeholder) - plate crop | plate text | validity
  - Footer

Stages 2 and 3 are placeholders. Plug your real models into `run_plate_stages()`.
"""

import base64
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

st.set_page_config(
    page_title="ANPR Vision — Tunisian License Plate Recognition",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# CSS
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Amiri:wght@700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: #111827; }
.stApp { background: #FAFAFC; }
.block-container { max-width: 1100px; padding-top: 1.5rem; padding-bottom: 3rem; }
header[data-testid="stHeader"] { background: transparent; }

/* Fixed top bar (hide Streamlit's own header, pin ours) */
header[data-testid="stHeader"] { display:none; }
.block-container { padding-top: 5.5rem !important; }
.st-key-anpr_header {
  position:fixed; top:0; left:0; right:0; width:100%; z-index:1000;
  background:rgba(255,255,255,.96); backdrop-filter:blur(8px);
  border-bottom:1px solid #E5E7EB;
  padding:12px max(1.2rem, calc((100vw - 1100px) / 2 + 1rem));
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

/* Hero */
.hero-title { font-size:2.2rem; font-weight:800; letter-spacing:-.03em; margin:18px 0 8px 0; }
.hero-desc { font-size:1.02rem; color:#4B5563; margin-bottom:22px; max-width:780px; line-height:1.5; }

/* Upload card = the bordered container that holds the uploader */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background:#fff; border:1px solid #E5E7EB !important; border-radius:18px !important;
  box-shadow:0 1px 3px rgba(0,0,0,.04); }
.card-title { font-size:1.15rem; font-weight:700; margin-bottom:2px; }
.card-sub { font-size:.88rem; color:#6B7280; margin-bottom:14px; }

section[data-testid="stFileUploaderDropzone"], div[data-testid="stFileUploaderDropzone"] {
  border:2px dashed #D8B4FE; background:#FBF7FF; border-radius:14px; padding:26px; }
div[data-testid="stFileUploaderDropzone"] button {
  border-radius:10px; border:1px solid #7C3AED; color:#7C3AED; background:#fff; }

/* Primary button */
div.stButton > button[kind="primary"], div.stButton > button {
  background:linear-gradient(135deg,#A855F7,#7C3AED) !important; color:#fff !important; border:none !important;
  border-radius:12px !important; padding:12px 28px !important; font-weight:600 !important; font-size:1.02rem !important;
  box-shadow:0 4px 14px rgba(124,58,237,.28) !important; width:100%; }
div.stButton > button:hover { background:linear-gradient(135deg,#9333EA,#6D28D9) !important; }

/* Stepper */
.stepper-card { background:#fff; border:1px solid #E5E7EB; border-radius:16px; padding:28px 20px 22px;
  margin:6px 0 30px; box-shadow:0 1px 3px rgba(0,0,0,.04); }
.stepper { display:flex; justify-content:space-between; position:relative; max-width:860px; margin:0 auto; }
.stepper-line { position:absolute; top:24px; left:16.6%; right:16.6%; height:2.5px; background:#C4B5FD; z-index:1; }
.step { flex:1; display:flex; flex-direction:column; align-items:center; text-align:center; position:relative; z-index:2; }
.step-circle { width:48px; height:48px; border-radius:50%; background:#7C3AED; color:#fff; font-size:1.2rem;
  display:flex; align-items:center; justify-content:center; position:relative; margin-bottom:10px;
  box-shadow:0 4px 10px rgba(124,58,237,.25); }
.step-circle.pending { background:#E5E7EB; color:#9CA3AF; box-shadow:none; }
.step-num { position:absolute; top:-4px; right:-4px; width:18px; height:18px; border-radius:50%; background:#fff;
  color:#4B5563; border:1.5px solid #E5E7EB; font-size:.65rem; font-weight:700; display:flex;
  align-items:center; justify-content:center; }
.step-title { font-size:.95rem; font-weight:700; }
.step-sub { font-size:.8rem; color:#6B7280; margin-bottom:8px; }
.badge { display:inline-flex; align-items:center; gap:4px; padding:3px 12px; border-radius:9999px;
  font-size:.75rem; font-weight:600; background:#DEF7EC; color:#03543F; border:1px solid #BCF0DA; }
.badge.pending { background:#F3F4F6; color:#4B5563; border-color:#E5E7EB; }

/* Results header */
.results-row { display:flex; justify-content:space-between; align-items:center; margin:8px 0 22px; flex-wrap:wrap; gap:8px; }
.results-heading { font-size:1.65rem; font-weight:800; margin:0; }
.demo-pill { background:#FEF3C7; color:#92400E; border:1px solid #FDE68A; border-radius:9999px;
  padding:6px 14px; font-size:.82rem; font-weight:600; }

/* Stage cards */
.node { width:36px; height:36px; border-radius:50%; border:2px solid #7C3AED; background:#fff; color:#7C3AED;
  font-weight:700; display:flex; align-items:center; justify-content:center; margin-top:14px; }
.stage-tag { font-size:.72rem; font-weight:800; letter-spacing:.06em; text-transform:uppercase; color:#7C3AED; }
.stage-name { font-size:1.25rem; font-weight:700; margin:0; }
.stage-desc { font-size:.85rem; color:#6B7280; margin-top:2px; }
.scene-img { width:100%; border-radius:12px; border:1px solid #E5E7EB; display:block; }
.count-line { font-size:1.1rem; margin:16px 0 12px; }
.count-line b { font-size:1.4rem; }

.grid { display:grid; gap:14px; }
.grid-4 { grid-template-columns:repeat(4,1fr); }
.grid-2 { grid-template-columns:repeat(2,1fr); }
@media (max-width:800px){ .grid-4{grid-template-columns:repeat(2,1fr);} .grid-2{grid-template-columns:1fr;} }

.vcard { border:1px solid #E5E7EB; border-radius:12px; overflow:hidden; background:#fff; }
.vcard img { width:100%; height:140px; object-fit:cover; display:block; background:#E5E7EB; }
.vmeta { padding:10px 12px; font-size:.8rem; color:#374151; }
.vmeta .tag { font-weight:700; font-size:.88rem; }
.vmeta .row { display:flex; justify-content:space-between; margin-top:3px; color:#6B7280; }
.vmeta .row b { color:#111827; }
.low { color:#B45309 !important; }

.pcard { border:1px solid #E5E7EB; background:#F9FAFB; border-radius:14px; padding:12px; display:flex;
  align-items:center; gap:12px; }
.pcard img.veh { width:120px; height:84px; object-fit:cover; border-radius:8px; }
.pcard img.plt { width:110px; height:44px; object-fit:cover; border-radius:6px; border:1px solid #D1D5DB; }
.pcard .grow { flex:1; }
.noplate { color:#9CA3AF; font-size:.85rem; }

.ocr-row { border:1px solid #E5E7EB; background:#FAFAFC; border-radius:12px; padding:14px 18px; display:flex;
  align-items:center; justify-content:space-between; gap:16px; margin-bottom:12px; flex-wrap:wrap; }
.ocr-left { display:flex; align-items:center; gap:20px; flex-wrap:wrap; }
.ocr-left img { height:46px; border-radius:6px; border:1px solid #D1D5DB; }

.tn-plate { background:#0A0A0A; color:#fff; border:2px solid #374151; border-radius:8px; padding:6px 18px;
  font-weight:800; font-size:1.3rem; letter-spacing:3px; display:inline-flex; align-items:center; gap:12px;
  box-shadow:0 2px 6px rgba(0,0,0,.25); }
.tn-plate .ar { font-family:'Amiri',serif; font-size:1.45rem; font-weight:700; letter-spacing:0; }

.footer { text-align:center; color:#9CA3AF; font-size:.82rem; margin-top:36px; }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def b64(img_bgr: np.ndarray, quality: int = 85, max_w: int = 1400) -> str:
    """BGR image -> data URI so it can live inside a single HTML block."""
    h, w = img_bgr.shape[:2]
    if w > max_w:
        img_bgr = cv2.resize(img_bgr, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


@st.cache_resource(show_spinner=False)
def get_vehicle_detector(model_name: str, conf_thres: float, image_size: int, device: str) -> VehicleDetector:
    return VehicleDetector(model_name=model_name, conf_thres=conf_thres, image_size=image_size, device=device)


def plate_html(p1: str, ar: str, p2: str) -> str:
    return f'<div class="tn-plate"><span>{p1}</span><span class="ar">{ar}</span><span>{p2}</span></div>'


# -----------------------------------------------------------------------------
# Stages 2 & 3 - DEMO placeholder. Replace the body with your real models.
# Return per vehicle: {"plate_img": BGR ndarray | None, "det_conf": float,
#                      "text": (left, arabic, right) | None, "ocr_conf": float, "valid": bool}
# -----------------------------------------------------------------------------
DEMO_PLATES = [
    ("203", "تونس", "7426", 0.89, 0.92),
    ("128", "تونس", "5627", 0.86, 0.88),
    ("178", "تونس", "4935", 0.90, 0.85),
]


def run_plate_stages(crops: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, c in enumerate(crops):
        if i >= len(DEMO_PLATES):
            out.append({"plate_img": None, "det_conf": 0.0, "text": None, "ocr_conf": 0.0, "valid": False})
            continue
        img = c["image"]
        h, w = img.shape[:2]
        # placeholder "plate" = lower-centre strip of the vehicle (NOT a real detection)
        plate = img[int(h * 0.62): int(h * 0.82), int(w * 0.30): int(w * 0.70)]
        p1, ar, p2, dc, oc = DEMO_PLATES[i]
        out.append({"plate_img": plate, "det_conf": dc, "text": (p1, ar, p2), "ocr_conf": oc, "valid": True})
    return out


# -----------------------------------------------------------------------------
# App
# -----------------------------------------------------------------------------
def main() -> None:
    has_run = "results" in st.session_state

    # ---- Top bar -------------------------------------------------------------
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
            cls, txt = ("ok", "Backend connected") if has_run else ("", "Backend not connected")
            st.markdown(
                f'<div style="text-align:right"><span class="status-badge {cls}">'
                f'<span class="status-dot"></span><span class="t">{txt}</span></span></div>',
                unsafe_allow_html=True,
            )
        with c_settings:
            with st.popover(":material/tune: Settings"):
                conf_threshold = st.slider("YOLO confidence", 0.10, 0.90, float(CONF_THRES), 0.05)
                min_dim = st.number_input("Min vehicle size (px)", 20, 200, int(MIN_VEHICLE_SIZE[0]), 5)
                padding = st.slider("Crop padding", 0.0, 0.15, float(CROP_PADDING), 0.01)

    # ---- Hero ----------------------------------------------------------------
    st.markdown(
        """<div class="hero-title">Automatic Number Plate Recognition</div>
        <div class="hero-desc">Detect vehicles, locate their license plates and read Tunisian plate numbers from a single traffic image.</div>""",
        unsafe_allow_html=True,
    )

    # ---- Upload card ---------------------------------------------------------
    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Upload a traffic image</div>'
            '<div class="card-sub">Vehicles, plates and plate text are extracted in three stages.</div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Drag and drop an image here — JPG, JPEG or PNG",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        sample_path = PROJECT_ROOT / "sample_traffic.png"
        use_sample = False
        if uploaded is None and sample_path.exists():
            use_sample = st.checkbox("Use bundled sample image (sample_traffic.png)")
        start = st.button("▷  Start Recognition")

    # ---- Stepper -------------------------------------------------------------
    pend = "" if has_run else " pending"
    label = "✓ Completed" if has_run else "Pending"
    steps = [("🚗", "1", "Vehicle Detection", "YOLOv8s"),
             ("▭", "2", "Plate Detection", "Inside each vehicle"),
             ("⛶", "3", "OCR", "Tunisian format")]
    steps_html = "".join(
        f"""<div class="step"><div class="step-circle{pend}">{ic}<div class="step-num">{n}</div></div>
        <div class="step-title">{t}</div><div class="step-sub">{s}</div><div class="badge{pend}">{label}</div></div>"""
        for ic, n, t, s in steps
    )
    st.markdown(
        f'<div class="stepper-card"><div class="stepper"><div class="stepper-line"></div>{steps_html}</div></div>',
        unsafe_allow_html=True,
    )

    # ---- Run -----------------------------------------------------------------
    if start:
        image_bgr: Optional[np.ndarray] = None
        if uploaded is not None:
            data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
            image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        elif use_sample:
            image_bgr = cv2.imread(str(sample_path))

        if image_bgr is None:
            st.warning("Please upload a traffic image first.")
        else:
            with st.spinner("Running recognition…"):
                t0 = time.time()
                detector = get_vehicle_detector(MODEL_NAME, float(conf_threshold), IMAGE_SIZE, DEVICE)
                detections = detector.detect(image_bgr)
                crops, filtered = crop_detected_vehicles(
                    image=image_bgr, detections=detections,
                    min_size=(int(min_dim), int(min_dim)), padding=padding,
                )
                crops = [
                    {**c, "tag": f"V{i + 1}", "enhanced_image": enhance_vehicle_crop(c["image"])}
                    for i, c in enumerate(crops)
                ]
                vis_bgr = detector.draw_detections(
                    image_bgr, detections, min_size=(int(min_dim), int(min_dim)), style="purple"
                )
                plates = run_plate_stages(crops)
            st.session_state["results"] = {
                "crops": crops, "plates": plates, "vis_bgr": vis_bgr,
                "filtered": filtered, "elapsed_ms": (time.time() - t0) * 1000,
            }
            st.rerun()

    res = st.session_state.get("results")
    if not res:
        st.info("Upload a traffic image and click **Start Recognition** to see results.")
        st.markdown('<div class="footer">ANPR Vision · Computer vision university project</div>', unsafe_allow_html=True)
        return

    crops, plates = res["crops"], res["plates"]

    # ---- Results header ------------------------------------------------------
    st.markdown(
        """<div class="results-row"><h2 class="results-heading">Results</h2>
        <div class="demo-pill">Stage 1 is live (YOLOv8s) · Stages 2 &amp; 3 are demo data, not produced by a model</div></div>""",
        unsafe_allow_html=True,
    )

    # ---- Stage 1 -------------------------------------------------------------
    n_col, card_col = st.columns([1, 22])
    n_col.markdown('<div class="node">1</div>', unsafe_allow_html=True)
    with card_col, st.container(border=True):
        h1, h2, h3 = st.columns([6, 3, 2], vertical_alignment="center")
        h1.markdown(
            '<div class="stage-tag">Stage 1</div><h3 class="stage-name">Vehicle Detection</h3>'
            '<div class="stage-desc">YOLOv8s · car, bus, truck, motorcycle</div>',
            unsafe_allow_html=True,
        )
        view = h2.radio("View", ["Original", "Enhanced"], horizontal=True, label_visibility="collapsed")
        h3.markdown('<div style="text-align:right"><span class="badge">✓ Completed</span></div>', unsafe_allow_html=True)

        st.markdown(f'<img class="scene-img" src="{b64(res["vis_bgr"])}" alt="Detected vehicles"/>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="count-line"><b>{len(crops)}</b> vehicles detected</div>', unsafe_allow_html=True
        )
        cards = ""
        for c in crops:
            img = c["image"] if view == "Original" else c["enhanced_image"]
            h, w = c["image"].shape[:2]
            conf = c["confidence"]
            low = " low" if conf < 0.5 else ""
            cards += f"""<div class="vcard"><img src="{b64(img, max_w=500)}"/>
              <div class="vmeta"><div><span class="tag">{c['tag']}</span> {c['class_name']}</div>
              <div class="row"><span>Confidence</span><b class="{low}">{conf * 100:.0f}%</b></div>
              <div class="row"><span>Size</span><b>{w}×{h}px</b></div></div></div>"""
        st.markdown(f'<div class="grid grid-4">{cards}</div>', unsafe_allow_html=True)

    # ---- Stage 2 -------------------------------------------------------------
    n_col, card_col = st.columns([1, 22])
    n_col.markdown('<div class="node">2</div>', unsafe_allow_html=True)
    with card_col, st.container(border=True):
        h1, h2 = st.columns([8, 2], vertical_alignment="center")
        h1.markdown(
            '<div class="stage-tag">Stage 2</div><h3 class="stage-name">Plate Detection</h3>'
            '<div class="stage-desc">License plate located inside each vehicle crop</div>',
            unsafe_allow_html=True,
        )
        h2.markdown('<div style="text-align:right"><span class="badge">✓ Completed</span></div>', unsafe_allow_html=True)

        cards = ""
        for c, p in zip(crops, plates):
            left = f"""<img class="veh" src="{b64(c['image'], max_w=400)}"/>
              <div class="grow"><b>{c['tag']}</b><div style="color:#6B7280;font-size:.8rem">{c['class_name']}</div></div>"""
            if p["plate_img"] is not None:
                right = f"""<div style="text-align:right"><img class="plt" src="{b64(p['plate_img'], max_w=300)}"/>
                  <div style="font-size:.75rem;color:#6B7280;margin-top:4px">Confidence <b style="color:#111827">{int(p['det_conf'] * 100)}%</b></div></div>"""
            else:
                right = '<div class="noplate">⊘ No plate detected</div>'
            cards += f'<div class="pcard">{left}{right}</div>'
        st.markdown(f'<div class="grid grid-2">{cards}</div>', unsafe_allow_html=True)

    # ---- Stage 3 -------------------------------------------------------------
    n_col, card_col = st.columns([1, 22])
    n_col.markdown('<div class="node">3</div>', unsafe_allow_html=True)
    with card_col, st.container(border=True):
        h1, h2 = st.columns([8, 2], vertical_alignment="center")
        h1.markdown(
            '<div class="stage-tag">Stage 3</div><h3 class="stage-name">OCR Recognition</h3>'
            '<div class="stage-desc">Plate text read and checked against the Tunisian format</div>',
            unsafe_allow_html=True,
        )
        h2.markdown('<div style="text-align:right"><span class="badge">✓ Completed</span></div>', unsafe_allow_html=True)

        rows = ""
        for c, p in zip(crops, plates):
            if p["plate_img"] is None or p["text"] is None:
                continue
            valid = '<span class="badge">✓ Valid Tunisian format</span>' if p["valid"] else '<span class="badge pending">Invalid format</span>'
            rows += f"""<div class="ocr-row"><div class="ocr-left">
                <b style="color:#6B7280">{c['tag']}</b>
                <img src="{b64(p['plate_img'], max_w=300)}"/>
                {plate_html(*p['text'])}</div>
              <div style="text-align:right">{valid}
                <div style="font-size:.78rem;color:#6B7280;margin-top:4px">OCR confidence <b>{int(p['ocr_conf'] * 100)}%</b></div></div></div>"""
        st.markdown(rows or '<div class="noplate">No plates to read.</div>', unsafe_allow_html=True)

    st.markdown('<div class="footer">ANPR Vision · Computer vision university project</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()