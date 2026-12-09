"""Interactive demo: detect licence plates and blur them.

    streamlit run app/demo.py                      # upload your own images
    PLATE_SAMPLES=path/to/images streamlit run app/demo.py   # also offer a sample gallery
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anonymize import adaptive_kernel, blur_boxes  # noqa: E402

st.set_page_config(page_title="Licence Plate Privacy Blurring", page_icon="🔒", layout="wide")


@st.cache_resource
def load_model(path: str) -> YOLO:
    m = YOLO(path)
    m.predict(np.zeros((640, 640, 3), np.uint8), verbose=False)  # warm-up so the first timing is honest
    return m


def draw_boxes(img, boxes, confs):
    out = img.copy()
    for (x1, y1, x2, y2), c in zip(boxes, confs):
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, (0, 200, 255), 3)
        cv2.putText(out, f"plate {c:.2f}", (p1[0], max(18, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    return out


with st.sidebar:
    st.header("Settings")
    conf = st.slider("Detection threshold", 0.05, 0.90, 0.10, 0.05,
                     help="Low on purpose: a missed plate is a privacy leak, an extra blur is cosmetic.")
    st.caption("0.10 is the deployed setting (recall about 0.94). 0.42 is the F1-optimal point.")
    weights = os.getenv("PLATE_WEIGHTS", str(ROOT / "weights" / "best.pt"))
    st.divider()
    st.caption("YOLOv8n fine-tuned on 22k images · 3.0M params · test mAP@50 0.901")

st.markdown("### Licence Plate Privacy Blurring")
st.caption("YOLOv8n finds every plate, then a size-adaptive Gaussian blur makes it unreadable.")

model = load_model(weights)
samples_dir = os.getenv("PLATE_SAMPLES")
samples = sorted(Path(samples_dir).glob("*.jpg")) if samples_dir else []

src_tab = st.radio("Image source", ["Sample gallery", "Upload"] if samples else ["Upload"], horizontal=True)
img = None
if src_tab == "Sample gallery":
    name = st.selectbox("Sample", [p.name for p in samples])
    img = cv2.imread(str(Path(samples_dir) / name))
else:
    up = st.file_uploader("Image with vehicles", type=["jpg", "jpeg", "png"])
    if up:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)

if img is not None:
    t0 = time.perf_counter()
    r = model.predict(img, conf=conf, imgsz=640, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    boxes, confs = r.boxes.xyxy.tolist(), r.boxes.conf.tolist()
    blurred = img.copy()
    n = blur_boxes(blurred, boxes)

    m1, m2, m3 = st.columns(3)
    m1.metric("Plates blurred", n)
    m2.metric("Inference (CPU)", f"{ms:.0f} ms")
    m3.metric("Blur kernel per plate (px)", ", ".join(str(adaptive_kernel(int(b[2] - b[0]))) for b in boxes) or "none")
    a, b = st.columns(2)
    a.image(cv2.cvtColor(draw_boxes(img, boxes, confs), cv2.COLOR_BGR2RGB), caption="Detections", use_container_width=True)
    b.image(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB), caption="Anonymised output", use_container_width=True)
    if boxes:
        st.markdown("**Close-up: each plate before and after**")
        cols = st.columns(min(4, len(boxes)) * 2)
        h, w = img.shape[:2]
        for i, (x1, y1, x2, y2) in enumerate(boxes[:4]):
            pad = int(0.25 * (x2 - x1))
            ys, ye, xs, xe = max(0, int(y1) - pad), min(h, int(y2) + pad), max(0, int(x1) - pad), min(w, int(x2) + pad)
            cols[2 * i].image(cv2.cvtColor(img[ys:ye, xs:xe], cv2.COLOR_BGR2RGB), caption=f"before ({confs[i]:.2f})", use_container_width=True)
            cols[2 * i + 1].image(cv2.cvtColor(blurred[ys:ye, xs:xe], cv2.COLOR_BGR2RGB), caption="after", use_container_width=True)
