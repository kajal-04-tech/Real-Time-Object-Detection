"""ui/image_tab.py – Image detection tab."""

from __future__ import annotations
import io
import time
from collections import Counter

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import config
from core.detector import Detector
from utils.helpers import bgr_ndarray_to_pil, pil_to_bytes


def render_image_tab(settings: dict) -> None:
    st.markdown(
        "<h3 style='color:#E5E7EB;margin-top:0;'>📷 Image Detection</h3>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='color:#9CA3AF;'>Upload an image or use a sample — bounding boxes, "
        "class labels and confidence scores will be overlaid instantly.</p>",
        unsafe_allow_html=True,
    )

    # ── Upload or sample ─────────────────────────────────────────────
    col_up, col_samp = st.columns([3, 1])

    with col_up:
        uploaded = st.file_uploader(
            "Upload image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
        )

    with col_samp:
        use_sample = st.button("🖼️ Use Sample", use_container_width=True)

    image_pil: Image.Image | None = None

    if use_sample:
        # Fetch a royalty-free CC0 image from picsum
        import urllib.request
        url = "https://picsum.photos/seed/city/800/600"
        try:
            with urllib.request.urlopen(url, timeout=6) as r:
                image_pil = Image.open(io.BytesIO(r.read())).convert("RGB")
            st.toast("Sample image loaded!", icon="✅")
        except Exception:
            st.warning("Could not load sample image. Please upload one manually.")

    if uploaded is not None:
        image_pil = Image.open(uploaded).convert("RGB")

    if image_pil is None:
        _render_drop_hint()
        return

    # ── Run detection ─────────────────────────────────────────────────
    detector = Detector.get()
    with st.spinner("Running YOLOv8 inference…"):
        result = detector.detect_image(image_pil, conf=settings["conf"], iou=settings["iou"])

    annotated_bgr = result["annotated_image"]
    detections    = result["detections"]
    inf_ms        = result["inference_ms"]

    annotated_pil = bgr_ndarray_to_pil(annotated_bgr)
    orig_arr      = np.array(image_pil)

    # ── Metrics row ───────────────────────────────────────────────────
    _render_metrics_row(detections, inf_ms, image_pil.size)

    # ── Side-by-side comparison ───────────────────────────────────────
    st.markdown("#### Comparison")
    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.markdown("<p style='text-align:center;color:#9CA3AF;font-size:0.85rem;'>Original</p>", unsafe_allow_html=True)
        st.image(orig_arr, use_container_width=True)
    with col_ann:
        st.markdown("<p style='text-align:center;color:#9CA3AF;font-size:0.85rem;'>Detected</p>", unsafe_allow_html=True)
        st.image(annotated_pil, use_container_width=True)

    # ── Detection table ───────────────────────────────────────────────
    if detections:
        st.markdown("#### Detection Results")
        _render_detection_table(detections)
        _render_confidence_chart(detections)

    # ── Download ──────────────────────────────────────────────────────
    st.markdown("#### Download")
    out_bytes = pil_to_bytes(annotated_pil, "PNG")
    st.download_button(
        label="⬇️ Download Annotated Image",
        data=out_bytes,
        file_name="smartvision_result.png",
        mime="image/png",
        use_container_width=True,
    )


# ── Helpers ──────────────────────────────────────────────────────────────────

def _render_drop_hint() -> None:
    st.markdown(
        """
        <div style='
            border: 2px dashed #374151;
            border-radius: 16px;
            padding: 60px 30px;
            text-align: center;
            background: rgba(124,58,237,0.04);
            margin-top: 20px;
        '>
            <div style='font-size:3rem;'>🖼️</div>
            <h4 style='color:#D1D5DB; margin:10px 0 6px 0;'>Drop your image here</h4>
            <p style='color:#6B7280; font-size:0.9rem;'>
                Supports JPG · PNG · WebP · BMP<br>
                YOLOv8 will detect across 20 object categories
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_metrics_row(detections: list, inf_ms: float, size: tuple) -> None:
    c1, c2, c3, c4 = st.columns(4)
    classes = list({d["class"] for d in detections})

    with c1:
        _metric_card("Objects Found", str(len(detections)), "🎯")
    with c2:
        _metric_card("Unique Classes", str(len(classes)), "🏷️")
    with c3:
        _metric_card("Inference", f"{inf_ms:.1f} ms", "⚡")
    with c4:
        avg_conf = (
            sum(d["confidence"] for d in detections) / len(detections)
            if detections else 0.0
        )
        _metric_card("Avg Confidence", f"{avg_conf:.0%}", "📊")


def _metric_card(title: str, value: str, icon: str) -> None:
    st.markdown(
        f"""
        <div style='
            background: linear-gradient(135deg, #1F2937 0%, #111827 100%);
            border: 1px solid #374151;
            border-radius: 12px;
            padding: 16px;
            text-align: center;
            margin-bottom: 8px;
        '>
            <div style='font-size:1.5rem;'>{icon}</div>
            <div style='color:#A78BFA; font-size:1.4rem; font-weight:800; line-height:1.2;'>{value}</div>
            <div style='color:#6B7280; font-size:0.75rem; margin-top:4px;'>{title}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_detection_table(detections: list) -> None:
    import pandas as pd

    rows = []
    for i, d in enumerate(detections, 1):
        color = config.CLASS_COLORS.get(d["class"], (200, 200, 200))
        hex_c = "#{:02x}{:02x}{:02x}".format(*color)
        rows.append(
            {
                "#": i,
                "Class": d["class"],
                "Confidence": f"{d['confidence']:.1%}",
                "BBox (x1,y1,x2,y2)": f"({d['bbox'][0]}, {d['bbox'][1]}, {d['bbox'][2]}, {d['bbox'][3]})",
                "Size (WxH)": f"{d['width']}×{d['height']}",
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_confidence_chart(detections: list) -> None:
    if not detections:
        return

    counter = Counter(d["class"] for d in detections)
    classes = list(counter.keys())
    counts  = list(counter.values())
    colors  = [
        "#{:02x}{:02x}{:02x}".format(*config.CLASS_COLORS.get(c, (160, 160, 160)))
        for c in classes
    ]

    fig = go.Figure(
        go.Bar(
            x=classes,
            y=counts,
            marker_color=colors,
            text=counts,
            textposition="outside",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#D1D5DB",
        title={"text": "Detection Count by Class", "font": {"size": 14}},
        xaxis={"gridcolor": "#1F2937", "tickfont": {"size": 11}},
        yaxis={"gridcolor": "#1F2937"},
        margin={"t": 40, "b": 10, "l": 10, "r": 10},
        height=260,
    )
    st.plotly_chart(fig, use_container_width=True)
