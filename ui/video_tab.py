"""ui/video_tab.py – Video detection tab."""

from __future__ import annotations
import tempfile
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import config
from core.detector import Detector
from utils.helpers import save_temp_video


def render_video_tab(settings: dict) -> None:
    st.markdown(
        "<h3 style='color:#E5E7EB;margin-top:0;'>🎬 Video Detection</h3>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='color:#9CA3AF;'>Upload a video clip — SmartVision processes every frame "
        "and overlays bounding boxes with class labels in real time.</p>",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        label_visibility="collapsed",
    )

    if uploaded is None:
        _render_drop_hint()
        return

    # Save upload to tmp file so OpenCV can read it
    suffix = Path(uploaded.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps      = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    st.markdown(
        f"<p style='color:#6B7280;font-size:0.85rem;'>📹 {uploaded.name} &nbsp;·&nbsp; "
        f"{w}×{h} &nbsp;·&nbsp; {total_frames} frames &nbsp;·&nbsp; {src_fps:.0f} FPS</p>",
        unsafe_allow_html=True,
    )

    max_frames = st.slider(
        "Max frames to process",
        min_value=10,
        max_value=min(total_frames, 300),
        value=min(total_frames, 120),
        step=10,
        help="Limit frames for speed; increase for full video.",
    )

    if not st.button("▶️ Run Detection on Video", use_container_width=True):
        return

    # ── Process frames ────────────────────────────────────────────────
    detector = Detector.get()
    cap      = cv2.VideoCapture(tmp_path)
    annotated_frames: list[np.ndarray] = []
    det_counts: list[int] = []
    inf_times: list[float] = []

    progress = st.progress(0, text="Processing frames…")
    frame_ph  = st.empty()

    for i in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break
        result = detector.detect_frame(frame, conf=settings["conf"], iou=settings["iou"])
        ann    = result["annotated_image"]
        annotated_frames.append(ann)
        det_counts.append(len(result["detections"]))
        inf_times.append(result["inference_ms"])

        # Preview every 5th frame
        if i % 5 == 0:
            rgb_preview = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
            frame_ph.image(rgb_preview, caption=f"Frame {i+1}/{max_frames}", use_container_width=True)

        progress.progress((i + 1) / max_frames, text=f"Frame {i+1} / {max_frames}")

    cap.release()
    progress.empty()
    frame_ph.empty()

    if not annotated_frames:
        st.warning("No frames could be processed.")
        return

    # ── Summary metrics ───────────────────────────────────────────────
    avg_det = sum(det_counts) / len(det_counts)
    avg_ms  = sum(inf_times) / len(inf_times)
    c1, c2, c3, c4 = st.columns(4)
    with c1:  _vmetric("Frames Processed", str(len(annotated_frames)), "🎞️")
    with c2:  _vmetric("Avg Detections/Frame", f"{avg_det:.1f}", "🎯")
    with c3:  _vmetric("Avg Inference", f"{avg_ms:.1f} ms", "⚡")
    with c4:  _vmetric("Live FPS", f"{1000/avg_ms:.1f}", "🚀")

    # ── Per-frame chart ───────────────────────────────────────────────
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=det_counts,
        mode="lines+markers",
        line={"color": "#7C3AED", "width": 2},
        marker={"size": 4},
        fill="tozeroy",
        fillcolor="rgba(124,58,237,0.15)",
        name="Detections",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#D1D5DB",
        title={"text": "Detections per Frame", "font": {"size": 14}},
        xaxis={"title": "Frame", "gridcolor": "#1F2937"},
        yaxis={"title": "Count", "gridcolor": "#1F2937"},
        height=240,
        margin={"t": 40, "b": 10, "l": 10, "r": 10},
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Save & download ───────────────────────────────────────────────
    out_path = save_temp_video(annotated_frames, fps=int(src_fps))
    with open(out_path, "rb") as f:
        st.download_button(
            "⬇️ Download Annotated Video",
            data=f,
            file_name="smartvision_video.mp4",
            mime="video/mp4",
            use_container_width=True,
        )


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
            <div style='font-size:3rem;'>🎬</div>
            <h4 style='color:#D1D5DB; margin:10px 0 6px 0;'>Drop your video here</h4>
            <p style='color:#6B7280; font-size:0.9rem;'>
                Supports MP4 · AVI · MOV · MKV<br>
                Frame-by-frame YOLOv8 inference with progress tracking
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _vmetric(title: str, value: str, icon: str) -> None:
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
            <div style='color:#34D399; font-size:1.4rem; font-weight:800; line-height:1.2;'>{value}</div>
            <div style='color:#6B7280; font-size:0.75rem; margin-top:4px;'>{title}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
