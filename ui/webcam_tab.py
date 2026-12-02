"""ui/webcam_tab.py – Real-time webcam detection via streamlit-webrtc."""

from __future__ import annotations
import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

import config
from core.detector import Detector
from utils.drawing import draw_fps_overlay, draw_count_overlay


# Public STUN servers (no auth needed for local use)
RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


class YOLOVideoProcessor(VideoProcessorBase):
    """streamlit-webrtc video processor that runs YOLOv8 on each frame."""

    conf: float = config.CONF_THRESHOLD
    iou: float  = config.IOU_THRESHOLD

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        detector = Detector.get()
        result   = detector.detect_frame(img, conf=self.conf, iou=self.iou)
        ann      = result["annotated_image"]

        # Overlay FPS + detection count
        draw_fps_overlay(ann, result["fps"])
        draw_count_overlay(ann, len(result["detections"]))

        return av.VideoFrame.from_ndarray(ann, format="bgr24")


def render_webcam_tab(settings: dict) -> None:
    st.markdown(
        "<h3 style='color:#E5E7EB;margin-top:0;'>📸 Webcam Detection</h3>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='color:#9CA3AF;'>Stream from your webcam — YOLOv8 runs on every frame "
        "with live FPS display. Click <b>Start</b> and allow camera access.</p>",
        unsafe_allow_html=True,
    )

    col_info, col_tips = st.columns([2, 1])
    with col_info:
        st.info(
            "💡 **How to use**: Click **START** below → Allow camera access in your browser "
            "→ See real-time detections with bounding boxes and FPS counter.",
            icon=None,
        )
    with col_tips:
        st.markdown(
            """
            <div style='background:#1F2937;border-radius:10px;padding:14px;font-size:0.82rem;color:#9CA3AF;'>
            <b style='color:#A78BFA;'>Tips</b><br>
            • Good lighting improves accuracy<br>
            • Hold objects within 2m<br>
            • 20 classes supported
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Sync thresholds into processor
    ctx = webrtc_streamer(
        key="smartvision-webcam",
        video_processor_factory=YOLOVideoProcessor,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if ctx.video_processor:
        ctx.video_processor.conf = settings["conf"]
        ctx.video_processor.iou  = settings["iou"]

    # Status legend
    st.markdown("---")
    st.markdown("#### 🏷️ Detection Color Legend")
    cols = st.columns(5)
    for i, cls in enumerate(config.TARGET_CLASSES):
        color  = config.CLASS_COLORS.get(cls, (200, 200, 200))
        hex_c  = "#{:02x}{:02x}{:02x}".format(*color)
        col    = cols[i % 5]
        col.markdown(
            f"<div style='display:flex;align-items:center;gap:6px;margin:4px 0;'>"
            f"<div style='width:12px;height:12px;border-radius:3px;background:{hex_c};flex-shrink:0;'></div>"
            f"<span style='font-size:0.78rem;color:#D1D5DB;'>{cls}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
