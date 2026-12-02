"""ui/sidebar.py – Left sidebar controls."""

from __future__ import annotations
import streamlit as st
import config


def render_sidebar() -> dict:
    """Render sidebar and return current settings dict."""

    with st.sidebar:
        st.markdown(
            """
            <div style='text-align:center; padding: 10px 0 20px 0;'>
                <span style='font-size:2.4rem;'>🔍</span>
                <h2 style='margin:0; color:#7C3AED; font-weight:800; letter-spacing:-1px;'>SmartVision</h2>
                <p style='margin:0; color:#9CA3AF; font-size:0.8rem; font-weight:500;'>Real-Time Object Detection</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("### ⚙️ Detection Settings")

        conf = st.slider(
            "Confidence Threshold",
            min_value=0.1,
            max_value=0.95,
            value=config.CONF_THRESHOLD,
            step=0.05,
            help="Minimum confidence score for a detection to be shown.",
        )

        iou = st.slider(
            "IoU Threshold (NMS)",
            min_value=0.1,
            max_value=0.9,
            value=config.IOU_THRESHOLD,
            step=0.05,
            help="Non-Maximum Suppression overlap threshold.",
        )

        st.markdown("---")
        st.markdown("### 🎯 Model Info")

        metrics = {
            "mAP@0.5":       f"{config.MAP_50}%",
            "mAP@0.5:0.95":  f"{config.MAP_50_95}%",
            "FPS (GPU)":     str(config.FPS_GPU),
            "Train Images":  f"{config.TRAINING_IMAGES:,}",
            "Classes":       str(config.NUM_CLASSES),
            "Epochs":        str(config.EPOCHS),
        }
        for k, v in metrics.items():
            col1, col2 = st.columns([3, 2])
            col1.markdown(f"<span style='color:#9CA3AF;font-size:0.85rem;'>{k}</span>", unsafe_allow_html=True)
            col2.markdown(f"<span style='color:#A78BFA;font-size:0.85rem;font-weight:700;'>{v}</span>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🏷️ Target Classes")
        show_classes = st.checkbox("Show all 20 categories", value=False)
        if show_classes:
            for cls in config.TARGET_CLASSES:
                color = config.CLASS_COLORS.get(cls, (200, 200, 200))
                hex_c = "#{:02x}{:02x}{:02x}".format(*color)
                st.markdown(
                    f"<span style='display:inline-block;width:10px;height:10px;"
                    f"border-radius:50%;background:{hex_c};margin-right:6px;'></span>"
                    f"<span style='font-size:0.85rem;color:#D1D5DB;'>{cls}</span>",
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        st.markdown(
            "<p style='text-align:center;font-size:0.75rem;color:#6B7280;'>"
            "Powered by YOLOv8 · Fine-tuned on 8K+ images<br>"
            "Built with Streamlit</p>",
            unsafe_allow_html=True,
        )

    return {"conf": conf, "iou": iou}
