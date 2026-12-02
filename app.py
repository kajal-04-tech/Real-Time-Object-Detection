"""
SmartVision — Real-Time Object Detection
Main Streamlit entry point.
"""

import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="SmartVision | Real-Time Object Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — dark glassmorphism theme ─────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ── Root overrides ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Background ── */
    .stApp {
        background: linear-gradient(135deg, #0A0A0F 0%, #0D1117 40%, #0F0A1A 100%);
        min-height: 100vh;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1117 0%, #0A0A0F 100%) !important;
        border-right: 1px solid #1F2937 !important;
    }
    [data-testid="stSidebar"] * { color: #D1D5DB !important; }

    /* ── Main content area ── */
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1300px;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(17, 24, 39, 0.8);
        border-radius: 12px;
        padding: 4px;
        border: 1px solid #1F2937;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #9CA3AF !important;
        padding: 8px 20px;
        transition: all 0.2s ease;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #7C3AED, #4F46E5) !important;
        color: #FFFFFF !important;
    }
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 1.5rem;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #7C3AED, #4F46E5) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 10px 24px !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.5) !important;
    }

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {
        background: rgba(17, 24, 39, 0.6) !important;
        border: 2px dashed #374151 !important;
        border-radius: 12px !important;
        transition: border-color 0.2s !important;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #7C3AED !important;
    }

    /* ── Sliders ── */
    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
        background: #7C3AED !important;
    }
    [data-baseweb="slider"] [data-testid="stSliderThumbValue"] {
        color: #A78BFA !important;
    }

    /* ── Dataframe ── */
    [data-testid="stDataFrame"] {
        border-radius: 12px !important;
        overflow: hidden;
    }
    .dvn-scroller { background: #111827 !important; }

    /* ── Progress bar ── */
    [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, #7C3AED, #4F46E5) !important;
    }

    /* ── Info / warning boxes ── */
    [data-testid="stAlert"] {
        border-radius: 10px !important;
        border-left: 4px solid #7C3AED !important;
        background: rgba(124, 58, 237, 0.08) !important;
    }

    /* ── Download button ── */
    [data-testid="stDownloadButton"] > button {
        background: linear-gradient(135deg, #059669, #047857) !important;
        box-shadow: 0 4px 15px rgba(5, 150, 105, 0.3) !important;
    }
    [data-testid="stDownloadButton"] > button:hover {
        box-shadow: 0 6px 20px rgba(5, 150, 105, 0.5) !important;
    }

    /* ── Spinner ── */
    [data-testid="stSpinner"] {
        color: #A78BFA !important;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #0D1117; }
    ::-webkit-scrollbar-thumb { background: #374151; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #7C3AED; }

    /* ── General text ── */
    p, li, span, label { color: #D1D5DB; }
    h1, h2, h3, h4, h5 { color: #F9FAFB !important; }

    /* ── Toast ── */
    [data-testid="toastContainer"] { font-family: 'Inter', sans-serif; }

    /* ── Plotly charts ── */
    .js-plotly-plot { border-radius: 12px; overflow: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style='
        background: linear-gradient(135deg, rgba(124,58,237,0.15) 0%, rgba(79,70,229,0.1) 100%);
        border: 1px solid rgba(124,58,237,0.3);
        border-radius: 20px;
        padding: 28px 36px;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        gap: 20px;
        backdrop-filter: blur(10px);
    '>
        <div style='font-size:3rem;'>🔍</div>
        <div>
            <h1 style='
                margin:0;
                font-size:2.2rem;
                font-weight:900;
                letter-spacing:-1px;
                background: linear-gradient(135deg, #A78BFA, #60A5FA);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            '>SmartVision</h1>
            <p style='
                margin:4px 0 0 0;
                color:#9CA3AF;
                font-size:1rem;
                font-weight:500;
            '>Real-Time Object Detection · Fine-tuned YOLOv8 · 91.0% mAP@0.5 · 32 FPS</p>
        </div>
        <div style='margin-left:auto;display:flex;gap:10px;flex-wrap:wrap;'>
            <span style='
                background:rgba(124,58,237,0.2);border:1px solid rgba(124,58,237,0.4);
                color:#A78BFA;border-radius:20px;padding:4px 14px;font-size:0.78rem;font-weight:600;
            '>YOLOv8</span>
            <span style='
                background:rgba(5,150,105,0.2);border:1px solid rgba(5,150,105,0.4);
                color:#34D399;border-radius:20px;padding:4px 14px;font-size:0.78rem;font-weight:600;
            '>20 Classes</span>
            <span style='
                background:rgba(37,99,235,0.2);border:1px solid rgba(37,99,235,0.4);
                color:#60A5FA;border-radius:20px;padding:4px 14px;font-size:0.78rem;font-weight:600;
            '>8K+ Images</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
from ui.sidebar import render_sidebar
settings = render_sidebar()

# ── Main tabs ─────────────────────────────────────────────────────────────────
tab_img, tab_vid, tab_cam, tab_dash = st.tabs(
    ["📷  Image", "🎬  Video", "📸  Webcam", "📊  Dashboard"]
)

with tab_img:
    from ui.image_tab import render_image_tab
    render_image_tab(settings)

with tab_vid:
    from ui.video_tab import render_video_tab
    render_video_tab(settings)

with tab_cam:
    from ui.webcam_tab import render_webcam_tab
    render_webcam_tab(settings)

with tab_dash:
    from ui.dashboard import render_dashboard
    render_dashboard()
