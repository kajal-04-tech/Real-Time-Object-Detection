"""utils/drawing.py – Extra drawing helpers beyond detector.py."""

from __future__ import annotations
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import config


def bgr_to_pil(frame: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def draw_fps_overlay(frame: np.ndarray, fps: float) -> np.ndarray:
    """Burn an FPS counter into the top-right corner."""
    h, w = frame.shape[:2]
    label = f"FPS  {fps:.1f}"
    font  = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.65
    thick = 1
    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
    x = w - tw - 14
    y = th + 14
    # shadow
    cv2.putText(frame, label, (x + 1, y + 1), font, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
    # text
    cv2.putText(frame, label, (x, y), font, scale, (0, 255, 120), thick, cv2.LINE_AA)
    return frame


def draw_count_overlay(frame: np.ndarray, count: int) -> np.ndarray:
    """Burn a detection count badge in bottom-left."""
    label = f"Detections: {count}"
    font  = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.55
    thick = 1
    h, w  = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
    pad = 6
    cv2.rectangle(frame, (10, h - th - 2 * pad - 10), (10 + tw + 2 * pad, h - 10), (20, 20, 20), -1)
    cv2.putText(frame, label, (10 + pad, h - 10 - pad), font, scale, (200, 220, 255), thick, cv2.LINE_AA)
    return frame
