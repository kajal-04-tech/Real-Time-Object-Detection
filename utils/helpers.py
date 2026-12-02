"""utils/helpers.py – File I/O and conversion helpers."""

from __future__ import annotations
import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def pil_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def bgr_ndarray_to_pil(frame: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def save_temp_video(frames: list[np.ndarray], fps: int = 20) -> Path:
    """Write frames to a temp MP4 and return the path."""
    if not frames:
        raise ValueError("No frames to save.")
    h, w = frames[0].shape[:2]
    tmp  = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    out  = cv2.VideoWriter(tmp.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()
    return Path(tmp.name)


def mb(n_bytes: int) -> float:
    return round(n_bytes / 1_048_576, 2)
