"""
core/detector.py – YOLOv8 inference engine wrapper.
Wraps ultralytics YOLOv8 and exposes clean detect_* methods.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

import config


class Detector:
    """Singleton-style YOLOv8 wrapper with FPS tracking."""

    _instance: "Detector | None" = None

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, model_path: str = config.MODEL_PATH) -> None:
        from ultralytics import YOLO  # lazy import so Streamlit loads fast

        self.model = YOLO(model_path)
        self.conf  = config.CONF_THRESHOLD
        self.iou   = config.IOU_THRESHOLD
        self._fps_deque: deque[float] = deque(maxlen=30)
        self._last_ts: float = 0.0

    @classmethod
    def get(cls) -> "Detector":
        """Return cached instance (avoids reloading weights on every rerun)."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect_image(
        self,
        image: np.ndarray | Image.Image,
        conf: float | None = None,
        iou: float | None = None,
    ) -> dict[str, Any]:
        """Run inference on a single image.

        Returns:
            dict with keys: annotated_image (np.ndarray), detections (list),
            inference_ms (float), fps (float)
        """
        frame = self._to_bgr(image)
        t0 = time.perf_counter()
        results = self.model.predict(
            frame,
            conf=conf or self.conf,
            iou=iou or self.iou,
            classes=config.TARGET_CLASS_IDS,
            verbose=False,
        )
        elapsed = (time.perf_counter() - t0) * 1000  # ms

        self._tick_fps()
        annotated = self._annotate(frame, results[0])
        detections = self._parse_results(results[0])
        return {
            "annotated_image": annotated,
            "detections": detections,
            "inference_ms": elapsed,
            "fps": self.current_fps,
        }

    def detect_frame(
        self,
        frame: np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
    ) -> dict[str, Any]:
        """Single-frame inference (used for video / webcam pipelines)."""
        return self.detect_image(frame, conf=conf, iou=iou)

    # ------------------------------------------------------------------
    # FPS helpers
    # ------------------------------------------------------------------
    def _tick_fps(self) -> None:
        now = time.perf_counter()
        if self._last_ts:
            delta = now - self._last_ts
            if delta > 0:
                self._fps_deque.append(1.0 / delta)
        self._last_ts = now

    @property
    def current_fps(self) -> float:
        if not self._fps_deque:
            return 0.0
        return round(float(np.mean(self._fps_deque)), 1)

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------
    def _annotate(self, frame: np.ndarray, result: Any) -> np.ndarray:
        """Draw bounding boxes + labels on the frame."""
        annotated = frame.copy()
        if result.boxes is None or len(result.boxes) == 0:
            return annotated

        names = self.model.names  # id → class name

        for box in result.boxes:
            cls_id    = int(box.cls[0])
            cls_name  = names.get(cls_id, str(cls_id))
            conf_val  = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            color = config.CLASS_COLORS.get(cls_name, (200, 200, 200))
            # Semi-transparent fill
            overlay = annotated.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, 0.15, annotated, 0.85, 0, annotated)
            # Solid border
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label badge
            label   = f"{cls_name}  {conf_val:.0%}"
            font    = cv2.FONT_HERSHEY_DUPLEX
            fscale  = 0.55
            fthick  = 1
            (tw, th), _ = cv2.getTextSize(label, font, fscale, fthick)
            pad = 4
            badge_y1 = max(y1 - th - 2 * pad, 0)
            cv2.rectangle(
                annotated,
                (x1, badge_y1),
                (x1 + tw + 2 * pad, badge_y1 + th + 2 * pad),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + pad, badge_y1 + th + pad - 1),
                font,
                fscale,
                (15, 15, 15),
                fthick,
                cv2.LINE_AA,
            )
        return annotated

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------
    def _parse_results(self, result: Any) -> list[dict]:
        """Convert ultralytics result to list of dicts."""
        detections: list[dict] = []
        if result.boxes is None:
            return detections
        names = self.model.names
        for box in result.boxes:
            cls_id   = int(box.cls[0])
            cls_name = names.get(cls_id, str(cls_id))
            conf_val = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            detections.append(
                {
                    "class":      cls_name,
                    "confidence": conf_val,
                    "bbox":       [x1, y1, x2, y2],
                    "width":      w,
                    "height":     h,
                    "area":       w * h,
                }
            )
        return detections

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------
    @staticmethod
    def _to_bgr(image: np.ndarray | Image.Image) -> np.ndarray:
        if isinstance(image, Image.Image):
            image = np.array(image.convert("RGB"))
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        return image
