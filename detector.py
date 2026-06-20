"""
detector.py — YOLOv8 object detection wrapper.

Encapsulates model loading, inference, and result parsing into a clean API
consumed by the tracker and server modules.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np

import config

logger = logging.getLogger(__name__)


# ── Structured detection result ──────────────────────────────────────────────

@dataclass(slots=True)
class Detection:
    """Single detection returned by :class:`ObjectDetector`."""

    bbox: tuple[int, int, int, int]   # (x1, y1, x2, y2)
    class_id: int
    class_name: str
    confidence: float


# ── Detector ─────────────────────────────────────────────────────────────────

class ObjectDetector:
    """Thin wrapper around Ultralytics YOLOv8.

    Responsibilities
    ----------------
    * Load the YOLO model once (auto-downloads weights on first run).
    * Run inference on a single frame.
    * Return a list of :class:`Detection` objects.

    Performance notes
    -----------------
    * ``yolov8n`` is the *nano* variant — fastest in the family.
    * We keep ``verbose=False`` to suppress per-frame logs from Ultralytics.
    * The model is loaded to the best available device automatically by
      Ultralytics (CUDA → MPS → CPU).
    """

    def __init__(self, model_path: str = config.MODEL_PATH) -> None:
        self._model_path = model_path
        self._model = None  # lazy-loaded
        self._class_names: dict[int, str] = {}

    # ── public API ───────────────────────────────────────────────────────

    def load_model(self) -> None:
        """Load (or download) the YOLO model.

        Raises:
            RuntimeError: If the model file cannot be loaded.
        """
        try:
            from ultralytics import YOLO  # deferred import for fast startup

            logger.info("Loading model '%s' …", self._model_path)
            self._model = YOLO(self._model_path)
            self._class_names = self._model.names  # {0: 'person', 1: 'bicycle', …}
            logger.info(
                "Model loaded — %d classes available.", len(self._class_names)
            )
        except Exception as exc:
            logger.error("Failed to load model '%s': %s", self._model_path, exc)
            raise RuntimeError(f"Model load failed: {exc}") from exc

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on *frame* and return structured results.

        Args:
            frame: BGR image (OpenCV format).

        Returns:
            A list of :class:`Detection` instances, sorted by confidence
            (highest first). Only detections above
            ``config.DETECTION_CONFIDENCE`` are included.
        """
        if self._model is None:
            self.load_model()

        # `verbose=False` silences Ultralytics per-frame logging.
        results = self._model(
            frame,
            conf=config.DETECTION_CONFIDENCE,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                cls_name = self._class_names.get(cls_id, f"class_{cls_id}")
                detections.append(
                    Detection(
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                    )
                )

        # Highest confidence first — useful when we need to cap draw count.
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    @property
    def class_names(self) -> dict[int, str]:
        """Mapping from class-id → human-readable name (e.g. ``{0: 'person'}``)."""
        return dict(self._class_names)
