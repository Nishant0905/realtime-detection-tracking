"""
tracker.py — Multi-object tracking with ByteTrack via the Ultralytics API.

Uses YOLO's built-in ``.track()`` method which delegates to ByteTrack (or
BoTSORT) under the hood.  This gives us persistent object IDs, occlusion
handling, and re-identification — all without manual tracker wiring.
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

import config
import utils

logger = logging.getLogger(__name__)


# ── Tracked object ───────────────────────────────────────────────────────────

@dataclass(slots=True)
class TrackedObject:
    """Represents one tracked object in the current frame."""

    track_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    centre: tuple[int, int]


# ── Tracker ──────────────────────────────────────────────────────────────────

class MultiObjectTracker:
    """Real-time multi-object tracker built on top of Ultralytics + ByteTrack.

    Key design decisions
    --------------------
    * **Single ``update()`` call** — detection *and* tracking happen inside
      ``model.track()`` so we avoid a separate detection → association step.
    * **Trajectory history** stored as ``deque(maxlen=MAX_HISTORY)`` — this
      naturally caps memory per object.
    * **Stale-history cleanup** — if an object disappears for longer than
      ``TRACK_TIMEOUT_FRAMES`` frames, its trajectory is purged.
    """

    def __init__(
        self,
        model_path: str = config.MODEL_PATH,
        tracker_config: str = config.TRACKER_CONFIG,
    ) -> None:
        self._model_path = model_path
        self._tracker_config = tracker_config
        self._model = None  # lazy-loaded

        # track_id → deque of (cx, cy)
        self._track_history: dict[int, deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=config.MAX_HISTORY)
        )
        # track_id → frames since last seen (for cleanup)
        self._last_seen: dict[int, int] = defaultdict(int)
        self._frame_count: int = 0

        self._class_names: dict[int, str] = {}

    # ── public API ───────────────────────────────────────────────────────

    def load_model(self) -> None:
        """Load the YOLO model used for tracking."""
        try:
            from ultralytics import YOLO

            logger.info("Tracker: loading model '%s' …", self._model_path)
            self._model = YOLO(self._model_path)
            self._class_names = self._model.names
            logger.info("Tracker: model ready.")
        except Exception as exc:
            logger.error("Tracker: model load failed: %s", exc)
            raise RuntimeError(f"Tracker model load failed: {exc}") from exc

    def update(self, frame: np.ndarray) -> list[TrackedObject]:
        """Run detection + tracking on *frame*.

        Returns:
            List of :class:`TrackedObject` instances visible in this frame.
        """
        if self._model is None:
            self.load_model()

        self._frame_count += 1

        # `persist=True` tells Ultralytics to maintain tracker state across
        # calls — essential for persistent IDs.
        results = self._model.track(
            frame,
            conf=config.DETECTION_CONFIDENCE,
            tracker=self._tracker_config,
            persist=True,
            verbose=False,
        )

        tracked_objects: list[TrackedObject] = []
        active_ids: set[int] = set()

        for result in results:
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                continue

            ids = boxes.id.cpu().numpy().astype(int)
            xyxys = boxes.xyxy.cpu().numpy().astype(int)
            clss = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()

            for track_id, xyxy, cls_id, conf in zip(ids, xyxys, clss, confs):
                track_id = int(track_id)
                x1, y1, x2, y2 = xyxy
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cls_name = self._class_names.get(int(cls_id), f"class_{cls_id}")

                # Update trajectory history
                self._track_history[track_id].append((int(cx), int(cy)))
                self._last_seen[track_id] = self._frame_count
                active_ids.add(track_id)

                tracked_objects.append(
                    TrackedObject(
                        track_id=track_id,
                        class_name=cls_name,
                        confidence=float(conf),
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                        centre=(int(cx), int(cy)),
                    )
                )

        # Purge stale trajectories to prevent unbounded memory growth.
        self._cleanup_stale_tracks(active_ids)

        return tracked_objects

    def draw_tracks(self, frame: np.ndarray, objects: list[TrackedObject]) -> np.ndarray:
        """Draw bounding boxes, labels, IDs, and trajectories onto *frame*.

        Modifies *frame* in-place and also returns it for convenience.
        """
        for obj in objects:
            # Bounding box + label
            label = f"{obj.class_name} {obj.confidence:.2f}"
            utils.draw_bbox(frame, obj.bbox, label)

            # Track ID tag
            utils.draw_track_id(frame, obj.track_id, (obj.bbox[0], obj.bbox[3] + 20))

            # Trajectory polyline
            history = self._track_history.get(obj.track_id)
            if history:
                utils.draw_trajectory(frame, list(history))

        return frame

    @property
    def track_history(self) -> dict[int, deque[tuple[int, int]]]:
        """Current trajectory histories (read-only view)."""
        return dict(self._track_history)

    @property
    def object_count(self) -> int:
        """Number of objects currently being tracked."""
        # Only count objects seen in the last few frames.
        cutoff = self._frame_count - 2
        return sum(1 for v in self._last_seen.values() if v >= cutoff)

    # ── internals ────────────────────────────────────────────────────────

    def _cleanup_stale_tracks(self, active_ids: set[int]) -> None:
        """Remove trajectory history for objects that have been gone too long."""
        stale = [
            tid
            for tid, last in self._last_seen.items()
            if tid not in active_ids
            and (self._frame_count - last) > config.TRACK_TIMEOUT_FRAMES
        ]
        for tid in stale:
            del self._track_history[tid]
            del self._last_seen[tid]
        if stale:
            logger.debug("Purged %d stale track(s).", len(stale))
