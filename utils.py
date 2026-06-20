"""
utils.py — Shared drawing and metric helpers.

Keeps visualisation logic out of the main server / client loops and ensures
a consistent look across both endpoints.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Sequence

import cv2
import numpy as np

import config


# ── FPS counter ──────────────────────────────────────────────────────────────

class FPSCounter:
    """Exponentially-smoothed FPS estimator.

    Uses a sliding window of recent frame timestamps for a stable read-out
    that doesn't flicker every frame.
    """

    def __init__(self, window: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        """Record the current time and return the smoothed FPS."""
        now = time.time()
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


# ── Drawing helpers ──────────────────────────────────────────────────────────

def draw_bbox(
    frame: np.ndarray,
    bbox: Sequence[int],
    label: str,
    color: tuple[int, int, int] = config.BBOX_COLOR,
) -> None:
    """Draw a bounding box with a filled label background.

    Args:
        frame:  Image to draw on (modified in-place).
        bbox:   (x1, y1, x2, y2) pixel coordinates.
        label:  Text rendered above the box (e.g. "Person 0.91").
        color:  BGR colour for the box edge.
    """
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Label background
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    cv2.rectangle(
        frame,
        (x1, y1 - th - baseline - 6),
        (x1 + tw + 4, y1),
        config.TEXT_BG_COLOR,
        cv2.FILLED,
    )
    cv2.putText(
        frame, label, (x1 + 2, y1 - baseline - 3),
        font, font_scale, config.TEXT_COLOR, thickness, cv2.LINE_AA,
    )


def draw_trajectory(
    frame: np.ndarray,
    points: Sequence[tuple[int, int]],
    color: tuple[int, int, int] = config.TRAJECTORY_COLOR,
) -> None:
    """Draw a polyline trajectory from a list of centre-points.

    Uses anti-aliased lines with slight thickness for visibility.
    """
    if len(points) < 2:
        return
    pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)


def draw_track_id(
    frame: np.ndarray,
    track_id: int,
    position: tuple[int, int],
) -> None:
    """Render 'ID: <n>' near *position*."""
    label = f"ID: {track_id}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    x, y = position
    cv2.rectangle(
        frame,
        (x, y - th - baseline - 4),
        (x + tw + 4, y),
        config.TEXT_BG_COLOR,
        cv2.FILLED,
    )
    cv2.putText(
        frame, label, (x + 2, y - baseline - 2),
        font, font_scale, (100, 255, 255), thickness, cv2.LINE_AA,
    )


def draw_metrics(
    frame: np.ndarray,
    fps: float,
    object_count: int,
    latency_ms: float | None = None,
) -> None:
    """Render an FPS / object-count / latency HUD in the top-left corner."""
    lines: list[str] = [
        f"FPS: {fps:.0f}",
        f"Objects: {object_count}",
    ]
    if latency_ms is not None:
        lines.append(f"Latency: {latency_ms:.0f} ms")

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    y_offset = 30
    for i, line in enumerate(lines):
        y = y_offset + i * 28
        # Drop-shadow for readability on any background
        cv2.putText(frame, line, (12, y), font, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), font, font_scale, config.METRICS_COLOR, thickness, cv2.LINE_AA)


def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize *frame* only when its dimensions differ from the target.

    Skipping the resize when unnecessary avoids an expensive copy.
    """
    h, w = frame.shape[:2]
    if w == width and h == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
