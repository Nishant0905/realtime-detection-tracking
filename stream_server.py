#!/usr/bin/env python3
"""
stream_server.py — Detection + Tracking server with UDP streaming.

Pipeline
--------
1. Capture frame from webcam / video file.
2. Resize to configured resolution.
3. Run YOLOv8 + ByteTrack (via :class:`MultiObjectTracker`).
4. Draw overlays (bboxes, IDs, trajectories, metrics).
5. Stream the annotated frame via UDP.
6. (Optionally) show a local preview window.

Usage::

    python stream_server.py                     # webcam (device 0)
    python stream_server.py --source video.mp4  # video file
    python stream_server.py --no-display        # headless (no local window)
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import sys
import time

import cv2

import config
import utils
from tracker import MultiObjectTracker
from udp_streamer import UDPVideoStreamer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("server")

# Maximum seconds to wait for the first frame from a webcam.
_WEBCAM_WARMUP_TIMEOUT = 5.0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Detection & Tracking Stream Server")
    ap.add_argument(
        "--source",
        default=None,
        help="Video source: integer for webcam index, or path to video file. "
             "Defaults to config.VIDEO_SOURCE.",
    )
    ap.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless — do not open a local preview window.",
    )
    ap.add_argument(
        "--ip",
        default=config.SERVER_IP,
        help=f"Target IP for UDP stream (default: {config.SERVER_IP}).",
    )
    ap.add_argument(
        "--port",
        type=int,
        default=config.SERVER_PORT,
        help=f"Target UDP port (default: {config.SERVER_PORT}).",
    )
    return ap.parse_args()


def _is_webcam(source) -> bool:
    """Return True if *source* is a webcam index (int) rather than a file path."""
    return isinstance(source, int)


def _open_capture(source) -> tuple[cv2.VideoCapture, bool]:
    """Open and validate a VideoCapture from *source*.

    Returns:
        (cap, is_webcam) — the capture object and whether the source is a
        live webcam (affects looping and warmup behaviour).
    """
    # Try to interpret as integer (webcam index).
    try:
        source = int(source)
    except (TypeError, ValueError):
        pass

    webcam = _is_webcam(source)

    # For file sources, verify the path exists before handing it to OpenCV.
    if not webcam and isinstance(source, str) and not os.path.isfile(source):
        logger.error("Video file not found: '%s'", source)
        logger.info("Provide a valid path, e.g.:  python stream_server.py --source demo/sample.mp4")
        sys.exit(1)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Cannot open video source: %s", source)
        if webcam and platform.system() == "Darwin":
            logger.error(
                "macOS: grant camera access to your Terminal app in\n"
                "  System Settings → Privacy & Security → Camera"
            )
        sys.exit(1)

    logger.info("Opened video source: %s", source)
    return cap, webcam


def _warmup_webcam(cap: cv2.VideoCapture) -> bool:
    """Wait for the webcam to deliver its first readable frame.

    On macOS, ``cap.isOpened()`` returns True even when the OS hasn't
    finished granting camera access.  The actual ``cap.read()`` silently
    returns ``(False, None)`` for a while.  This helper retries with
    back-off for up to ``_WEBCAM_WARMUP_TIMEOUT`` seconds.

    Returns:
        True if the camera started delivering frames, False on timeout.
    """
    logger.info("Waiting for webcam to deliver frames (up to %.0fs) …", _WEBCAM_WARMUP_TIMEOUT)
    deadline = time.time() + _WEBCAM_WARMUP_TIMEOUT
    attempt = 0
    while time.time() < deadline:
        ret, _ = cap.read()
        if ret:
            logger.info("Webcam ready (after %d warmup reads).", attempt + 1)
            return True
        attempt += 1
        time.sleep(0.2)

    logger.error(
        "Webcam did not deliver any frames within %.0fs.", _WEBCAM_WARMUP_TIMEOUT
    )
    if platform.system() == "Darwin":
        logger.error(
            "macOS: this usually means camera permission was denied.\n"
            "  → Open  System Settings → Privacy & Security → Camera\n"
            "  → Enable the toggle for your terminal app (Terminal / iTerm2 / etc.)\n"
            "  → Then re-run this script."
        )
    return False


def main() -> None:
    args = parse_args()
    source = args.source if args.source is not None else config.VIDEO_SOURCE

    # ── Components ───────────────────────────────────────────────────────
    cap, webcam = _open_capture(source)

    # On macOS the webcam may need a moment before frames arrive.
    if webcam and not _warmup_webcam(cap):
        cap.release()
        sys.exit(1)

    tracker = MultiObjectTracker()
    streamer = UDPVideoStreamer(target_ip=args.ip, target_port=args.port)
    fps_counter = utils.FPSCounter()

    streamer.start()
    logger.info("Server running — press 'q' to quit.")

    consecutive_failures = 0
    _MAX_CONSECUTIVE_FAILURES = 30  # Tolerate short bursts of bad reads

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if not webcam:
                    # Video file ended — loop back to the start.
                    logger.info("End of video file — looping.")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                # Webcam: occasional dropped frames are normal.
                consecutive_failures += 1
                if consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                    logger.error(
                        "Webcam returned %d consecutive empty frames — exiting.",
                        consecutive_failures,
                    )
                    break
                time.sleep(0.01)
                continue

            consecutive_failures = 0

            # Resize for consistent resolution and faster inference.
            frame = utils.resize_frame(frame, config.DISPLAY_WIDTH, config.DISPLAY_HEIGHT)

            # ── Detection + Tracking ────────────────────────────────────
            objects = tracker.update(frame)

            # ── Draw overlays ───────────────────────────────────────────
            tracker.draw_tracks(frame, objects)
            fps = fps_counter.tick()
            utils.draw_metrics(frame, fps=fps, object_count=len(objects))

            # ── Stream via UDP ──────────────────────────────────────────
            streamer.send_frame(frame, object_count=len(objects))

            # ── Local preview (optional) ────────────────────────────────
            if not args.no_display:
                cv2.imshow(config.WINDOW_NAME_SERVER, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    logger.info("Quit requested.")
                    break
            else:
                # Even headless, respect Ctrl-C by sleeping briefly.
                time.sleep(0.001)

    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        cap.release()
        streamer.stop()
        cv2.destroyAllWindows()
        logger.info("Server shut down.")


if __name__ == "__main__":
    main()
