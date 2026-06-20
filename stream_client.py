#!/usr/bin/env python3
"""
stream_client.py — UDP video stream receiver and display client.

Receives fragmented JPEG frames sent by :mod:`stream_server`, reassembles
them, overlays client-side metrics (FPS, latency, object count), and
displays the result in an OpenCV window.

Usage::

    python stream_client.py
    python stream_client.py --port 9999
"""

from __future__ import annotations

import argparse
import logging
import time

import cv2

import config
import utils
from udp_receiver import UDPVideoReceiver

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("client")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Detection Stream Client (UDP)")
    ap.add_argument(
        "--ip",
        default=config.CLIENT_IP,
        help=f"Bind IP (default: {config.CLIENT_IP}).",
    )
    ap.add_argument(
        "--port",
        type=int,
        default=config.CLIENT_PORT,
        help=f"Bind port (default: {config.CLIENT_PORT}).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    receiver = UDPVideoReceiver(bind_ip=args.ip, bind_port=args.port)
    receiver.start()
    fps_counter = utils.FPSCounter()

    logger.info("Client running — waiting for frames (press 'q' to quit) …")

    try:
        while True:
            frame, meta = receiver.receive_frame()

            if frame is None:
                # No complete frame yet — show a waiting indicator.
                # We still call waitKey so the window stays responsive.
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                continue

            fps = fps_counter.tick()

            # ── Compute latency from server timestamp ────────────────────
            latency_ms: float | None = None
            if "timestamp" in meta:
                latency_ms = (time.time() - meta["timestamp"]) * 1000.0
                # Guard against negative values due to clock skew.
                if latency_ms < 0:
                    latency_ms = 0.0

            object_count = meta.get("object_count", 0)

            # ── Client-side HUD ──────────────────────────────────────────
            # Draw client metrics in the *bottom-left* so they don't overlap
            # the server metrics in the top-left.
            _draw_client_metrics(frame, fps, object_count, latency_ms)

            cv2.imshow(config.WINDOW_NAME_CLIENT, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("Quit requested.")
                break

    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        receiver.stop()
        cv2.destroyAllWindows()
        logger.info("Client shut down.")


def _draw_client_metrics(
    frame,
    fps: float,
    object_count: int,
    latency_ms: float | None,
) -> None:
    """Overlay client-side metrics in the bottom-left corner."""
    h = frame.shape[0]
    lines: list[str] = [
        f"Client FPS: {fps:.0f}",
        f"Objects: {object_count}",
    ]
    if latency_ms is not None:
        lines.append(f"Latency: {latency_ms:.0f} ms")

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    y_start = h - 20 - (len(lines) - 1) * 28

    for i, line in enumerate(lines):
        y = y_start + i * 28
        cv2.putText(frame, line, (12, y), font, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), font, font_scale, config.METRICS_COLOR, thickness, cv2.LINE_AA)


if __name__ == "__main__":
    main()
