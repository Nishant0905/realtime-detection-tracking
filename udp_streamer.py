"""
udp_streamer.py — UDP video frame streamer with fragmentation.

Compresses each frame to JPEG, splits the result into chunks that fit inside
a single UDP datagram, and sends them to the configured client address.

Packet format (26-byte header)
──────────────────────────────
Offset  Size  Type     Field
  0      4    uint32   frame_id      — monotonically increasing frame counter
  4      8    double   timestamp     — time.time() when the frame was captured
 12      2    uint16   chunk_id      — index of this chunk within the frame (0-based)
 14      2    uint16   total_chunks  — total number of chunks for this frame
 16      4    uint32   payload_size  — number of payload bytes in THIS packet
 20      2    uint16   object_count  — tracked-object count (duplicated per chunk for redundancy)
 22      4    uint32   total_size    — total JPEG size (for validation on reassembly)
 26      …    bytes    payload       — raw JPEG chunk data

All multi-byte fields are packed in **network byte-order (big-endian)** using
``struct.pack("!IdHHIHI", …)``.
"""

from __future__ import annotations

import logging
import socket
import struct
import time
from typing import Optional

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)

# Header format string and derived size constant.
_HEADER_FMT = "!IdHHIHI"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)  # 26 bytes


class UDPVideoStreamer:
    """Encode and stream video frames over UDP with automatic fragmentation.

    Usage::

        streamer = UDPVideoStreamer()
        streamer.start()
        while running:
            streamer.send_frame(frame, object_count=len(objects))
        streamer.stop()
    """

    def __init__(
        self,
        target_ip: str = config.SERVER_IP,
        target_port: int = config.SERVER_PORT,
        jpeg_quality: int = config.JPEG_QUALITY,
        chunk_size: int = config.CHUNK_SIZE,
    ) -> None:
        self._target = (target_ip, target_port)
        self._jpeg_quality = jpeg_quality
        self._chunk_size = chunk_size
        self._sock: Optional[socket.socket] = None
        self._frame_id: int = 0

    # ── lifecycle ────────────────────────────────────────────────────────

    def start(self) -> None:
        """Create the UDP socket."""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Increase send buffer to reduce dropped packets on burst writes.
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024)
        except OSError:
            pass  # non-critical; OS may cap it
        logger.info("UDP streamer → %s:%d (quality=%d, chunk=%d B)",
                     *self._target, self._jpeg_quality, self._chunk_size)

    def stop(self) -> None:
        """Close the socket."""
        if self._sock:
            self._sock.close()
            self._sock = None
            logger.info("UDP streamer stopped.")

    # ── public API ───────────────────────────────────────────────────────

    def send_frame(self, frame: np.ndarray, object_count: int = 0) -> bool:
        """Encode *frame* as JPEG, fragment, and send via UDP.

        Args:
            frame:        BGR image.
            object_count: Number of currently tracked objects (sent in header).

        Returns:
            ``True`` if all chunks were sent, ``False`` on error.
        """
        if self._sock is None:
            logger.warning("Streamer not started — call .start() first.")
            return False

        # ── JPEG encode ──────────────────────────────────────────────────
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
        ok, jpeg_buf = cv2.imencode(".jpg", frame, encode_params)
        if not ok:
            logger.warning("JPEG encode failed — skipping frame %d.", self._frame_id)
            return False

        data = jpeg_buf.tobytes()
        total_size = len(data)
        timestamp = time.time()

        # ── Fragment ─────────────────────────────────────────────────────
        total_chunks = (total_size + self._chunk_size - 1) // self._chunk_size
        # Safety: total_chunks must fit in uint16 (65535).
        if total_chunks > 65535:
            logger.error("Frame too large (%d B → %d chunks). Dropping.", total_size, total_chunks)
            return False

        for chunk_id in range(total_chunks):
            start = chunk_id * self._chunk_size
            end = min(start + self._chunk_size, total_size)
            payload = data[start:end]

            header = struct.pack(
                _HEADER_FMT,
                self._frame_id,
                timestamp,
                chunk_id,
                total_chunks,
                len(payload),
                object_count,
                total_size,
            )

            try:
                self._sock.sendto(header + payload, self._target)
            except OSError as exc:
                logger.warning("sendto failed (frame %d, chunk %d/%d): %s",
                               self._frame_id, chunk_id, total_chunks, exc)
                return False

        self._frame_id += 1
        return True
