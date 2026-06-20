"""
udp_receiver.py — UDP video frame receiver with chunk reassembly.

Listens for fragmented JPEG frames sent by :class:`UDPVideoStreamer`,
reassembles them, decodes the JPEG, and exposes the latest frame for display.

Design choices
--------------
* **Non-blocking receive** with a short timeout so the caller can periodically
  check for ``KeyboardInterrupt`` or window-close events.
* **Frame buffer** stores partially-received frames keyed by ``frame_id``.
* **Stale-frame cleanup** drops incomplete frames older than a configurable
  number of frame IDs to prevent unbounded memory growth.
* **Out-of-order tolerance** — chunks can arrive in any order; reassembly
  checks only that *all* chunks for a frame have been collected.
"""

from __future__ import annotations

import logging
import socket
import struct
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)

# Must match the format in udp_streamer.py.
_HEADER_FMT = "!IdHHIHI"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)

# Drop incomplete frames that are more than this many IDs behind the newest.
_STALE_FRAME_THRESHOLD = 5


@dataclass
class _PartialFrame:
    """Accumulator for chunks belonging to a single frame."""

    total_chunks: int
    total_size: int
    timestamp: float
    object_count: int
    chunks: dict[int, bytes] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return len(self.chunks) == self.total_chunks

    def assemble(self) -> bytes:
        """Return the concatenated JPEG bytes in chunk order."""
        return b"".join(self.chunks[i] for i in range(self.total_chunks))


class UDPVideoReceiver:
    """Receive, reassemble, and decode UDP-streamed video frames.

    Usage::

        receiver = UDPVideoReceiver()
        receiver.start()
        while True:
            frame, meta = receiver.receive_frame()
            if frame is not None:
                cv2.imshow("Client", frame)
    """

    def __init__(
        self,
        bind_ip: str = config.CLIENT_IP,
        bind_port: int = config.CLIENT_PORT,
    ) -> None:
        self._bind = (bind_ip, bind_port)
        self._sock: Optional[socket.socket] = None

        # frame_id → _PartialFrame
        self._buffer: dict[int, _PartialFrame] = {}
        self._latest_frame_id: int = -1

    # ── lifecycle ────────────────────────────────────────────────────────

    def start(self) -> None:
        """Bind the receiving UDP socket."""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Increase receive buffer to absorb bursts without drops.
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        except OSError:
            pass
        self._sock.bind(self._bind)
        # Non-blocking timeout — lets the main loop stay responsive.
        self._sock.settimeout(0.05)
        logger.info("UDP receiver listening on %s:%d", *self._bind)

    def stop(self) -> None:
        """Close the socket and clear buffers."""
        if self._sock:
            self._sock.close()
            self._sock = None
        self._buffer.clear()
        logger.info("UDP receiver stopped.")

    # ── public API ───────────────────────────────────────────────────────

    def receive_frame(self) -> tuple[Optional[np.ndarray], dict]:
        """Try to receive and reassemble one complete frame.

        This call will read **all available datagrams** (up to a budget)
        from the socket, then check whether any frame is now complete.

        Returns:
            (frame, metadata)  — *frame* is a decoded BGR image or ``None``
            if no complete frame is ready. *metadata* is a dict with keys
            ``timestamp``, ``object_count``, ``frame_id``.
        """
        if self._sock is None:
            return None, {}

        # Read as many waiting datagrams as possible (cap to avoid stalling).
        for _ in range(200):
            try:
                data, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                break
            except OSError as exc:
                logger.debug("recvfrom error: %s", exc)
                break

            if len(data) < _HEADER_SIZE:
                continue  # runt packet

            # Unpack header
            (
                frame_id,
                timestamp,
                chunk_id,
                total_chunks,
                payload_size,
                object_count,
                total_size,
            ) = struct.unpack(_HEADER_FMT, data[:_HEADER_SIZE])

            payload = data[_HEADER_SIZE : _HEADER_SIZE + payload_size]

            # Store chunk
            if frame_id not in self._buffer:
                self._buffer[frame_id] = _PartialFrame(
                    total_chunks=total_chunks,
                    total_size=total_size,
                    timestamp=timestamp,
                    object_count=object_count,
                )
            self._buffer[frame_id].chunks[chunk_id] = payload

            if frame_id > self._latest_frame_id:
                self._latest_frame_id = frame_id

        # Check for completed frames (prefer the newest one).
        completed_ids = sorted(
            (fid for fid, pf in self._buffer.items() if pf.complete),
            reverse=True,
        )

        if not completed_ids:
            # Purge stale incomplete frames even when nothing is ready.
            self._cleanup_stale()
            return None, {}

        # Take the newest complete frame.
        best_id = completed_ids[0]
        pf = self._buffer.pop(best_id)

        # Remove any older completed frames we skipped.
        for fid in completed_ids[1:]:
            self._buffer.pop(fid, None)

        self._cleanup_stale()

        # Decode JPEG
        jpeg_bytes = pf.assemble()
        buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)

        if frame is None:
            logger.warning("JPEG decode failed for frame %d.", best_id)
            return None, {}

        meta = {
            "timestamp": pf.timestamp,
            "object_count": pf.object_count,
            "frame_id": best_id,
        }
        return frame, meta

    # ── internals ────────────────────────────────────────────────────────

    def _cleanup_stale(self) -> None:
        """Drop incomplete frames that are too far behind the newest."""
        cutoff = self._latest_frame_id - _STALE_FRAME_THRESHOLD
        stale = [fid for fid in self._buffer if fid < cutoff]
        for fid in stale:
            del self._buffer[fid]
        if stale:
            logger.debug("Dropped %d stale partial frame(s).", len(stale))
