"""
config.py — Central configuration for the real-time detection & tracking system.

All tuneable parameters live here. Modify values below to adapt the system
to your hardware, network topology, or use-case.
"""

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_PATH: str = "yolov8n.pt"
"""
Path to the YOLOv8 weights file.
On first run Ultralytics will auto-download 'yolov8n.pt' (~6 MB).
Switch to 'yolov8s.pt' / 'yolov8m.pt' for higher accuracy at the cost of FPS.
"""

DETECTION_CONFIDENCE: float = 0.35
"""Minimum confidence threshold for detections to be considered."""

# ---------------------------------------------------------------------------
# Video source
# ---------------------------------------------------------------------------
VIDEO_SOURCE: int | str = 0
"""
0              — default webcam
1, 2, …        — other cameras
'video.mp4'   — path to a video file
'rtsp://…'    — RTSP stream URL
"""

# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------
TRACKER_CONFIG: str = "bytetrack.yaml"
"""
Tracker configuration file shipped with Ultralytics.
Alternatives: 'botsort.yaml'
"""

MAX_HISTORY: int = 30
"""Number of recent centre-points kept per tracked object for trajectory drawing."""

TRACK_TIMEOUT_FRAMES: int = 60
"""
Frames after which a disappeared object's trajectory history is purged.
Prevents unbounded memory growth.
"""

# ---------------------------------------------------------------------------
# Networking / UDP streaming
# ---------------------------------------------------------------------------
SERVER_IP: str = "127.0.0.1"
"""IP address the server sends frames TO (the client's listening address)."""

SERVER_PORT: int = 9999
"""UDP port the server sends frames TO."""

CLIENT_IP: str = "0.0.0.0"
"""IP address the client binds to when listening for frames."""

CLIENT_PORT: int = 9999
"""UDP port the client listens on."""

CHUNK_SIZE: int = 60000
"""
Maximum payload per UDP datagram (bytes).
UDP hard ceiling is 65507 B; we leave room for our 26-byte header.
"""

JPEG_QUALITY: int = 70
"""
JPEG encode quality (0–100). Lower → smaller packets → more FPS, less detail.
70 is a good balance for real-time streaming on localhost.
"""

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
DISPLAY_WIDTH: int = 1280
"""Width of the display / processing frame."""

DISPLAY_HEIGHT: int = 720
"""Height of the display / processing frame."""

WINDOW_NAME_SERVER: str = "Detection Server"
"""OpenCV window title on the server side."""

WINDOW_NAME_CLIENT: str = "Detection Client"
"""OpenCV window title on the client side."""

# ---------------------------------------------------------------------------
# Colours (BGR) used for visualisation
# ---------------------------------------------------------------------------
BBOX_COLOR: tuple[int, int, int] = (0, 255, 0)
TRAJECTORY_COLOR: tuple[int, int, int] = (0, 200, 255)
TEXT_COLOR: tuple[int, int, int] = (255, 255, 255)
TEXT_BG_COLOR: tuple[int, int, int] = (40, 40, 40)
METRICS_COLOR: tuple[int, int, int] = (0, 255, 200)
