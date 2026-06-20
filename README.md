# Real-Time Object Detection, Multi-Object Tracking & UDP Video Streaming

A production-quality Python system that detects objects in a live video stream, tracks them across frames with persistent IDs and trajectory visualisation, then streams the annotated feed over UDP to a separate client application.

---

## Features

| Feature | Details |
|---|---|
| **Object Detection** | YOLOv8-nano via Ultralytics — all 80 COCO classes supported |
| **Multi-Object Tracking** | ByteTrack with persistent IDs, occlusion handling, 10+ simultaneous objects |
| **Trajectory Visualisation** | Per-object polyline trails (last 30 points) drawn with `cv2.polylines` |
| **UDP Video Streaming** | JPEG-encoded frames fragmented into chunks with a 26-byte binary header |
| **Metrics Overlay** | Real-time FPS, latency (ms), and object count on both server and client |
| **Modular Architecture** | Six focused modules with clear APIs and no circular dependencies |

---

## Project Structure

```
├── config.py          # All tuneable parameters in one place
├── detector.py        # ObjectDetector — YOLOv8 wrapper
├── tracker.py         # MultiObjectTracker — ByteTrack + trajectory history
├── udp_streamer.py    # UDPVideoStreamer — JPEG encode, fragment, send
├── udp_receiver.py    # UDPVideoReceiver — receive, reassemble, decode
├── stream_server.py   # Server entry-point (capture → detect → track → stream)
├── stream_client.py   # Client entry-point (receive → display)
├── utils.py           # FPS counter, drawing helpers, frame resize
├── requirements.txt   # Python dependencies
├── assets/            # (Optional) test images, sample videos
├── models/            # (Optional) custom model weights
└── demo/              # (Optional) demo recordings, screenshots
```

---

## Installation

```bash
# 1. Clone or copy the project
cd realtime-detection-tracking

# 2. Create a virtual environment (recommended)
python3 -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Python 3.11+** is required (type-hint syntax uses `X | Y` unions).

---

## Model Download

The YOLOv8-nano weights (`yolov8n.pt`, ~6 MB) are **downloaded automatically** by Ultralytics on the first run. No manual action is needed.

To use a different model variant, update `MODEL_PATH` in `config.py`:

```python
MODEL_PATH = "yolov8s.pt"   # small — better accuracy, slower
MODEL_PATH = "yolov8m.pt"   # medium
```

---

## Running the Server

```bash
# Default webcam
python stream_server.py

# Specific webcam index
python stream_server.py --source 1

# Video file
python stream_server.py --source demo/sample.mp4

# Headless (no local preview window)
python stream_server.py --no-display

# Custom target IP/port
python stream_server.py --ip 192.168.1.100 --port 8888
```

Press **q** in the preview window or **Ctrl-C** in the terminal to stop.

---

## Running the Client

In a **separate terminal** (or machine):

```bash
python stream_client.py

# Custom bind address
python stream_client.py --ip 0.0.0.0 --port 8888
```

Press **q** to quit.

---

## Configuration

All parameters live in [`config.py`](config.py):

| Parameter | Default | Description |
|---|---|---|
| `MODEL_PATH` | `"yolov8n.pt"` | YOLOv8 weights file (auto-downloaded) |
| `DETECTION_CONFIDENCE` | `0.35` | Minimum detection confidence |
| `VIDEO_SOURCE` | `0` | Webcam index or video file path |
| `TRACKER_CONFIG` | `"bytetrack.yaml"` | Ultralytics tracker config (`bytetrack.yaml` / `botsort.yaml`) |
| `MAX_HISTORY` | `30` | Trajectory points kept per object |
| `TRACK_TIMEOUT_FRAMES` | `60` | Frames before a disappeared object's history is purged |
| `SERVER_IP` | `"127.0.0.1"` | IP the server sends frames to |
| `SERVER_PORT` | `9999` | UDP port the server sends to |
| `CLIENT_IP` | `"0.0.0.0"` | IP the client binds on |
| `CLIENT_PORT` | `9999` | UDP port the client listens on |
| `CHUNK_SIZE` | `60000` | Max payload bytes per UDP packet |
| `JPEG_QUALITY` | `70` | JPEG encode quality (0–100) |
| `DISPLAY_WIDTH` | `1280` | Processing / display width |
| `DISPLAY_HEIGHT` | `720` | Processing / display height |

---

## Packet Format

Each UDP datagram carries a **26-byte binary header** (big-endian) followed by the JPEG chunk payload:

```
Offset  Size  Type     Field
  0      4    uint32   frame_id       — monotonic frame counter
  4      8    double   timestamp      — server wall-clock (time.time())
 12      2    uint16   chunk_id       — chunk index (0-based)
 14      2    uint16   total_chunks   — chunks in this frame
 16      4    uint32   payload_size   — bytes of payload in this packet
 20      2    uint16   object_count   — tracked objects (redundant per chunk)
 22      4    uint32   total_size     — total JPEG byte-count (validation)
 26      …    bytes    payload        — raw JPEG data fragment
```

Packed with `struct.pack("!IdHHIHI", ...)`.

---

## System Design

### Why YOLOv8?

YOLOv8 from Ultralytics is the current state-of-the-art single-stage detector with an excellent speed-accuracy trade-off. The *nano* variant (`yolov8n`) runs at 30+ FPS on a modern CPU and over 100 FPS on a GPU, making it ideal for real-time use. Ultralytics also bundles tracking (ByteTrack / BoTSORT) directly into the inference API, eliminating the need for separate tracker integration.

### Why ByteTrack?

ByteTrack achieves top-tier multi-object tracking accuracy by leveraging *both* high- and low-confidence detections during the association step. This makes it robust to partial occlusion and crowded scenes. Compared to SORT, ByteTrack reduces ID switches significantly, which is critical for maintaining stable trajectory histories.

### Why UDP?

UDP is chosen over TCP because real-time video prioritises **low latency** over **reliability**. Dropping an occasional frame is far preferable to the head-of-line blocking and retransmission delays inherent in TCP. The application-layer fragmentation protocol handles the 65 507-byte UDP limit by splitting each JPEG into configurable 60 000-byte chunks, each tagged with a frame ID and sequence number. The receiver reassembles chunks, tolerates out-of-order delivery, and automatically discards stale incomplete frames.

### Challenges and Solutions

* **Packet loss** — the receiver buffers multiple in-flight frames and uses a stale-frame cleanup policy so a lost chunk only costs one frame, not a cascading stall.
* **Clock skew** — latency is computed from `time.time()` on both ends; on a single machine this is exact. Across machines, NTP synchronisation keeps the error within a few milliseconds.
* **Memory growth** — trajectory history uses fixed-length `deque`s and a timeout-based purge to prevent unbounded growth from long-running sessions.

---

## Screenshots

> Screenshots will appear here after running the system.

| Server Preview | Client Preview |
|---|---|
| ![Server](demo/server_screenshot.png) | ![Client](demo/client_screenshot.png) |

---

## License

MIT
