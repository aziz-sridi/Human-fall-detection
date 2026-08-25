<div align="center">
  <img src="assets/readme/icu-cover.png" alt="ICU: Every Second Counts" width="760">

  <h1>ICU Fall & Cardiac Distress Detection</h1>

  <p><strong>Real-time fall detection and hand-to-chest distress alerts for caregivers.</strong></p>

  <p>
    <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-8351A8?style=flat-square">
    <img alt="Flask 3" src="https://img.shields.io/badge/Flask-3.x-36A7E8?style=flat-square">
    <img alt="MediaPipe Pose" src="https://img.shields.io/badge/MediaPipe-Pose-8351A8?style=flat-square">
    <img alt="Status: prototype" src="https://img.shields.io/badge/status-prototype-E05252?style=flat-square">
  </p>

  <p>
    <a href="#quick-start">Quick start</a> ·
    <a href="#demo">Demo</a> ·
    <a href="#how-it-works">How it works</a>
  </p>
</div>

> [!NOTE]
> ICU is a prototype that helps caregivers notice possible emergencies sooner. Its alerts should be checked by a person.

## What it does

ICU runs as one local Flask application. It accepts a webcam, video file, or network stream and uses MediaPipe Pose to watch for two primary safety events:

1. **Fall detection:** a low, near-horizontal body position that persists across multiple frames.
2. **Possible heart-attack warning:** a hand held close to the chest for at least three seconds, treated as a visible cardiac-distress gesture.

The second signal recognizes chest-grabbing behavior. A camera cannot confirm the medical cause, so ICU reports it as possible cardiac distress and asks the caregiver to check the person.

- Live annotated MJPEG camera feed
- Temporal fall confirmation to reduce single-frame alarms
- Sustained hand-to-chest cardiac-distress detection
- Real-time dashboard events using native server-sent events
- In-memory incident timeline with timestamps and confidence estimates
- Persistent camera feed with a clear unavailable state and automatic retry
- Original caregiver-dashboard appearance, kept responsive and keyboard accessible

The current project stops at local detection and dashboard alerts. Automatic phone calls, SMS delivery, cloud storage, and caregiver accounts are future integrations.

<img src="assets/readme/dashboard.png" alt="ICU caregiver dashboard showing the camera feed" width="100%">

## Demo

The original project demonstration videos are included in the repository.

<table>
  <tr>
    <td width="50%" align="center">
      <a href="assets/demo/camera-monitoring.mp4">
        <img src="assets/readme/camera-demo.webp" alt="Camera monitoring demo" width="100%">
      </a>
      <br><strong><a href="assets/demo/camera-monitoring.mp4">▶ Camera monitoring demo</a></strong>
    </td>
    <td width="50%" align="center">
      <a href="assets/demo/fall-alert.mp4">
        <img src="assets/readme/alert-demo.webp" alt="Fall alert dashboard demo" width="100%">
      </a>
      <br><strong><a href="assets/demo/fall-alert.mp4">▶ Detection and alert demo</a></strong>
    </td>
  </tr>
</table>

GitHub may open MP4 files in a separate tab. Download the clips if your browser does not play them inline.

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins MediaPipe to the final release that provides the `solutions.pose` API used by this prototype, and pins NumPy 1.x for binary compatibility.

### 3. Run the dashboard

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). ICU connects to camera `0` by default. If the camera is missing or busy, the feed stays visible with a camera-unavailable message and retries automatically.

### 4. Choose another source

Default webcam:

```bash
python app.py --source 0
```

Recorded video:

```bash
python app.py --source assets/demo/camera-monitoring.mp4
```

RTSP or HTTP stream:

```bash
python app.py --source "rtsp://camera-host/stream"
```

Press `Ctrl+C` in the terminal to stop the monitor and release the camera.

## How it works

<img src="assets/readme/architecture.svg" alt="ICU architecture diagram" width="100%">

1. `VideoMonitor` reads frames from the configured source.
2. MediaPipe Pose estimates 33 body landmarks.
3. `assess_pose` checks torso orientation and body position for falls, then measures each wrist's distance from the chest for cardiac distress.
4. `IncidentDetector` confirms falls over 0.8 seconds and hand-to-chest gestures over 3 seconds, then applies a cooldown to duplicate events.
5. `AppState` stores the current status and recent alerts under a lock.
6. Flask serves the annotated MJPEG feed and pushes status changes through server-sent events.

The fall heuristic uses normalized landmark coordinates rather than pixel thresholds, so it is less dependent on video resolution than the original implementation.

<details>
<summary><strong>Project concept flow</strong></summary>
<br>
<img src="assets/readme/how-it-works.png" alt="How ICU works concept flow" width="760">
</details>

## Project structure

```text
.
├── app.py                         # CLI entry point
├── icu/
│   ├── __init__.py                # Flask app factory and API routes
│   ├── detection.py               # Pure, testable pose heuristics
│   ├── monitor.py                 # Capture, MediaPipe, annotation, MJPEG
│   ├── state.py                   # Thread-safe state and event broker
│   ├── static/                    # Dashboard CSS and JavaScript
│   └── templates/dashboard.html   # Caregiver dashboard
├── tests/                         # Detector and API tests
├── assets/demo/                   # Project demonstration clips
├── assets/readme/                 # README artwork and diagrams
├── notebooks/                     # Preserved early experiments
└── requirements.txt
```

## Configuration

The dashboard reads two optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `ICU_LOCATION` | `Demo room` | Human-readable monitored location |
| `ICU_EMERGENCY_CONTACTS` | `Not configured` | Caregiver-facing contact label |

PowerShell example:

```powershell
$env:ICU_LOCATION = "Living room"
$env:ICU_EMERGENCY_CONTACTS = "Primary caregiver"
python app.py
```

These values are displayed locally. Do not commit real phone numbers, home addresses, or other private data.

## API

| Method | Route | Description |
|---|---|---|
| `GET` | `/api/health` | Process and monitor health |
| `GET` | `/api/status` | Current detection snapshot |
| `GET` | `/api/alerts` | Recent alerts, newest first |
| `POST` | `/api/demo/alert` | Trigger a local `fall` or `distress` demo event |
| `DELETE` | `/api/alerts` | Clear the in-memory history |
| `GET` | `/api/events` | Server-sent event stream |
| `GET` | `/video_feed` | Annotated MJPEG feed |

Example:

```bash
curl -X POST http://127.0.0.1:5000/api/demo/alert \
  -H "Content-Type: application/json" \
  -d '{"kind":"fall"}'
```

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The detector tests use lightweight landmark fixtures and do not need a camera. The original notebook is preserved in `notebooks/` as historical experimentation, but the maintained application code lives in `icu/`.

## Detection limits

- The heuristics assume one reasonably visible person.
- Occlusion, loose clothing, low light, unusual camera angles, and mobility aids can reduce pose quality.
- A person lying down intentionally can resemble a fall.
- A real safety deployment needs representative data, calibration, measured precision and recall, privacy review, resilient delivery, authentication, audit logging, and human escalation procedures.
- The current alert history is stored in memory and resets when the app stops.

## Roadmap

- Calibrated, data-backed fall model with evaluation reports
- Multiple-person tracking and per-zone rules
- Authenticated caregiver accounts and persistent incident review
- Configurable SMS or phone provider integration with explicit consent
- Offline edge packaging for dedicated ICU camera hardware
- Privacy controls, retention policies, and encrypted event storage

---

<div align="center">
  <strong>ICU</strong><br>
  Every Second Counts
</div>
