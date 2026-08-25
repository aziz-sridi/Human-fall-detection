"""Video capture, MediaPipe pose processing, annotation, and MJPEG streaming."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

from .detection import DetectionResult, IncidentDetector
from .state import AppState


class VideoMonitor:
    def __init__(self, state: AppState, source: int | str = 0) -> None:
        self.state = state
        self.source = source
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._frame_ready = threading.Condition()
        self._jpeg: bytes | None = None
        self._sequence = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="icu-video-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)

    def mjpeg_stream(self) -> Iterator[bytes]:
        last_sequence = -1
        while not self._stop.is_set():
            with self._frame_ready:
                self._frame_ready.wait_for(
                    lambda sequence=last_sequence: (
                        self._sequence != sequence or self._stop.is_set()
                    ),
                    timeout=0.5,
                )
                jpeg = self._jpeg
                last_sequence = self._sequence
            if jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

    def _run(self) -> None:
        try:
            self._run_camera()
        except Exception as exc:  # Keep the web dashboard available when CV setup fails.
            self.state.update(
                status="offline",
                message=f"Monitor stopped: {exc}",
                monitor_running=False,
            )

    def _run_camera(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                "install dependencies with: pip install -r requirements.txt"
            ) from exc

        is_file = isinstance(self.source, str) and not self.source.startswith(
            ("rtsp://", "http://", "https://")
        )
        mode = "video" if is_file else "camera"

        try:
            import mediapipe as mp
        except ImportError:
            while not self._stop.is_set():
                self._show_camera_unavailable(cv2, np, "Detection unavailable", mode)
                self._stop.wait(5)
            return

        pose_module = mp.solutions.pose
        drawing = mp.solutions.drawing_utils

        while not self._stop.is_set():
            self._show_camera_unavailable(cv2, np, "Connecting to camera", mode)
            capture = cv2.VideoCapture(self.source)
            if not capture.isOpened():
                capture.release()
                self._show_camera_unavailable(cv2, np, "Camera unavailable", mode)
                self._stop.wait(2)
                continue

            detector = IncidentDetector()
            last_frame_at = time.monotonic()
            self.state.update(
                status="monitoring",
                message="Video source connected",
                monitor_running=True,
                mode=mode,
            )

            try:
                with pose_module.Pose(
                    min_detection_confidence=0.65,
                    min_tracking_confidence=0.65,
                    model_complexity=1,
                ) as pose:
                    while not self._stop.is_set():
                        ok, frame = capture.read()
                        if not ok:
                            if is_file:
                                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                continue
                            self._show_camera_unavailable(cv2, np, "Camera feed interrupted", mode)
                            break

                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        results = pose.process(rgb)
                        now = time.monotonic()
                        fps = 1.0 / max(now - last_frame_at, 1e-6)
                        last_frame_at = now

                        if results.pose_landmarks:
                            result = detector.update(results.pose_landmarks.landmark, now)
                            drawing.draw_landmarks(
                                frame,
                                results.pose_landmarks,
                                pose_module.POSE_CONNECTIONS,
                                drawing.DrawingSpec(
                                    color=(151, 91, 184), thickness=2, circle_radius=2
                                ),
                                drawing.DrawingSpec(color=(55, 169, 235), thickness=2),
                            )
                            self._handle_detection(result, fps)
                            _draw_status(frame, result.status, result.message, result.confidence)
                        else:
                            self.state.update(
                                status="monitoring",
                                message="Looking for a visible person",
                                confidence=0.0,
                                pose_visible=False,
                                monitor_running=True,
                                fps=round(fps, 1),
                            )
                            _draw_status(frame, "monitoring", "No pose visible", 0.0)

                        self._set_frame(_encode_jpeg(frame, cv2))
            finally:
                capture.release()

            if not self._stop.is_set() and not is_file:
                self._stop.wait(2)

        self.state.update(monitor_running=False, status="offline", message="Monitor stopped")

    def _handle_detection(self, result: DetectionResult, fps: float) -> None:
        self.state.update(
            status=result.status,
            message=result.message,
            confidence=result.confidence,
            pose_visible=True,
            monitor_running=True,
            fps=round(fps, 1),
        )
        if result.alert_kind:
            self.state.record_alert(result.alert_kind, result.message, result.confidence)

    def _set_frame(self, jpeg: bytes) -> None:
        with self._frame_ready:
            self._jpeg = jpeg
            self._sequence += 1
            self._frame_ready.notify_all()

    def _show_camera_unavailable(self, cv2: Any, np: Any, message: str, mode: str) -> None:
        frame = _camera_unavailable_frame(np, cv2, message)
        self.state.update(
            status="offline",
            message=message,
            confidence=0.0,
            pose_visible=False,
            monitor_running=False,
            mode=mode,
            fps=0.0,
        )
        self._set_frame(_encode_jpeg(frame, cv2))


def _encode_jpeg(frame: Any, cv2: Any) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    if not ok:
        raise RuntimeError("could not encode video frame")
    return encoded.tobytes()


def _draw_status(frame: Any, status: str, message: str, confidence: float) -> None:
    import cv2

    colors = {
        "monitoring": (89, 133, 53),
        "warning": (31, 143, 241),
        "emergency": (76, 56, 224),
        "offline": (113, 108, 105),
    }
    color = colors.get(status, colors["offline"])
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (width, 78), (28, 25, 49), cv2.FILLED)
    cv2.circle(frame, (30, 29), 8, color, cv2.FILLED)
    cv2.putText(
        frame,
        status.upper(),
        (50, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (242, 240, 255),
        2,
        cv2.LINE_AA,
    )
    detail = message if confidence <= 0 else f"{message}  {confidence:.0%}"
    cv2.putText(
        frame,
        detail[:72],
        (28, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (214, 218, 255),
        1,
        cv2.LINE_AA,
    )


def _camera_unavailable_frame(np: Any, cv2: Any, message: str) -> Any:
    height, width = 400, 800
    frame = np.full((height, width, 3), (28, 28, 28), dtype=np.uint8)
    cv2.putText(
        frame,
        message.upper(),
        (238, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (224, 224, 224),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Waiting for the configured video source",
        (213, 230),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (154, 154, 154),
        1,
        cv2.LINE_AA,
    )
    return frame
