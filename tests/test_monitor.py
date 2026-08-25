import cv2
import numpy as np

from icu.monitor import VideoMonitor
from icu.state import AppState


def test_unavailable_camera_still_produces_a_video_frame() -> None:
    state = AppState()
    monitor = VideoMonitor(state, source=99)

    monitor._show_camera_unavailable(cv2, np, "Camera unavailable", "camera")
    chunk = next(monitor.mjpeg_stream())
    jpeg = chunk.split(b"\r\n\r\n", maxsplit=1)[1].removesuffix(b"\r\n")
    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)

    assert frame.shape == (400, 800, 3)
    assert state.snapshot()["message"] == "Camera unavailable"
    assert state.snapshot()["mode"] == "camera"
