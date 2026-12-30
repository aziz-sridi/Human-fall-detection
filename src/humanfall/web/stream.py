"""Background worker: runs the shared Pipeline on a video source and feeds the dashboard."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ..pipeline import Pipeline, open_source
from .state import AppState

RETRY_S = 3.0          # wait between attempts to open a missing / busy camera
PEOPLE_EVERY_S = 0.5   # how often the per-person table is pushed to clients


class StreamWorker:
    def __init__(self, cfg: dict, state: AppState):
        self.cfg, self.state = cfg, state
        self.source = cfg["source"]["path"]
        self.pipe: Pipeline | None = None
        self._frame: bytes | None = None
        self._frame_cv = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="humanfall-stream", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    @property
    def run_dir(self) -> Path | None:
        # Absolute: Flask resolves relative paths against the package folder, not the working directory.
        return self.pipe.run_dir.resolve() if self.pipe else None

    # ------------------------------------------------------------------ MJPEG
    def _publish_frame(self, frame: np.ndarray) -> None:
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._frame_cv:
                self._frame = jpg.tobytes()
                self._frame_cv.notify_all()

    def mjpeg(self):
        """Yield each new frame; re-send the current one every second when idle (paused camera, video
        ended). Browsers only paint a multipart frame once the next one starts, so a lone frame never shows."""
        last = None
        while not self._stop.is_set():
            with self._frame_cv:
                self._frame_cv.wait_for(lambda: self._frame is not last or self._stop.is_set(), timeout=1.0)
                frame = self._frame
            if frame is None:
                continue
            last = frame
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"

    def _placeholder(self, text: str) -> None:
        img = np.zeros((360, 640, 3), np.uint8)
        cv2.putText(img, text, (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        self._publish_frame(img)

    # ------------------------------------------------------------------ loop
    def _run(self) -> None:
        try:
            self._loop()
        except Exception as e:  # keep the web server up and show what went wrong
            self.state.update(status="error", message=f"{type(e).__name__}: {e}")
            self._placeholder("Monitor error - see dashboard")
            raise
        finally:
            if self.pipe:
                self.pipe.close()

    def _loop(self) -> None:
        start = time.monotonic()
        while not self._stop.is_set():
            try:
                cap, live = open_source(self.source)
            except FileNotFoundError:
                self.state.update(status="offline", message=f"Video source {self.source!r} unavailable, retrying")
                self._placeholder("Camera unavailable - retrying")
                self._stop.wait(RETRY_S)
                continue
            fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if self.pipe is None:
                self.state.update(status="starting", message="Loading models")
                self.pipe = Pipeline(self.cfg, fps_in)
            self.state.update(status="monitoring", message="Monitoring", source=str(self.source))
            ended = self._consume(cap, live, fps_in, start)
            cap.release()
            if ended:  # a video file played to the end: keep the last frame and the event log
                self.state.update(status="ended", message="Video finished", people=[])
                return
            self.state.update(status="offline", message="Video source disconnected, reconnecting")

    def _consume(self, cap, live: bool, fps_in: float, start: float) -> bool:
        """Process frames until the source ends (True) or drops / stop is requested (False)."""
        pipe, next_people = self.pipe, 0.0
        file_t0, file_idx = time.monotonic(), 0
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                return not live
            if live:
                t = time.monotonic() - start
            else:  # replay files in real time, on the video's own clock
                t = pipe.frame_idx / fps_in
                delay = file_t0 + file_idx / fps_in - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                file_idx += 1
            vis, records = pipe.step(frame, t)
            self._publish_frame(vis)
            for r in records:
                if r.get("snapshot"):
                    r = dict(r, snapshot=Path(r["snapshot"]).name)
                self.state.add_event(r)
            now = time.monotonic()
            if now >= next_people:
                next_people = now + PEOPLE_EVERY_S
                self.state.update(fps=round(pipe.fps, 1), people=people_summary(pipe.monitor))
        return False


def people_summary(monitor) -> list[dict]:
    """One row per tracked person (including recently lost ones, which keep their alerts)."""
    latest = max((tr.last_seen for tr in monitor.tracks.values()), default=0.0)
    return [{"id": tid, "state": tr.state, "posture": tr.posture, "distress": tr.distress, "surface": tr.surface,
             "action": max(tr.probs, key=tr.probs.get) if tr.probs else None,
             "visible": latest - tr.last_seen < 0.5}
            for tid, tr in sorted(monitor.tracks.items())]
