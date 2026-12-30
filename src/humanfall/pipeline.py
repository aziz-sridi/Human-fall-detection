"""Frame loop: read source -> pose+tracking -> context -> monitor -> events/overlay/outputs."""
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from .context import SceneContext
from .monitor import CRITICAL, Event, FallMonitor
from .tracking import PoseTracker
from .visualize import draw

LEVEL_COLOR = {"info": "\033[37m", "warning": "\033[33m", "critical": "\033[91m"}


def open_source(path):
    src = int(path) if isinstance(path, int) or str(path).isdigit() else str(path)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video source {path!r}")
    live = isinstance(src, int) or src.startswith(("rtsp://", "http://", "https://"))
    return cap, live


def _load_recognizer(cfg: dict):
    mcfg = cfg.get("action_model") or {}
    if not mcfg.get("enabled"):
        return None
    weights = Path(mcfg["weights"])
    if not weights.is_file():
        print(f"Action model {weights} not found: using rule-based fall detection")
        return None
    import torch
    meta = torch.load(weights, map_location="cpu", weights_only=False)["meta"]
    if meta.get("input") == "video":
        from .video_model import VideoRecognizer
        rec = VideoRecognizer(str(weights), cfg["device"])
    else:
        from .action_model import ActionRecognizer
        rec = ActionRecognizer(str(weights), cfg["device"], cfg["fall"]["kpt_conf"])
    print(f"Action model: {meta['arch']} ({weights})")
    return rec


class Pipeline:
    """Models + per-person state for one video stream, and the run directory it writes to."""

    def __init__(self, cfg: dict, fps_in: float = 30.0):
        self.cfg, self.fps_in = cfg, fps_in
        self.out_cfg = cfg["output"]
        self.crop = cfg["source"].get("crop")
        self.run_dir = Path(self.out_cfg["dir"]) / (self.out_cfg.get("name") or datetime.now().strftime("%Y%m%d-%H%M%S"))
        (self.run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

        self.tracker = PoseTracker(cfg)
        self.context = SceneContext(cfg)
        self.recognizer = _load_recognizer(cfg)
        self.monitor = FallMonitor(cfg, self.context, self.recognizer)
        self.kpt_conf = cfg["fall"]["kpt_conf"]
        self.writer = None
        self.events_file = (self.run_dir / "events.jsonl").open("w", encoding="utf-8")
        self.frame_idx, self.fps = 0, 0.0

    def step(self, frame: np.ndarray, t: float) -> tuple[np.ndarray, list[dict]]:
        """Process one frame at time t (s). Returns the annotated frame and the event records it produced."""
        if self.crop:
            x, y, w, h = self.crop
            frame = frame[y:y + h, x:x + w]
        tic = time.perf_counter()
        people = self.tracker(frame)
        if self.recognizer is not None:
            self.recognizer.observe(frame, t)
        events = self.monitor.update(people, t)
        # Includes recently lost tracks: a person on the floor the pose model just missed.
        self.context.update(frame, self.frame_idx, t, [tr.last.box for tr in self.monitor.tracks.values()])

        dt = max(time.perf_counter() - tic, 1e-6)
        self.fps = 0.9 * self.fps + 0.1 / dt if self.frame_idx else 1.0 / dt
        vis = draw(frame, people, self.monitor, self.context, self.kpt_conf, self.fps)
        records = [self._log(ev, vis) for ev in events]

        if self.out_cfg["save_video"]:
            if self.writer is None:
                self.writer = cv2.VideoWriter(str(self.run_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                              self.fps_in, (vis.shape[1], vis.shape[0]))
            self.writer.write(vis)
        self.frame_idx += 1
        return vis, records

    def _log(self, ev: Event, vis: np.ndarray) -> dict:
        record = asdict(ev) | {"frame": self.frame_idx}
        if self.out_cfg["snapshots"] and ev.level != "info":
            snap = self.run_dir / "snapshots" / f"{self.frame_idx:06d}_id{ev.track_id}_{ev.kind}.jpg"
            cv2.imwrite(str(snap), vis)
            record["snapshot"] = str(snap)
        self.events_file.write(json.dumps(record) + "\n")
        self.events_file.flush()
        print(f"{LEVEL_COLOR[ev.level]}[{ev.t:7.2f}s] #{ev.track_id} {ev.level.upper():8} "
              f"{ev.kind}: {ev.message}\033[0m" + ("  \a" if ev.level == CRITICAL else ""))
        return record

    def close(self) -> None:
        self.events_file.close()
        self.tracker.close()
        if self.writer:
            self.writer.release()


def run(cfg: dict) -> Path:
    cap, live = open_source(cfg["source"]["path"])
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pipe = Pipeline(cfg, fps_in)
    show = cfg["output"]["show"]
    start = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() - start if live else pipe.frame_idx / fps_in
            vis, _ = pipe.step(frame, t)
            if show:
                cv2.imshow("HumanFall", vis)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        cap.release()
        pipe.close()
        if show:
            cv2.destroyAllWindows()
    return pipe.run_dir
