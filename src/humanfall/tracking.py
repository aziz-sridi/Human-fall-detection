"""Person pose estimation + multi-object tracking with configurable tracker and ReID backends."""
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.utils import ROOT as ULTRALYTICS_ROOT

PERSON_CLASS = 0


@dataclass
class Person:
    track_id: int
    box: np.ndarray        # (4,) x1, y1, x2, y2
    conf: float
    keypoints: np.ndarray  # (17, 3) x, y, confidence in COCO order


class PoseTracker:
    """Runs a YOLO pose model and assigns persistent track IDs.

    Backends:
      - "boxmot": any BoxMOT tracker; ReID uses a dedicated appearance model (OSNet, LMBN, ...).
      - "ultralytics": built-in BoT-SORT / ByteTrack; BoT-SORT ReID can reuse detector features.
    """

    def __init__(self, cfg: dict):
        self.pose_cfg = cfg["pose"]
        self.device = cfg["device"]
        self.half = bool(self.pose_cfg.get("half")) and self.device != "cpu"
        self.model = YOLO(self.pose_cfg["model"])
        tcfg = cfg["tracker"]
        self.backend = tcfg["backend"]
        reid = tcfg.get("reid") or {}
        params = ((tcfg.get("params") or {}).get(self.backend) or {}).get(tcfg["name"]) or {}

        if self.backend == "boxmot":
            from boxmot import ReIDConfig, create_tracker

            reid_cfg = None
            if reid.get("enabled"):
                reid_cfg = ReIDConfig(reid["model"], device=self.device,
                                      precision="fp16" if self.half else "fp32")
            self.tracker = create_tracker(tcfg["name"], reid=reid_cfg, **params)
        elif self.backend == "ultralytics":
            base = ULTRALYTICS_ROOT / "cfg" / "trackers" / f"{tcfg['name']}.yaml"
            if not base.exists():
                raise ValueError(f"Ultralytics tracker {tcfg['name']!r} not found (use botsort or bytetrack)")
            tracker_cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
            if tcfg["name"] == "botsort":
                tracker_cfg["with_reid"] = bool(reid.get("enabled"))
                tracker_cfg["model"] = reid.get("model") or "auto"
            tracker_cfg.update(params)
            tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
            yaml.safe_dump(tracker_cfg, tmp)
            tmp.close()
            self.tracker_yaml = tmp.name
        else:
            raise ValueError(f"Unknown tracker backend {self.backend!r} (use boxmot or ultralytics)")

    def __call__(self, frame: np.ndarray) -> list[Person]:
        common = dict(conf=self.pose_cfg["conf"], imgsz=self.pose_cfg["imgsz"], classes=[PERSON_CLASS],
                      device=self.device, quantize=16 if self.half else None, verbose=False)
        if self.backend == "ultralytics":
            r = self.model.track(frame, persist=True, tracker=self.tracker_yaml, **common)[0]
            if r.boxes.id is None:
                return []
            kpts = r.keypoints.data.cpu().numpy()
            return [Person(int(tid), box, float(c), kpts[i]) for i, (tid, box, c) in enumerate(zip(
                r.boxes.id.cpu().numpy(), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()))]

        r = self.model(frame, **common)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        kpts = r.keypoints.data.cpu().numpy() if r.keypoints is not None else np.zeros((0, 17, 3))
        dets = np.concatenate([boxes, r.boxes.conf.cpu().numpy()[:, None],
                               r.boxes.cls.cpu().numpy()[:, None]], axis=1) if len(boxes) else np.empty((0, 6))
        tracks = self.tracker.update(dets, frame)
        people = []
        for row in tracks:
            det_index = int(row[7])
            if 0 <= det_index < len(kpts):
                people.append(Person(int(row[4]), row[:4].copy(), float(row[5]), kpts[det_index]))
        return people

    def close(self):
        if self.backend == "ultralytics":
            Path(self.tracker_yaml).unlink(missing_ok=True)
