"""Scene context: where are the beds/couches/chairs a person may legitimately lie or sit on."""
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

FORGET_AFTER_S = 120.0  # furniture is often hidden by the person lying on it: remember it
PERSON_IOU_MAX = 0.5    # furniture boxes overlapping a person more than this are the person


@dataclass
class RestSurface:
    label: str
    box: np.ndarray
    last_seen: float


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _overlap_fraction(person: np.ndarray, surface: np.ndarray) -> float:
    inter = max(0.0, min(person[2], surface[2]) - max(person[0], surface[0])) * \
            max(0.0, min(person[3], surface[3]) - max(person[1], surface[1]))
    area = (person[2] - person[0]) * (person[3] - person[1])
    return inter / area if area > 0 else 0.0


class SceneContext:
    def __init__(self, cfg: dict):
        c = cfg["context"]
        self.enabled = c["enabled"]
        self.every = c["every_n_frames"]
        self.conf = c["conf"]
        self.overlap = c["overlap"]
        self.device = cfg["device"]
        self.zones = [(z["name"], np.array(z["polygon"], np.int32)) for z in c.get("zones") or []]
        self.surfaces: list[RestSurface] = []
        if self.enabled:
            self.model = YOLO(c["model"])
            wanted = set(c["rest_classes"])
            self.class_ids = [i for i, n in self.model.names.items() if n in wanted]
            missing = wanted - {self.model.names[i] for i in self.class_ids}
            if missing:
                raise ValueError(f"Context model has no classes {sorted(missing)}")

    def update(self, frame: np.ndarray, frame_idx: int, t: float, person_boxes: list[np.ndarray]) -> None:
        if not self.enabled or frame_idx % self.every:
            return
        r = self.model(frame, conf=self.conf, classes=self.class_ids, device=self.device, verbose=False)[0]
        for box, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            # A person lying on the floor is easily mistaken for a couch/bed: such a "surface" would
            # turn a fall into "resting", so drop furniture that is essentially a person's box.
            if any(iou(box, pb) > PERSON_IOU_MAX for pb in person_boxes):
                continue
            label = self.model.names[cls]
            match = next((s for s in self.surfaces if s.label == label and iou(s.box, box) > 0.5), None)
            if match:
                match.box, match.last_seen = box, t
            else:
                self.surfaces.append(RestSurface(label, box, t))
        self.surfaces = [s for s in self.surfaces if t - s.last_seen < FORGET_AFTER_S]

    def rest_surface(self, person_box: np.ndarray) -> str | None:
        """Name of the furniture/zone the person is on, or None if they are on the floor."""
        cx, cy = (person_box[0] + person_box[2]) / 2, (person_box[1] + person_box[3]) / 2
        for name, poly in self.zones:
            if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
                return name
        best = max(self.surfaces, key=lambda s: _overlap_fraction(person_box, s.box), default=None)
        if best is not None and _overlap_fraction(person_box, best.box) >= self.overlap:
            return best.label
        return None
