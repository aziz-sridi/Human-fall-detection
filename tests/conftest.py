"""Synthetic COCO-17 skeletons and a model-free monitor, so tests need no camera, GPU or weights."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from humanfall.config import load_config  # noqa: E402
from humanfall.context import SceneContext  # noqa: E402
from humanfall.monitor import FallMonitor  # noqa: E402
from humanfall.tracking import Person  # noqa: E402

FPS = 30.0
H = 300.0  # standing body height, px


def standing(cx=320.0, foot=420.0, hand_on_chest=False) -> np.ndarray:
    k = np.zeros((17, 3), np.float32)
    sh, hip, knee = foot - 0.8 * H, foot - 0.5 * H, foot - 0.25 * H
    k[0] = (cx, foot - 0.93 * H, 1)
    k[1:5] = [(cx - 8, foot - 0.95 * H, 1), (cx + 8, foot - 0.95 * H, 1),
              (cx - 15, foot - 0.93 * H, 1), (cx + 15, foot - 0.93 * H, 1)]
    k[5], k[6] = (cx - 0.12 * H, sh, 1), (cx + 0.12 * H, sh, 1)
    k[7], k[8] = (cx - 0.15 * H, (sh + hip) / 2, 1), (cx + 0.15 * H, (sh + hip) / 2, 1)
    k[9], k[10] = (cx - 0.16 * H, hip, 1), (cx + 0.16 * H, hip, 1)
    if hand_on_chest:
        k[10] = (cx + 0.03 * H, sh + 0.3 * (hip - sh), 1)
    k[11], k[12] = (cx - 0.08 * H, hip, 1), (cx + 0.08 * H, hip, 1)
    k[13], k[14] = (cx - 0.08 * H, knee, 1), (cx + 0.08 * H, knee, 1)
    k[15], k[16] = (cx - 0.08 * H, foot, 1), (cx + 0.08 * H, foot, 1)
    return k


def lying(cx=320.0, floor=420.0) -> np.ndarray:
    """Horizontal body, head to the left, on the ground at y=floor."""
    k = np.zeros((17, 3), np.float32)
    y = floor - 0.08 * H
    xs = {0: -0.45, 1: -0.47, 2: -0.47, 3: -0.43, 4: -0.43, 5: -0.32, 6: -0.32, 7: -0.18, 8: -0.18,
          9: -0.02, 10: -0.02, 11: 0.0, 12: 0.0, 13: 0.25, 14: 0.25, 15: 0.5, 16: 0.5}
    for i, dx in xs.items():
        k[i] = (cx + dx * H, y + (6 if i % 2 else -6), 1)
    return k


def box_of(k: np.ndarray) -> np.ndarray:
    pad = 0.05 * H
    return np.array([k[:, 0].min() - pad, k[:, 1].min() - pad, k[:, 0].max() + pad, k[:, 1].max() + pad], np.float32)


def person(k: np.ndarray, tid: int = 1) -> Person:
    return Person(tid, box_of(k), 0.9, k)


def blend(a: np.ndarray, b: np.ndarray, n: int) -> list[np.ndarray]:
    return [a + (b - a) * (i + 1) / n for i in range(n)]


@pytest.fixture
def cfg():
    return load_config(None, ["context.enabled=false", "action_model.enabled=false", "output.save_video=false",
                              "output.snapshots=false"])


@pytest.fixture
def make_monitor(cfg):
    def make(**context_overrides):
        c = {**cfg, "context": {**cfg["context"], **context_overrides}}
        return FallMonitor(c, SceneContext(c))
    return make


class Clock:
    """Feeds frames at FPS and collects every event."""

    def __init__(self, monitor):
        self.monitor, self.t, self.events = monitor, 0.0, []

    def feed(self, frames, tid=1):
        for k in frames:
            self.events += self.monitor.update([person(k, tid)] if k is not None else [], self.t)
            self.t += 1 / FPS

    def hold(self, k, seconds, tid=1):
        self.feed([k] * int(seconds * FPS), tid)

    def kinds(self):
        return [e.kind for e in self.events]


@pytest.fixture
def clock(make_monitor):
    return Clock(make_monitor())
