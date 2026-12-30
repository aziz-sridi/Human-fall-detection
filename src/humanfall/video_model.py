"""Video (RGB) action recognizer: an alternative to the skeleton models in action_model.py.

Input: a ~2 s person-centred clip. One square crop box per window (the union of the person's boxes
over the window, enlarged), applied to every frame, so the person's own motion inside the crop (dropping,
hitting the floor) is kept rather than re-centred away. The crop sees appearance and context too,
which keypoints drop: a person kneeling to pick something up vs. collapsing.
Output: probabilities over the same ACTIONS as the skeleton models, so the monitor treats both alike.

Backbone: R(2+1)D-18 pretrained on Kinetics-400 (torchvision), fine-tuned end to end.
"""
from collections import deque

import cv2
import numpy as np
import torch
from torch import nn

from .action_model import ACTIONS

CLIP_LEN = 16         # frames fed to the network
CLIP_FPS = 7.5        # -> 16 frames cover ~2.1 s
CROP = 112            # R(2+1)D native resolution
FRAME_MAX_SIDE = 320  # frames are stored/buffered at this size (training cache and live buffer alike)
MARGIN = 1.3          # crop side = MARGIN * longest side of the window's union box
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1)   # Kinetics normalisation
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1)


def downscale(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """Resize so the longest side is FRAME_MAX_SIDE. Returns (frame, scale applied to coordinates)."""
    s = FRAME_MAX_SIDE / max(frame.shape[:2])
    if s >= 1:
        return frame, 1.0
    return cv2.resize(frame, (round(frame.shape[1] * s), round(frame.shape[0] * s)), interpolation=cv2.INTER_AREA), s


def clip_box(boxes: np.ndarray, valid: np.ndarray, margin: float = MARGIN) -> np.ndarray | None:
    """Square (cx, cy, side) around the union of the valid boxes of a window."""
    if not valid.any():
        return None
    b = boxes[valid]
    x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1, 8.0) * margin], np.float32)


def crop_clip(frames: list[np.ndarray], sq: np.ndarray, flip: bool = False) -> np.ndarray:
    """Cut the same square out of every frame (zero padding outside the image) -> (T, CROP, CROP, 3) uint8."""
    cx, cy, side = sq
    k = CROP / side
    m = np.array([[k, 0, CROP / 2 - k * cx], [0, k, CROP / 2 - k * cy]], np.float32)
    if flip:
        m[0] = -m[0]
        m[0, 2] += CROP
    return np.stack([cv2.warpAffine(f, m, (CROP, CROP), flags=cv2.INTER_LINEAR, borderValue=0) for f in frames])


class VideoNet(nn.Module):
    """R(2+1)D-18 with a new classification head. Takes uint8 BGR clips (B, T, H, W, 3)."""

    def __init__(self, n_cls: int = len(ACTIONS), pretrained: bool = True):
        super().__init__()
        from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18
        self.net = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
        self.net.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(self.net.fc.in_features, n_cls))
        self.register_buffer("mean", MEAN, persistent=False)
        self.register_buffer("std", STD, persistent=False)

    def forward(self, x):
        x = x.flip(-1).permute(0, 4, 1, 2, 3).float() / 255.0   # BGR->RGB, (B,3,T,H,W)
        return self.net((x - self.mean) / self.std)


VIDEO_ARCHS = {"r2plus1d_18": VideoNet}


class VideoRecognizer:
    """Live counterpart of ActionRecognizer for video checkpoints.

    Keeps a short buffer of downscaled frames; for each track it crops the window's union box out of the
    buffered frames nearest to a CLIP_FPS time grid.
    """

    def __init__(self, path: str, device: str = "cuda:0"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.meta = ck["meta"]
        self.actions = self.meta["actions"]
        self.window, self.fps = self.meta["clip_len"], self.meta["clip_fps"]
        self.device = device if torch.cuda.is_available() or not device.startswith("cuda") else "cpu"
        self.model = VIDEO_ARCHS[self.meta["arch"]](len(self.actions), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        self.span = (self.window - 1) / self.fps
        self.frames: deque = deque()  # (t, downscaled frame)
        self.scale = 1.0

    def observe(self, frame: np.ndarray, t: float) -> None:
        small, self.scale = downscale(frame)
        self.frames.append((t, small))
        while self.frames[0][0] < t - self.span - 0.5:
            self.frames.popleft()

    def window_input(self, hist: list, t: float) -> np.ndarray:
        """hist: the track's recent Samples (t, box). Returns one (T, CROP, CROP, 3) clip."""
        grid = t - (self.window - 1 - np.arange(self.window)) / self.fps
        ft = np.array([f[0] for f in self.frames])
        idx = np.abs(ft[None, :] - grid[:, None]).argmin(1)
        recent = [s for s in hist if s.t >= t - self.span - 1e-6]
        sq = clip_box(np.stack([s.box for s in recent]) * self.scale, np.ones(len(recent), bool))
        return crop_clip([self.frames[i][1] for i in idx], sq)

    @torch.no_grad()
    def predict(self, clips: list[np.ndarray]) -> np.ndarray:
        if not clips:
            return np.zeros((0, len(self.actions)), np.float32)
        x = torch.from_numpy(np.stack(clips)).to(self.device)
        with torch.autocast("cuda", enabled=self.device.startswith("cuda")):
            return torch.softmax(self.model(x).float(), -1).cpu().numpy()
