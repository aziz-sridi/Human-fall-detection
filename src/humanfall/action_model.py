"""Learned skeleton-sequence action recognition (shared by training and the live monitor).

Input: a ~2 s window of one person's COCO-17 keypoints + box, resampled to a fixed FPS.
Output: per-window probabilities over ACTIONS (the state at the end of the window).

Four interchangeable architectures (same input, same output) so they can be compared in the report:
  lstm        2-layer bidirectional LSTM + attention pooling
  tcn         dilated 1-D temporal convolutions (residual)
  transformer small Transformer encoder with learned positional embeddings
  stgcn       spatio-temporal graph convolution over the skeleton graph (Yan et al. 2018)
"""
import numpy as np
import torch
from torch import nn

# Our label space, derived from the OmniFall taxonomy (see OMNIFALL_TO_ACTION).
# "other": non-fall activity not covered above (bending, picking up, kneeling, crawling). It matters as a
# hard negative: these movements lower the body like a fall does.
ACTIONS = ["upright", "sit", "other", "lie_down", "lying", "fall", "fallen", "stand_up"]
A = {name: i for i, name in enumerate(ACTIONS)}
IGNORE = -100
# OmniFall ids: 0 walk 1 fall 2 fallen 3 sit_down 4 sitting 5 lie_down 6 lying 7 stand_up 8 standing
#               9 other 10 kneel_down 11 kneeling 12 squat_down 13 squatting 14 crawl 15 jump
OMNIFALL_TO_ACTION = {0: A["upright"], 1: A["fall"], 2: A["fallen"], 3: A["sit"], 4: A["sit"],
                      5: A["lie_down"], 6: A["lying"], 7: A["stand_up"], 8: A["upright"], 9: A["other"],
                      10: A["other"], 11: A["other"], 12: A["other"], 13: A["other"], 14: A["other"],
                      15: A["upright"]}

NUM_JOINTS = 17
JOINT_CH = 5    # x, y, conf, vx, vy
GLOBAL_CH = 5   # box w, h, cx, cy, valid
FEAT_DIM = NUM_JOINTS * JOINT_CH + GLOBAL_CH
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def window_features(kpts: np.ndarray, box: np.ndarray, valid: np.ndarray, kpt_conf: float = 0.3) -> np.ndarray:
    """(T,17,3) pixel keypoints + (T,4) boxes + (T,) validity -> (T, FEAT_DIM) float32.

    Coordinates are expressed relative to the last valid box centre and scaled by the largest box side
    seen in the window (~ body length), so a fall shows up as a large normalised vertical displacement
    while remaining invariant to image resolution and distance to the camera.
    """
    T = len(kpts)
    feats = np.zeros((T, NUM_JOINTS, JOINT_CH), np.float32)
    glob = np.zeros((T, GLOBAL_CH), np.float32)
    if not valid.any():
        return np.concatenate([feats.reshape(T, -1), glob], 1)
    wh = box[:, 2:] - box[:, :2]
    scale = float(max(wh[valid].max(), 1.0))
    last = np.flatnonzero(valid)[-1]
    c = (box[last, :2] + box[last, 2:]) / 2
    xy = (kpts[..., :2] - c) / scale
    conf = kpts[..., 2]
    seen = (conf >= kpt_conf) & valid[:, None]
    xy = np.where(seen[..., None], xy, 0.0)
    vel = np.zeros_like(xy)
    both = seen[1:] & seen[:-1]
    vel[1:] = np.where(both[..., None], xy[1:] - xy[:-1], 0.0)
    feats[..., :2], feats[..., 2], feats[..., 3:] = xy, np.where(seen, conf, 0.0), vel
    centers = ((box[:, :2] + box[:, 2:]) / 2 - c) / scale
    glob[:, :2] = wh / scale
    glob[:, 2:4] = centers
    glob[:, 4] = valid
    glob[~valid, :4] = 0
    return np.concatenate([feats.reshape(T, -1), glob], 1)


def resample_track(t: np.ndarray, kpts: np.ndarray, box: np.ndarray, valid: np.ndarray, t_end: float,
                   n: int, fps: float):
    """Nearest-sample resampling of an irregular track onto n frames ending at t_end (live use)."""
    grid = t_end - (n - 1 - np.arange(n)) / fps
    idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    prev = np.clip(idx - 1, 0, len(t) - 1)
    idx = np.where(np.abs(t[prev] - grid) < np.abs(t[idx] - grid), prev, idx)
    ok = valid[idx] & (np.abs(t[idx] - grid) <= 1.5 / fps)
    return kpts[idx], box[idx], ok


# ----------------------------------------------------------------------------------------- models
class LSTMNet(nn.Module):
    def __init__(self, n_cls, hidden=128):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(FEAT_DIM, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.att = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * hidden, n_cls))

    def forward(self, x):  # (B,T,F)
        h, _ = self.lstm(self.inp(x))
        w = torch.softmax(self.att(h), dim=1)
        # attention-pooled context + last step (the "now" we classify)
        return self.head(torch.cat([(w * h).sum(1), h[:, -1]], -1))


class TCNNet(nn.Module):
    def __init__(self, n_cls, ch=128, levels=4):
        super().__init__()
        self.inp = nn.Conv1d(FEAT_DIM, ch, 1)
        self.blocks = nn.ModuleList()
        for i in range(levels):
            d = 2 ** i
            self.blocks.append(nn.Sequential(
                nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(0.1),
                nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch)))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * ch, n_cls))

    def forward(self, x):
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            h = torch.relu(h + b(h))
        return self.head(torch.cat([h.mean(-1), h[..., -1]], -1))


class TransformerNet(nn.Module):
    def __init__(self, n_cls, d=128, layers=3, max_len=64):
        super().__init__()
        self.inp = nn.Linear(FEAT_DIM, d)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, n_cls))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):
        h = self.inp(x) + self.pos[:, :x.shape[1]]
        h = self.enc(torch.cat([self.cls.expand(len(x), -1, -1), h], 1))
        return self.head(h[:, 0])


def _graph() -> torch.Tensor:
    a = np.eye(NUM_JOINTS, dtype=np.float32)
    for i, j in SKELETON:
        a[i, j] = a[j, i] = 1
    d = np.diag(1 / np.sqrt(a.sum(1)))
    return torch.from_numpy(d @ a @ d)


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.gcn = nn.Conv2d(cin, cout, 1)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(), nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(0.1))
        self.res = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        # learnable edge importance on top of the fixed skeleton adjacency
        self.edge = nn.Parameter(torch.ones(NUM_JOINTS, NUM_JOINTS))

    def forward(self, x, adj):  # x: (B,C,T,V)
        h = torch.einsum("bctv,vw->bctw", self.gcn(x), adj * self.edge)
        return torch.relu(self.tcn(h) + self.res(x))


class STGCNNet(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        self.register_buffer("adj", _graph())
        cin = JOINT_CH + GLOBAL_CH
        self.bn = nn.BatchNorm1d(cin * NUM_JOINTS)
        chans = [(cin, 64, 1), (64, 64, 1), (64, 128, 2), (128, 128, 1), (128, 256, 2), (256, 256, 1)]
        self.blocks = nn.ModuleList(STGCNBlock(a, b, s) for a, b, s in chans)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, x):  # (B,T,F) -> joints (B,C,T,V) with global features broadcast to every joint
        B, T, _ = x.shape
        j = x[..., :NUM_JOINTS * JOINT_CH].reshape(B, T, NUM_JOINTS, JOINT_CH)
        g = x[..., NUM_JOINTS * JOINT_CH:].unsqueeze(2).expand(-1, -1, NUM_JOINTS, -1)
        h = torch.cat([j, g], -1)                                   # (B,T,V,C)
        C = h.shape[-1]
        h = self.bn(h.permute(0, 2, 3, 1).reshape(B, NUM_JOINTS * C, T))
        h = h.reshape(B, NUM_JOINTS, C, T).permute(0, 2, 3, 1)      # (B,C,T,V)
        for blk in self.blocks:
            h = blk(h, self.adj)
        return self.head(h.mean((2, 3)))


ARCHS = {"lstm": LSTMNet, "tcn": TCNNet, "transformer": TransformerNet, "stgcn": STGCNNet}


def build_model(arch: str, n_cls: int = len(ACTIONS)) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch {arch!r}; choose from {sorted(ARCHS)}")
    return ARCHS[arch](n_cls)


class ActionRecognizer:
    """Loads a trained checkpoint and classifies batches of live track windows."""

    def __init__(self, path: str, device: str = "cuda:0", kpt_conf: float = 0.3):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.kpt_conf = kpt_conf
        self.meta = ck["meta"]
        self.actions = self.meta["actions"]
        self.window, self.fps = self.meta["window"], self.meta["fps"]
        self.device = device if torch.cuda.is_available() or not device.startswith("cuda") else "cpu"
        self.model = build_model(self.meta["arch"], len(self.actions))
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()

    def observe(self, frame: np.ndarray, t: float) -> None:
        """Skeleton models need no pixels (VideoRecognizer buffers frames here)."""

    def window_input(self, hist: list, t: float) -> np.ndarray:
        """hist: the track's recent Samples -> (T, FEAT_DIM) window ending at t."""
        ts = np.array([s.t for s in hist])
        kp, bx, ok = resample_track(ts, np.stack([s.kpts for s in hist]), np.stack([s.box for s in hist]),
                                    np.ones(len(hist), bool), t, self.window, self.fps)
        return window_features(kp, bx, ok, self.kpt_conf)

    @torch.no_grad()
    def predict(self, windows: list[np.ndarray]) -> np.ndarray:
        """windows: list of (T, FEAT_DIM) -> (N, n_actions) probabilities."""
        if not windows:
            return np.zeros((0, len(self.actions)), np.float32)
        x = torch.from_numpy(np.stack(windows)).float().to(self.device)
        return torch.softmax(self.model(x), -1).cpu().numpy()


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":  # shape smoke test
    x = torch.randn(4, 30, FEAT_DIM)
    for name in ARCHS:
        m = build_model(name)
        print(f"{name:12s} out={tuple(m(x).shape)} params={count_params(m) / 1e3:.0f}k")
