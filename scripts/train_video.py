"""Train the RGB video action model (R(2+1)D-18, Kinetics-pretrained) on person-centred clips.

Same labels, splits, windows and metrics as train_action.py; only the input changes: instead of the
keypoint window, the model sees the pixels inside the person's union box over the ~2 s window
(frames cached by scripts/extract_frames.py, person boxes from the cached keypoint tracks).

Usage
  python scripts/extract_frames.py
  python scripts/train_video.py --datasets GMDCSA24 up_fall
  python run.py --source clip.mp4 --set action_model.weights=models/video/action_r2plus1d_18.pt
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from train_action import KP_ROOT, WindowDataset, build_datasets, train_one  # noqa: E402
from humanfall.action_model import ACTIONS  # noqa: E402
from humanfall.video_model import CLIP_FPS, CLIP_LEN, VIDEO_ARCHS, clip_box, crop_clip  # noqa: E402

FRAMES_ROOT = ROOT / "data" / "frames"


class ClipDataset(WindowDataset):
    """WindowDataset's windows and labels, returned as (CLIP_LEN, CROP, CROP, 3) uint8 person clips."""

    def __init__(self, seqs, window, stride, augment):
        seqs = [s for s in seqs if self.frames_path(s).exists()]
        super().__init__(seqs, window, stride, augment)
        self._frames = {}

    @staticmethod
    def frames_path(s) -> Path:
        return (FRAMES_ROOT / Path(s.name).relative_to(KP_ROOT)).with_suffix(".npy")

    def frames(self, si):
        if si not in self._frames:  # opened lazily: one memory map per worker process
            self._frames[si] = np.load(self.frames_path(self.seqs[si]), mmap_mode="r")
        return self._frames[si]

    def __getitem__(self, i):
        si, e = self.index[i]
        s, fr = self.seqs[si], self.frames(si)
        step = float(s.fps) / CLIP_FPS                      # keypoint cache is at s.fps (15)
        rate = np.random.uniform(0.8, 1.25) if self.augment else 1.0
        idx = e - np.round(np.arange(CLIP_LEN)[::-1] * step * rate).astype(int)
        idx = np.clip(idx, 0, None)
        # Union over every detection in the span, as live (VideoRecognizer uses all of the track's samples).
        span = slice(idx[0], e + 1)
        sq = clip_box(s.box[span] * (fr.shape[2] / float(s.size[0])), s.valid[span])
        flip = False
        if self.augment:
            sq = sq * np.array([1, 1, np.random.uniform(0.9, 1.25)], np.float32)
            sq[:2] += np.random.uniform(-0.1, 0.1, 2) * sq[2]
            flip = np.random.rand() < 0.5
        clip = crop_clip([fr[j] for j in idx], sq, flip)
        if self.augment:  # brightness / contrast / colour cast
            a, b = np.random.uniform(0.7, 1.3), np.random.uniform(-25, 25)
            cast = np.random.uniform(0.9, 1.1, 3)
            clip = np.clip(clip.astype(np.float32) * a * cast + b, 0, 255).astype(np.uint8)
            if np.random.rand() < 0.2:
                clip = np.repeat(cv2.cvtColor(clip.reshape(-1, clip.shape[2], 3), cv2.COLOR_BGR2GRAY)
                                 .reshape(clip.shape[:3])[..., None], 3, -1)
        return torch.from_numpy(np.ascontiguousarray(clip)), int(s.labels[e])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["GMDCSA24", "up_fall"])
    ap.add_argument("--arch", default="r2plus1d_18", choices=sorted(VIDEO_ARCHS))
    ap.add_argument("--window", type=int, default=30, help="label window in keypoint-cache frames (30 @ 15 FPS)")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--eval-stride", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "models" / "video"))
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    train_ds, val_ds, tests = build_datasets(args.datasets, ClipDataset, args.window, args.stride, args.eval_stride)
    print("train clips:", len(train_ds), dict(zip(ACTIONS, np.bincount(train_ds.targets[train_ds.targets >= 0],
                                                                      minlength=len(ACTIONS)).tolist())))
    print("val/test clips:", len(val_ds), {k: len(v) for k, v in tests.items()}, flush=True)

    model, res = train_one(args.arch, train_ds, val_ds, tests, args, device,
                           build=lambda a: VIDEO_ARCHS[a](len(ACTIONS)))
    res["datasets"] = args.datasets
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"arch": args.arch, "input": "video", "actions": ACTIONS, "clip_len": CLIP_LEN, "clip_fps": CLIP_FPS,
            "datasets": args.datasets, "val_macro_f1": res["val"]["macro_f1"]}
    torch.save({"meta": meta, "state_dict": model.state_dict()}, out / f"action_{args.arch}.pt")
    (out / "results.json").write_text(json.dumps(res, indent=2))
    u = res.get("test_urfd", {})
    print(f"val macroF1 {res['val']['macro_f1']:.3f} fallR {res['val']['fall_recall']:.3f} | "
          f"test macroF1 {res.get('test', {}).get('macro_f1', 0):.3f} | URFD fallR {u.get('fall_recall', 0):.3f} "
          f"fall-vs-lying {u.get('fall_vs_lying_acc', 0):.3f} false-fall-upright "
          f"{u.get('false_fall_rate_when_upright', 0):.3f}")


if __name__ == "__main__":
    main()
