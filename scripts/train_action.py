"""Train skeleton action models (lstm / tcn / transformer / stgcn) on cached keypoints.

Labels: OmniFall temporal segments (cross-subject splits), mapped to humanfall.action_model.ACTIONS.
URFD (not part of OmniFall) is used as an extra, fully held-out cross-dataset test set.

Usage:
  python scripts/train_action.py --datasets GMDCSA24 le2i caucafall mcfd --archs lstm tcn transformer stgcn
"""
import argparse
import csv
import functools
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from humanfall.action_model import (A, ACTIONS, FLIP_IDX, IGNORE, OMNIFALL_TO_ACTION, build_model,  # noqa: E402
                                    count_params, window_features)

KP_ROOT = ROOT / "data" / "keypoints"
OF_ROOT = ROOT / "data" / "omnifall"
LABEL_FILES = {"GMDCSA24": "GMDCSA24.csv", "caucafall": "caucafall.csv", "le2i": "le2i.csv", "mcfd": "mcfd.csv",
               "up_fall": "up_fall.csv", "edf": "edf.csv", "occu": "occu.csv", "cmdfall": "cmdfall.csv",
               "of-syn": "of-syn.csv"}
FALLISH = [A["fall"], A["fallen"]]


# ------------------------------------------------------------------------------------------- data
class Sequence:
    """One video: keypoints at fixed FPS + per-frame action label."""

    def __init__(self, npz: Path, labels: np.ndarray, source: str):
        d = np.load(npz)
        self.name, self.source = str(npz), source
        self.t = d["t"]
        self.kpts = d["kpts"].astype(np.float32)
        self.box = d["box"]
        self.valid = d["score"] > 0
        self.size = d["size"]
        self.fps = float(d["fps"])
        self.labels = labels


def frame_labels(t: np.ndarray, segments: list[tuple[float, float, int]]) -> np.ndarray:
    out = np.full(len(t), IGNORE, np.int64)
    for start, end, lab in segments:
        out[(t >= start) & (t < end)] = lab
    return out


def load_omnifall(dataset: str, split: str) -> list[Sequence]:
    split_file = OF_ROOT / "splits" / "cs" / dataset.lower() / f"{split}.csv"
    if not split_file.exists():
        return []
    paths = {r["path"] for r in csv.DictReader(open(split_file))}
    segs = defaultdict(list)
    for r in csv.DictReader(open(OF_ROOT / "labels" / LABEL_FILES[dataset])):
        if r["path"] in paths:
            segs[r["path"]].append((float(r["start"]), float(r["end"]), OMNIFALL_TO_ACTION[int(r["label"])]))
    seqs, missing = [], 0
    for path, s in segs.items():
        npz = KP_ROOT / dataset / f"{path}.npz"
        if not npz.exists():
            missing += 1
            continue
        d = np.load(npz)
        seqs.append(Sequence(npz, frame_labels(d["t"], s), dataset))
    if missing:
        print(f"  [{dataset}/{split}] {missing} labelled videos have no keypoints yet")
    return seqs


def load_urfd() -> list[Sequence]:
    """URFD frame labels: -1 not lying, 0 transition, 1 on the ground (30 FPS, 1-based frame index)."""
    rows = defaultdict(dict)
    for f in ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv"):
        for r in csv.reader(open(ROOT / "data" / "urfd" / f)):
            rows[r[0]][int(r[1])] = int(r[2])
    seqs = []
    for clip, lab in rows.items():
        npz = KP_ROOT / "urfd" / f"{clip}-cam0.npz"
        if not npz.exists():
            continue
        fall = clip.startswith("fall")
        mapping = {-1: IGNORE, 0: A["fall"] if fall else A["lie_down"], 1: A["fallen"] if fall else A["lying"]}
        d = np.load(npz)
        frames = np.round(d["t"] * 30).astype(int) + 1
        y = np.array([mapping[lab[f]] if f in lab else IGNORE for f in frames])
        # -1 frames are "not lying" (standing, walking, sitting, bending): keep them as a coarse negative
        y_coarse = np.array([lab.get(f, 9) for f in frames])
        s = Sequence(npz, y, "urfd")
        s.not_down = y_coarse == -1
        seqs.append(s)
    return seqs


class WindowDataset(Dataset):
    def __init__(self, seqs: list[Sequence], window: int, stride: int, augment: bool):
        self.seqs, self.window, self.augment = seqs, window, augment
        self.index = []
        for si, s in enumerate(seqs):
            for e in range(0, len(s.t), stride):
                lab = s.labels[e]
                if lab == IGNORE and not (getattr(s, "not_down", None) is not None and s.not_down[e]):
                    continue
                lo = max(0, e - window + 1)
                if s.valid[lo:e + 1].mean() < 0.5:
                    continue
                self.index.append((si, e))
        self.targets = np.array([seqs[si].labels[e] for si, e in self.index])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, e = self.index[i]
        s = self.seqs[si]
        rate = np.random.uniform(0.8, 1.25) if self.augment else 1.0
        idx = e - np.round(np.arange(self.window)[::-1] * rate).astype(int)
        pad = idx < 0
        idx = np.clip(idx, 0, None)
        kpts, box, valid = s.kpts[idx].copy(), s.box[idx].copy(), s.valid[idx] & ~pad
        if self.augment:
            kpts, box, valid = augment(kpts, box, valid, float(s.size[0]))
        x = window_features(kpts, box, valid)
        return torch.from_numpy(x), int(s.labels[e])


def augment(kpts, box, valid, width):
    if np.random.rand() < 0.5:  # horizontal flip
        kpts = kpts[:, FLIP_IDX]
        kpts[..., 0] = width - kpts[..., 0]
        box = box[:, [2, 1, 0, 3]].copy()
        box[:, [0, 2]] = width - box[:, [0, 2]]
    # camera-angle-ish anisotropic scaling around the window centre
    c = np.median((box[valid, :2] + box[valid, 2:]) / 2, 0) if valid.any() else np.zeros(2)
    sx, sy = np.random.uniform(0.85, 1.15, 2)
    kpts[..., 0] = c[0] + (kpts[..., 0] - c[0]) * sx
    kpts[..., 1] = c[1] + (kpts[..., 1] - c[1]) * sy
    box[:, [0, 2]] = c[0] + (box[:, [0, 2]] - c[0]) * sx
    box[:, [1, 3]] = c[1] + (box[:, [1, 3]] - c[1]) * sy
    h = np.maximum(box[:, 3] - box[:, 1], 1)[:, None]
    kpts[..., :2] += np.random.normal(0, 0.01, kpts[..., :2].shape) * h[..., None]
    drop = np.random.rand(*kpts.shape[:2]) < 0.05          # keypoint dropout
    kpts[..., 2] = np.where(drop, 0, kpts[..., 2])
    valid = valid & (np.random.rand(len(valid)) > 0.05)    # frame dropout (missed detections)
    return kpts, box, valid


# ----------------------------------------------------------------------------------------- metrics
def metrics(y: np.ndarray, p: np.ndarray, n_cls: int) -> dict:
    out = {"n": int(len(y)), "acc": float((y == p).mean()) if len(y) else 0.0, "per_class_f1": {}}
    f1s = []
    for c in range(n_cls):
        tp, fp, fn = ((p == c) & (y == c)).sum(), ((p == c) & (y != c)).sum(), ((p != c) & (y == c)).sum()
        if (y == c).sum() == 0:
            continue
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        out["per_class_f1"][ACTIONS[c]] = round(float(f1), 3)
        f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s)) if f1s else 0.0
    yt, pt = np.isin(y, FALLISH), np.isin(p, FALLISH)
    tp, fp, fn = (yt & pt).sum(), (~yt & pt).sum(), (yt & ~pt).sum()
    out["fall_recall"] = float(tp / max(tp + fn, 1))
    out["fall_precision"] = float(tp / max(tp + fp, 1))
    # the key distinction of this project: fall/fallen vs intentional lie_down/lying
    down = np.isin(y, FALLISH + [A["lie_down"], A["lying"]])
    if down.any():
        out["fall_vs_lying_acc"] = float((np.isin(y[down], FALLISH) == np.isin(p[down], FALLISH)).mean())
    return out


def urfd_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    not_down = y == IGNORE
    down_pred = np.isin(p, FALLISH + [A["lie_down"], A["lying"]])
    out = metrics(y[~not_down], p[~not_down], len(ACTIONS))
    out["false_fall_rate_when_upright"] = float(np.isin(p[not_down], FALLISH).mean()) if not_down.any() else 0.0
    out["false_down_rate_when_upright"] = float(down_pred[not_down].mean()) if not_down.any() else 0.0
    return out


@torch.no_grad()
def predict_labels(model, ds, device, bs=1024, workers=0):
    model.eval()
    ys, ps = [], []
    for x, y in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        with torch.autocast("cuda", enabled=device.startswith("cuda")):
            ps.append(model(x.to(device)).argmax(-1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


# ------------------------------------------------------------------------------------------ train
def train_one(arch, train_ds, val_ds, test_sets, args, device, build=build_model):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build(arch).to(device)
    predict = functools.partial(predict_labels, bs=getattr(args, "eval_batch", 1024), workers=args.workers)
    counts = np.bincount(train_ds.targets[train_ds.targets >= 0], minlength=len(ACTIONS)).astype(float)
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    w = w / w[counts > 0].mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    steps = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    best, best_state, history = -1.0, None, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=device.startswith("cuda")):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        vy, vp = predict(model, val_ds, device)
        m = metrics(vy, vp, len(ACTIONS))
        score = m["macro_f1"]
        history.append({"epoch": ep + 1, "loss": tot / len(loader), **{k: m[k] for k in ("macro_f1", "fall_recall")}})
        print(f"  [{arch}] ep {ep + 1:2d} loss {tot / len(loader):.3f} val macroF1 {score:.3f} "
              f"fallR {m['fall_recall']:.3f} fall-vs-lying {m.get('fall_vs_lying_acc', 0):.3f}", flush=True)
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    result = {"arch": arch, "params": count_params(model), "train_s": round(time.time() - t0),
              "val": metrics(*predict(model, val_ds, device), len(ACTIONS)), "history": history}
    for name, ds in test_sets.items():
        result[name] = urfd_metrics(*predict(model, ds, device)) if name == "test_urfd" else \
            metrics(*predict(model, ds, device), len(ACTIONS))
    return model, result


def build_datasets(datasets: list[str], ds_cls, window: int, stride: int, eval_stride: int = 1):
    """Cross-subject OmniFall train/val/test windows + URFD as a held-out cross-dataset test."""
    split = {s: [q for d in datasets for q in load_omnifall(d, s)] for s in ("train", "val", "test")}
    for s, seqs in split.items():
        print(f"{s}: {len(seqs)} videos from {sorted({q.source for q in seqs})}")
    if not split["val"]:  # tiny datasets: carve a validation set out of train
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(split["train"]))
        k = max(1, len(perm) // 8)
        split["val"] = [split["train"][i] for i in perm[:k]]
        split["train"] = [split["train"][i] for i in perm[k:]]
    train_ds = ds_cls(split["train"], window, stride, augment=True)
    val_ds = ds_cls(split["val"], window, eval_stride, augment=False)
    tests = {"test": ds_cls(split["test"], window, eval_stride, augment=False)} if split["test"] else {}
    urfd = load_urfd()
    if urfd:
        tests["test_urfd"] = ds_cls(urfd, window, eval_stride, augment=False)
    return train_ds, val_ds, tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["GMDCSA24"])
    ap.add_argument("--archs", nargs="+", default=["lstm", "tcn", "transformer", "stgcn"])
    ap.add_argument("--window", type=int, default=30, help="frames at --fps (30 @ 15 FPS = 2 s)")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "models"))
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    train_ds, val_ds, tests = build_datasets(args.datasets, WindowDataset, args.window, args.stride)
    dist = np.bincount(train_ds.targets, minlength=len(ACTIONS))
    print("train windows:", len(train_ds), dict(zip(ACTIONS, dist.tolist())))
    print("val/test windows:", len(val_ds), {k: len(v) for k, v in tests.items()})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for arch in args.archs:
        model, res = train_one(arch, train_ds, val_ds, tests, args, device)
        res["datasets"] = args.datasets
        results.append(res)
        meta = {"arch": arch, "actions": ACTIONS, "window": args.window, "fps": args.fps,
                "datasets": args.datasets, "val_macro_f1": res["val"]["macro_f1"]}
        torch.save({"meta": meta, "state_dict": model.state_dict()}, out / f"action_{arch}.pt")
        print(f"== {arch}: val macroF1 {res['val']['macro_f1']:.3f}", flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    # Model selection on validation only: URFD stays an untouched cross-dataset test.
    best = max(results, key=lambda r: r["val"]["macro_f1"])
    shutil.copyfile(out / f"action_{best['arch']}.pt", out / "action_best.pt")
    print(f"best on validation: {best['arch']} -> {out / 'action_best.pt'}")
    print(f"\n{'arch':12s} {'params':>7s} {'val F1':>7s} {'val fallR':>9s} {'test F1':>8s} {'test fallR':>10s}"
          f" {'URFD fallR':>10s} {'URFD f/l':>9s} {'URFD FA':>8s}")
    for r in results:
        te, u = r.get("test", {}), r.get("test_urfd", {})
        print(f"{r['arch']:12s} {r['params'] / 1e3:6.0f}k {r['val']['macro_f1']:7.3f} {r['val']['fall_recall']:9.3f}"
              f" {te.get('macro_f1', float('nan')):8.3f} {te.get('fall_recall', float('nan')):10.3f}"
              f" {u.get('fall_recall', float('nan')):10.3f} {u.get('fall_vs_lying_acc', float('nan')):9.3f}"
              f" {u.get('false_fall_rate_when_upright', float('nan')):8.3f}")


if __name__ == "__main__":
    main()
