"""Run the pose model over dataset videos once and cache per-video keypoint tracks as .npz.

Videos are sampled at a fixed rate (default 15 FPS) so the action model is independent of source FPS.
Datasets used here are (mostly) single-person, so instead of a full tracker we follow one subject:
the detection overlapping the previously followed box, else the most confident/largest person.

Usage:
  python scripts/extract_keypoints.py --dataset le2i
  python scripts/extract_keypoints.py --dir data/urfd --name urfd --crop 320 0 320 240
"""
import argparse
import os
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from humanfall.context import iou  # noqa: E402

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
OMNIFALL_VIDEOS =Path(os.environ.get("OMNIFALL_VIDEOS", Path.home() / ".cache" / "omnifall" / "videos"))


def sampled_frames(path: Path, fps: float, crop):
    """Yield (t, rgb_frame) at ~`fps`, decoding with PyAV (handles AV1 / AVI / MP4)."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        next_t = 0.0
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            if frame.time + 1e-6 < next_t:
                continue
            next_t += 1.0 / fps
            img = frame.to_ndarray(format="bgr24")
            if crop:
                x, y, w, h = crop
                img = img[y:y + h, x:x + w]
            yield float(frame.time), img


def follow_subject(results, prev_box):
    """Pick one person per frame from batched results. Returns (kpts[17,3], box[4], ok)."""
    out = []
    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            out.append(None)
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        kpts = r.keypoints.data.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        idx = None
        if prev_box is not None:
            ious = np.array([iou(b, prev_box) for b in boxes])
            if ious.max() > 0.2:
                idx = int(ious.argmax())
        if idx is None:
            idx = int(np.argmax(confs * np.sqrt(areas)))
        prev_box = boxes[idx]
        out.append((kpts[idx], boxes[idx], confs[idx]))
    return out, prev_box


def extract(model, frames, out: Path, fps: float, batch: int = 32, imgsz: int = 640):
    """frames: iterable of (t_seconds, bgr_image), already sampled at ~fps."""
    times, kpts, boxes, scores = [], [], [], []
    prev_box, buf = None, []

    def flush():
        nonlocal prev_box
        if not buf:
            return
        res = model.predict([f for _, f in buf], imgsz=imgsz, conf=0.2, classes=[0], verbose=False,
                            quantize=16, device=DEVICE)
        picked, prev_box = follow_subject(res, prev_box)
        for (t, _), p in zip(buf, picked):
            times.append(t)
            if p is None:
                kpts.append(np.zeros((17, 3), np.float32)); boxes.append(np.zeros(4, np.float32)); scores.append(0.0)
            else:
                kpts.append(p[0]); boxes.append(p[1]); scores.append(float(p[2]))
        buf.clear()

    h = w = 0
    for t, frame in frames:
        h, w = frame.shape[:2]
        buf.append((t, frame))
        if len(buf) >= batch:
            flush()
    flush()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, t=np.array(times, np.float32), kpts=np.array(kpts, np.float16).reshape(-1, 17, 3),
                        box=np.array(boxes, np.float32).reshape(-1, 4), score=np.array(scores, np.float16),
                        size=np.array([w, h]), fps=np.float32(fps))
    return len(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", help="OmniFall dataset name (videos under the omnifall cache)")
    ap.add_argument("--dir", help="or: any folder of videos")
    ap.add_argument("--name", help="output name for --dir")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--model", default="yolo26s-pose.pt")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(ROOT / "data" / "keypoints"))
    ap.add_argument("--limit", type=int, default=0, help="only first N videos (debug)")
    args = ap.parse_args()

    if args.dataset:
        src, name = OMNIFALL_VIDEOS / args.dataset / "video", args.dataset
    else:
        src, name = Path(args.dir), args.name or Path(args.dir).name
    videos = sorted(p for p in src.rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov"))
    if args.limit:
        videos = videos[:args.limit]
    if not videos:
        sys.exit(f"No videos found under {src}")
    model = YOLO(args.model)
    out_root = Path(args.out) / name
    t0, frames, done = time.time(), 0, 0
    for i, v in enumerate(videos):
        out = out_root / v.relative_to(src).with_suffix(".npz")
        if out.exists():
            continue
        try:
            frames += extract(model, sampled_frames(v, args.fps, args.crop), out, args.fps, args.batch, args.imgsz)
            done += 1
        except Exception as e:  # corrupt/undecodable video: skip, keep going
            print(f"SKIP {v}: {type(e).__name__}: {e}", flush=True)
        if (i + 1) % 25 == 0 or i + 1 == len(videos):
            el = time.time() - t0
            print(f"[{name}] {i + 1}/{len(videos)} videos, {frames} frames, {frames / max(el, 1e-6):.0f} fps",
                  flush=True)
    print(f"DONE {name}: {done} new videos in {time.time() - t0:.0f}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
