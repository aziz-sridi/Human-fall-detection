"""Cache downscaled RGB frames for the video action model, aligned 1:1 with the cached keypoint tracks.

For every data/keypoints/<dataset>/<rel>.npz, the source video is decoded again with the *same* frame
sampler that produced the keypoints, so frame i of data/frames/<dataset>/<rel>.npy is the image of
keypoint sample i. Frames are stored uint8, longest side video_model.FRAME_MAX_SIDE, as plain .npy
so the training loader can memory-map them.

Usage
  python scripts/extract_frames.py                    # GMDCSA24, up_fall, urfd
  python scripts/extract_frames.py --datasets urfd
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from extract_keypoints import sampled_frames  # noqa: E402
from fetch_upfall import ZIPS, zip_frames  # noqa: E402
from humanfall.video_model import downscale  # noqa: E402

KP_ROOT, OUT_ROOT = ROOT / "data" / "keypoints", ROOT / "data" / "frames"


def source(dataset: str, rel: Path, fps: float):
    if dataset == "GMDCSA24":
        return sampled_frames(ROOT / "data" / "gmdcsa24" / rel.with_suffix(".mp4"), fps, None)
    if dataset == "up_fall":
        return zip_frames(ZIPS / (rel.with_suffix("").as_posix().replace("/", "__") + ".zip"), fps)
    if dataset == "urfd":
        return sampled_frames(ROOT / "data" / "urfd" / rel.with_suffix(".mp4"), fps, (320, 0, 320, 240))
    raise ValueError(dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["GMDCSA24", "up_fall", "urfd"])
    args = ap.parse_args()
    for ds in args.datasets:
        npzs = sorted((KP_ROOT / ds).rglob("*.npz"))
        worst = 0.0
        for i, npz in enumerate(npzs):
            rel = npz.relative_to(KP_ROOT / ds)
            out = (OUT_ROOT / ds / rel).with_suffix(".npy")
            if out.exists():
                continue
            kp = np.load(npz)
            t_kp = kp["t"]
            ts, frames = [], []
            for t, img in source(ds, rel, float(kp["fps"])):
                ts.append(t)
                frames.append(downscale(img)[0])
            ts = np.array(ts)
            # Same sampler -> same times; match by time anyway so a rare decode difference cannot shift labels.
            idx = np.abs(ts[None, :] - t_kp[:, None]).argmin(1)
            err = float(np.abs(ts[idx] - t_kp).max())
            worst = max(worst, err)
            if err > 0.05:
                print(f"SKIP {ds}/{rel}: frame times differ from keypoints by {err:.3f}s", flush=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, np.stack([frames[j] for j in idx]))
            if i % 10 == 0:
                print(f"[{ds} {i + 1}/{len(npzs)}] {rel} {len(idx)} frames", flush=True)
        print(f"DONE {ds}: {len(npzs)} videos, worst time mismatch {worst * 1000:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
