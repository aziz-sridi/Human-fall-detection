"""Compare tracker / ReID configurations on a crowd clip (no ground truth needed).

Proxies for identity stability:
  ids_per_person  unique track IDs / mean people visible per frame   (lower = fewer ID switches/fragments)
  mean_life_s     mean track lifetime in seconds                      (higher = longer unbroken tracks)
  fps             end-to-end pose + tracking speed

Usage:  python scripts/bench_trackers.py data/crowd/MOT17-09-SDP.webm
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from humanfall.config import load_config  # noqa: E402
from humanfall.tracking import PoseTracker  # noqa: E402

CONFIGS = {
    "boxmot botsort + osnet_x0_25": ["tracker.name=botsort", "tracker.reid.model=osnet_x0_25_msmt17"],
    "boxmot botsort + osnet_x1_0": ["tracker.name=botsort", "tracker.reid.model=osnet_x1_0_msmt17"],
    "boxmot strongsort + osnet_x1_0": ["tracker.name=strongsort", "tracker.reid.model=osnet_x1_0_msmt17"],
    "boxmot deepocsort + lmbn_n": ["tracker.name=deepocsort", "tracker.reid.model=lmbn_n_market"],
    "boxmot bytetrack (no ReID)": ["tracker.name=bytetrack", "tracker.reid.enabled=false"],
    "ultralytics botsort + auto ReID": ["tracker.backend=ultralytics", "tracker.name=botsort", "tracker.reid.model=auto"],
    "ultralytics bytetrack (no ReID)": ["tracker.backend=ultralytics", "tracker.name=bytetrack"],
}


def bench(video: str, sets: list[str]) -> dict:
    tracker = PoseTracker(load_config(None, sets))
    cap = cv2.VideoCapture(video)
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first, last, per_frame, n, busy = {}, {}, [], 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        people = tracker(frame)
        busy += time.perf_counter() - t0
        for p in people:
            first.setdefault(p.track_id, n)
            last[p.track_id] = n
        per_frame.append(len(people))
        n += 1
    tracker.close()
    mean_people = sum(per_frame) / max(n, 1)
    lives = [(last[i] - first[i] + 1) / fps_src for i in first]
    return {"frames": n, "mean_people": round(mean_people, 1), "unique_ids": len(first),
            "ids_per_person": round(len(first) / max(mean_people, 1e-6), 2),
            "mean_life_s": round(sum(lives) / max(len(lives), 1), 1), "fps": round(n / busy, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    results = {}
    print(f"{'config':34s} {'people':>6s} {'IDs':>5s} {'IDs/person':>10s} {'life s':>7s} {'FPS':>6s}")
    for name, sets in CONFIGS.items():
        r = results[name] = bench(args.video, sets)
        print(f"{name:34s} {r['mean_people']:6.1f} {r['unique_ids']:5d} {r['ids_per_person']:10.2f} "
              f"{r['mean_life_s']:7.1f} {r['fps']:6.1f}", flush=True)
    out = Path(args.out or ROOT / "runs" / f"bench_trackers_{Path(args.video).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
