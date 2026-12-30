"""Download a subset of UP-Fall camera archives and extract keypoints straight from the PNG frames.

The full release is 1,118 archives (tens of GB); on a slow link we take a representative subset:
every subject and activity (5 fall types + walk/stand/sit/pick-up/jump/lay down), chosen trials/cameras.
Downloads run in parallel threads; the GPU extracts each archive as soon as it lands.
Frame times come from the timestamp in each PNG name (UP-Fall has a variable frame rate), relative to
the first frame, matching how OmniFall's labels/up_fall.csv is timed.

Usage:  python scripts/fetch_upfall.py --trials 1 --cameras 1
"""
import argparse
import json
import queue
import sys
import threading
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import requests
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from extract_keypoints import extract  # noqa: E402

LINKS = ROOT / "data" / "omnifall" / "up_fall_links.json"
ZIPS = ROOT / "data" / "downloads" / "up_fall_zips"
OUT = ROOT / "data" / "keypoints" / "up_fall"
URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
# UP-Fall activities: 1-5 falls, 6 walk, 7 stand, 8 sit, 9 pick up, 10 jump, 11 lay down
PRIORITY = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 11: 0, 8: 1, 9: 2, 6: 3, 7: 3, 10: 3}


def frame_time(name: str) -> datetime:
    stem, micro = name.rsplit(".", 2)[:2]
    return datetime.strptime(stem, "%Y-%m-%dT%H_%M_%S") + timedelta(microseconds=int(micro))


def zip_frames(path: Path, fps: float):
    with zipfile.ZipFile(path) as z:
        names = sorted((n for n in z.namelist() if n.lower().endswith(".png")), key=lambda n: frame_time(Path(n).name))
        if not names:
            raise RuntimeError("no PNG frames")
        t0, next_t = frame_time(Path(names[0]).name), 0.0
        for n in names:
            t = (frame_time(Path(n).name) - t0).total_seconds()
            if t + 1e-6 < next_t:
                continue
            next_t += 1.0 / fps
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                yield t, img


def download(key: str, file_id: str) -> Path:
    dst = ZIPS / (key.replace("/", "__") + ".zip")
    if dst.exists():
        return dst
    tmp = dst.with_suffix(".part")
    for attempt in range(3):
        try:
            with requests.get(URL.format(file_id), stream=True, timeout=60) as r:
                r.raise_for_status()
                if "text/html" in r.headers.get("content-type", ""):
                    raise RuntimeError("Drive returned an HTML page (quota/confirm)")
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.replace(dst)
            return dst
        except Exception as e:  # transient network errors: retry
            print(f"retry {attempt + 1} {key}: {e}", flush=True)
            time.sleep(5)
    raise RuntimeError(f"download failed: {key}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, nargs="+", default=[1])
    ap.add_argument("--cameras", type=int, nargs="+", default=[1])
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 18)))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fps", type=float, default=15.0)
    args = ap.parse_args()

    links = json.loads(LINKS.read_text())
    wanted = []
    for key, fid in sorted(links.items()):
        name = key.rsplit("/", 1)[-1]  # Subject1Activity1Trial1Camera1
        s, rest = name[len("Subject"):].split("Activity")
        a, rest = rest.split("Trial")
        tr, cam = rest.split("Camera")
        if int(s) in args.subjects and int(tr) in args.trials and int(cam) in args.cameras:
            if not (OUT / f"{key}.npz").exists():
                wanted.append((PRIORITY.get(int(a), 9), int(s), key, fid))
    # Slow link: fetch the informative activities (falls, laying down, sitting) for every subject first.
    wanted = [(key, fid) for *_, key, fid in sorted(wanted)]
    print(f"{len(wanted)} archives to fetch", flush=True)
    ZIPS.mkdir(parents=True, exist_ok=True)

    todo, ready = queue.Queue(), queue.Queue()
    for item in wanted:
        todo.put(item)

    def worker():
        while True:
            try:
                key, fid = todo.get_nowait()
            except queue.Empty:
                return
            try:
                ready.put((key, download(key, fid)))
            except Exception as e:
                print(f"FAIL {key}: {e}", flush=True)
                ready.put((key, None))

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for th in threads:
        th.start()

    model = YOLO("yolo26s-pose.pt")
    t0, nbytes = time.time(), 0
    for i in range(len(wanted)):
        key, path = ready.get()
        if path is None:
            continue
        nbytes += path.stat().st_size
        try:
            n = extract(model, zip_frames(path, args.fps), OUT / f"{key}.npz", args.fps)
        except Exception as e:
            print(f"SKIP {key}: {type(e).__name__}: {e}", flush=True)
            continue
        el = time.time() - t0
        print(f"[{i + 1}/{len(wanted)}] {key.rsplit('/', 1)[-1]} {n} frames | {nbytes / el / 1e6:.2f} MB/s",
              flush=True)
    print("DONE up_fall", flush=True)


if __name__ == "__main__":
    main()
