"""Run the fall-detection pipeline.

Examples
  python run.py --source 0                                   # webcam
  python run.py --source data/samples/fall-01-cam0.mp4 --set source.crop=[320,0,320,240]
  python run.py --source video.mp4 --set tracker.name=strongsort tracker.reid.model=osnet_x1_0_msmt17
  python run.py --source video.mp4 --set tracker.backend=ultralytics tracker.reid.model=auto
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from humanfall.config import load_config  # noqa: E402
from humanfall.pipeline import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file merged over configs/default.yaml")
    ap.add_argument("--source", help="webcam index, video path or stream URL")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    ap.add_argument("--no-show", action="store_true", help="do not open a preview window")
    args = ap.parse_args()

    overrides = list(args.set)
    if args.source is not None:
        overrides.append(f"source.path={args.source}")
    if args.no_show:
        overrides.append("output.show=false")
    out = run(load_config(args.config, overrides))
    print(f"Run saved to {out}")
