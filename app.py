"""Caregiver dashboard: live annotated feed, per-person status and alerts in the browser.

Examples
  python app.py                                  # webcam 0, http://127.0.0.1:5000
  python app.py --source data/samples/fall-01-cam0.mp4 --set source.crop=[320,0,320,240]
  python app.py --source rtsp://camera/stream --host 0.0.0.0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from humanfall.config import load_config  # noqa: E402
from humanfall.web import create_app  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file merged over configs/default.yaml")
    ap.add_argument("--source", default="0", help="webcam index, video path or stream URL (default: 0)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    ap.add_argument("--location", default="Monitored room", help="label shown on the dashboard")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to reach it from other devices")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()

    cfg = load_config(args.config, [*args.set, f"source.path={args.source}", "output.show=false"])
    app = create_app(cfg, location=args.location)
    print(f"Dashboard on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)
