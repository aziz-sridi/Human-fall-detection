"""Command-line entry point for the ICU monitoring dashboard."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from icu import create_app
from icu.monitor import VideoMonitor


def parse_source(value: str) -> int | str:
    """Return a camera index for digits, otherwise a validated video path or URL."""
    if value.isdigit():
        return int(value)

    if value.startswith(("rtsp://", "http://", "https://")):
        return value

    path = Path(value).expanduser()
    if not path.exists():
        raise argparse.ArgumentTypeError(f"Video source does not exist: {path}")
    return str(path.resolve())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the ICU camera-based fall-detection prototype."
    )
    parser.add_argument(
        "--source",
        default=0,
        type=parse_source,
        help="Camera index, video path, or stream URL. Default: 0",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=5000, type=int)
    parser.add_argument("--debug", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    app = create_app(
        {
            "LOCATION_LABEL": os.getenv("ICU_LOCATION", "Demo room"),
            "EMERGENCY_CONTACTS": os.getenv("ICU_EMERGENCY_CONTACTS", "Not configured"),
        }
    )
    monitor = VideoMonitor(app.extensions["icu_state"], source=args.source)
    app.extensions["icu_monitor"] = monitor
    monitor.start()

    try:
        app.run(host=args.host, port=args.port, debug=args.debug, threaded=True, use_reloader=False)
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()
