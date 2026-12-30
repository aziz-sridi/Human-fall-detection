"""Download + convert OmniFall component datasets into data/omnifall_videos/{dataset}/video/...

Usage: python scripts/download_datasets.py GMDCSA24 caucafall le2i mcfd of-syn
All sources used here are public; licences are academic / non-commercial (see the OmniFall README).
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMNIFALL_ROOT", str(ROOT / "data" / "omnifall_videos"))
os.environ.setdefault("OMNIFALL_DOWNLOAD_DIR", str(ROOT / "data" / "downloads"))
# ffmpeg (from imageio-ffmpeg) is copied next to the venv python
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
Path(os.environ["OMNIFALL_ROOT"]).mkdir(parents=True, exist_ok=True)

import omnifall  # noqa: E402

for name in sys.argv[1:]:
    t0 = time.time()
    try:
        path = omnifall.prepare(name, consent=True, workers=8)
        print(f"DONE {name} -> {path} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:  # keep going with the other datasets
        print(f"FAILED {name}: {type(e).__name__}: {e}", flush=True)
