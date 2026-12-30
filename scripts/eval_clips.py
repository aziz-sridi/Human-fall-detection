"""Clip-level evaluation: run the pipeline on labelled clips and report fall detection metrics.

A clip is labelled by its file name: names starting with "fall" are falls, everything else is an ADL
(activity of daily living, i.e. must NOT raise a fall). A clip counts as "fall detected" if any
fall_suspected / fall_confirmed event fires. URFD clips end a few seconds after the fall, so
confirmation (which waits alerts.confirm_s) cannot be measured on them.

  python scripts/eval_clips.py data/urfd --set source.crop=[320,0,320,240]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from humanfall.config import load_config  # noqa: E402
from humanfall.pipeline import run  # noqa: E402

FALL_KINDS = {"fall_suspected", "fall_confirmed"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", help="folder of videos")
    ap.add_argument("--config")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="runs/eval", help="where per-clip runs and the report are written")
    ap.add_argument("--save-video", action="store_true")
    args = ap.parse_args()

    clips = sorted(p for p in Path(args.clips).iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov"})
    if not clips:
        sys.exit(f"No videos in {args.clips}")
    rows = []
    for clip in clips:
        cfg = load_config(args.config, args.set + [
            f"source.path={clip.as_posix()}", "output.show=false", f"output.dir={args.out}",
            f"output.name={clip.stem}", f"output.save_video={str(args.save_video).lower()}"])
        run_dir = run(cfg)
        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
        falls = [e for e in events if e["kind"] in FALL_KINDS]
        rows.append({"clip": clip.name, "is_fall": clip.name.lower().startswith("fall"),
                     "detected": bool(falls), "first_t": falls[0]["t"] if falls else None,
                     "kinds": sorted({e["kind"] for e in events})})
        r = rows[-1]
        ok = r["detected"] == r["is_fall"]
        print(f"{'OK  ' if ok else 'MISS' if r['is_fall'] else 'FA  '} {clip.name:24} {r['kinds']}", flush=True)

    tp = sum(r["is_fall"] and r["detected"] for r in rows)
    fn = sum(r["is_fall"] and not r["detected"] for r in rows)
    fp = sum(not r["is_fall"] and r["detected"] for r in rows)
    tn = sum(not r["is_fall"] and not r["detected"] for r in rows)
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    summary = {"clips": len(rows), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
               "recall": round(recall, 3), "precision": round(precision, 3),
               "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 3),
               "specificity": round(tn / max(tn + fp, 1), 3)}
    report = Path(args.out) / "report.json"
    report.write_text(json.dumps({"summary": summary, "overrides": args.set, "clips": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
