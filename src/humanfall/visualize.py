"""Overlay drawing: skeletons, track IDs, per-person state, furniture, alert banner."""
import cv2
import numpy as np

from .monitor import FallMonitor

SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
STATE_COLOR = {  # BGR
    "normal": (80, 200, 80), "resting": (220, 160, 40), "lying_floor": (0, 220, 255),
    "fall_suspected": (0, 140, 255), "fall_alert": (0, 0, 255), "still_alert": (0, 0, 255),
}


def draw(frame: np.ndarray, people, monitor: FallMonitor, context, kpt_conf: float, fps: float) -> np.ndarray:
    out = frame.copy()
    for s in context.surfaces:
        x1, y1, x2, y2 = s.box.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (150, 150, 150), 1)
        cv2.putText(out, s.label, (x1 + 2, y1 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    for name, poly in context.zones:
        cv2.polylines(out, [poly], True, (220, 160, 40), 1)
        cv2.putText(out, name, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 160, 40), 1)

    for p in people:
        tr = monitor.tracks.get(p.track_id)
        state = tr.state if tr else "normal"
        color = STATE_COLOR[state]
        if tr and tr.distress:
            state, color = f"{state} + DISTRESS", (0, 0, 255)
        k = p.keypoints
        for a, b in SKELETON:
            if k[a, 2] >= kpt_conf and k[b, 2] >= kpt_conf:
                cv2.line(out, tuple(k[a, :2].astype(int)), tuple(k[b, :2].astype(int)), color, 2)
        for x, y, c in k:
            if c >= kpt_conf:
                cv2.circle(out, (int(x), int(y)), 2, (255, 255, 255), -1)
        x1, y1, x2, y2 = p.box.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        action = ""
        if tr and tr.probs:
            top = max(tr.probs, key=tr.probs.get)
            action = f" | {top} {tr.probs[top]:.0%}"
        label = f"#{p.track_id} {tr.posture if tr else ''} | {state}{action}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    alerts = [f"#{tr.track_id} {tr.state}" for tr in monitor.tracks.values() if tr.state in ("fall_alert", "still_alert")]
    alerts += [f"#{tr.track_id} distress" for tr in monitor.tracks.values() if tr.distress]
    if alerts:
        text = "ALERT: " + ", ".join(alerts)
        cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 255), -1)
        cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(out, f"{fps:.0f} FPS", (out.shape[1] - 70, out.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return out
