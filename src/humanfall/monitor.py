"""Per-person temporal reasoning: fall vs. intentional lying, recovery, inactivity, escalation.

States
  normal          upright / moving around
  resting         lying on a bed, couch, ... (intentional, no alert)
  lying_floor     lay down slowly on the floor (watched; alert if motionless too long)
  fall_suspected  fast transition to lying -> waiting for recovery
  fall_alert      did not get up after a fall              (CRITICAL)
  still_alert     lying motionless on the floor too long   (CRITICAL)

Independent of the fall state: a hand held to the chest for distress.hold_s while upright raises
"distress" (CRITICAL, possible cardiac distress) and "distress_cleared" once the hand comes away.
"""
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .context import SceneContext, iou
from .features import (LYING, STANDING, UNKNOWN, UPRIGHT, BodyFeatures, body_features, classify_posture,
                       hand_chest_distance)
from .tracking import Person

HISTORY_S = 10.0
MOTION_WINDOW_S = 1.0
HANDOFF_IOU = 0.3         # lost track of a person who is down: min box overlap with the new detection
HANDOFF_RECENT_S = 1.0    # any track lost this recently can be continued by a new ID ...
HANDOFF_FOOT_DIST = 0.75  # ... whose bottom-centre is within this many (old) body heights


def _foot_distance(old: np.ndarray, new: np.ndarray) -> float:
    """Bottom-centre distance between two boxes, in heights of the old box."""
    d = np.hypot((old[0] + old[2] - new[0] - new[2]) / 2, old[3] - new[3])
    return float(d / max(old[3] - old[1], 1.0))

INFO, WARNING, CRITICAL = "info", "warning", "critical"
STATE_LEVEL = {"normal": INFO, "resting": INFO, "lying_floor": INFO,
               "fall_suspected": WARNING, "fall_alert": CRITICAL, "still_alert": CRITICAL}


@dataclass
class Event:
    t: float
    track_id: int
    level: str
    kind: str
    message: str
    box: list[float]


@dataclass
class Sample:
    t: float
    posture: str
    feat: BodyFeatures
    kpts: np.ndarray
    box: np.ndarray


@dataclass
class Track:
    track_id: int
    history: deque = field(default_factory=deque)
    posture: str = UNKNOWN          # smoothed
    state: str = "normal"
    state_since: float = 0.0
    upright_since: float | None = None
    last_seen: float = 0.0
    surface: str | None = None
    lost_reported: bool = False
    probs: dict | None = None       # latest action-model output (None: rules only)
    fall_score: float = 0.0         # max P(fall/fallen) over the recent past
    scored_at: float | None = None  # time of the last action-model call (for the peak-hold decay)
    hand_on_chest_since: float | None = None
    hand_off_since: float | None = None
    distress: bool = False          # distress alert active

    @property
    def last(self) -> Sample:
        return self.history[-1]

    def window(self, t0: float) -> list[Sample]:
        return [s for s in self.history if s.t >= t0]

    def scale(self) -> float:
        return float(np.median([s.feat.scale for s in self.window(self.last.t - 3.0)]))


class FallMonitor:
    def __init__(self, cfg: dict, context: SceneContext, recognizer=None):
        self.f = cfg["fall"]
        self.a = cfg["alerts"]
        self.m = cfg.get("action_model") or {}
        self.d = cfg.get("distress") or {"enabled": False}
        self.context = context
        self.recognizer = recognizer  # ActionRecognizer or None (rule-based transition check)
        self.tracks: dict[int, Track] = {}
        self.alias: dict[int, int] = {}  # tracker ID -> monitor track ID (see _handoff)

    # ------------------------------------------------------------------ evidence
    def _motion(self, tr: Track) -> float:
        """Mean keypoint displacement over the last second, in body heights."""
        now = tr.last
        past = tr.window(now.t - MOTION_WINDOW_S)[0]
        if now.t - past.t < 0.5 * MOTION_WINDOW_S:
            return float("inf")  # not enough history to call anyone still
        ok = (now.kpts[:, 2] >= self.f["kpt_conf"]) & (past.kpts[:, 2] >= self.f["kpt_conf"])
        if ok.sum() < 3:
            centre = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            disp = np.linalg.norm(centre(now.box) - centre(past.box))
        else:
            disp = np.linalg.norm(now.kpts[ok, :2] - past.kpts[ok, :2], axis=1).mean()
        return float(disp / tr.scale())

    def _transition(self, tr: Track) -> dict:
        """How did the person get to lying? The action model decides if loaded, else drop/rotation speed."""
        if tr.probs is not None:
            return {"fall": tr.fall_score >= self.m["fall_threshold"], "model_fall": round(tr.fall_score, 2),
                    "model_top": max(tr.probs, key=tr.probs.get)}
        t = tr.last.t
        win = tr.window(t - self.f["lookback_s"])
        scale = float(np.median([s.feat.scale for s in win[: max(1, len(win) // 2)]]))
        upright_times = [s.t for s in win if s.posture in UPRIGHT]
        onset = next((s.t for s in win if s.posture == LYING and (not upright_times or s.t > upright_times[-1])), t)
        duration = onset - upright_times[-1] if upright_times else float("inf")
        drop = rot = 0.0
        for i, s in enumerate(win):  # peak speeds over ~0.2 s steps
            j = next((k for k in range(i + 1, len(win)) if win[k].t - s.t >= 0.2), None)
            if j is None:
                break
            dt = win[j].t - s.t
            drop = max(drop, (win[j].feat.hip_y - s.feat.hip_y) / scale / dt)
            if not (np.isnan(win[j].feat.torso_angle) or np.isnan(s.feat.torso_angle)):
                rot = max(rot, abs(win[j].feat.torso_angle - s.feat.torso_angle) / dt)
        votes = (duration <= self.f["fast_transition_s"]) + (drop >= self.f["drop_speed"]) + \
                (rot >= self.f["angle_speed"])
        return {"fall": votes >= 2, "duration_s": round(duration, 2), "drop_speed": round(drop, 2),
                "angle_speed": round(rot, 1)}

    # ------------------------------------------------------------------ state machine
    def _set(self, tr: Track, state: str, t: float, kind: str, message: str, events: list) -> None:
        tr.state, tr.state_since = state, t
        level = STATE_LEVEL[state] if kind != "recovered" else WARNING
        events.append(Event(round(t, 2), tr.track_id, level, kind, message, [round(float(v), 1) for v in tr.last.box]))

    def _step(self, tr: Track, t: float, events: list) -> None:
        upright = tr.posture in UPRIGHT
        tr.upright_since = (tr.upright_since or t) if upright else None
        recovered = upright and t - tr.upright_since >= self.a["recover_s"]
        # Sitting up on the floor after a fall is not "recovered"; standing or sitting on furniture is.
        fall_recovered = recovered and (tr.posture == STANDING or tr.surface is not None)
        lying = tr.posture == LYING
        in_state = t - tr.state_since
        where = f"on {tr.surface}" if tr.surface else "on the floor"

        if tr.state == "normal" and lying:
            ev = self._transition(tr)
            if ev["fall"]:
                self._set(tr, "fall_suspected", t, "fall_suspected", f"Possible fall {where} {ev}", events)
            elif tr.surface:
                self._set(tr, "resting", t, "resting", f"Lying down {where} (intentional) {ev}", events)
            else:
                self._set(tr, "lying_floor", t, "lying_floor", f"Lying down slowly {where} {ev}", events)
        elif tr.state in ("resting", "lying_floor"):
            if recovered:
                self._set(tr, "normal", t, "got_up", "Got up", events)
            elif tr.state == "resting" and lying and tr.surface is None and self._transition(tr)["fall"]:
                self._set(tr, "fall_suspected", t, "fall_suspected", "Possible fall from bed/furniture", events)
            elif tr.state == "lying_floor" and in_state >= self.a["floor_still_s"] and \
                    self._motion(tr) < self.f["still_motion"]:
                self._set(tr, "still_alert", t, "motionless", f"Motionless {where} for {in_state:.0f}s", events)
        elif tr.state == "fall_suspected":
            if fall_recovered:
                self._set(tr, "normal", t, "recovered", "Got back up after a fall (log for staff)", events)
            elif in_state >= self.a["confirm_s"]:
                self._set(tr, "fall_alert", t, "fall_confirmed",
                          f"FALL: person still down {where} after {in_state:.0f}s", events)
        elif tr.state in ("fall_alert", "still_alert") and fall_recovered:
            self._set(tr, "normal", t, "resolved", "Person is back up, alert resolved", events)

    def _stayed_put(self, tr: Track, t0: float) -> bool:
        """Feet moved less than distress.max_travel body heights since t0. Someone walking with a hand
        on a bag strap or a phone at the chest keeps going; someone in distress stops."""
        a, b = tr.window(t0)[0].box, tr.last.box
        moved = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, a[3] - b[3])
        return moved / tr.scale() <= self.d["max_travel"]

    def _distress_step(self, tr: Track, t: float, events: list) -> None:
        """Hand held to the chest while upright. The camera cannot tell the cause: report it as possible."""
        if not self.d.get("enabled"):
            return
        near = hand_chest_distance(tr.last.kpts, self.f["kpt_conf"]) <= self.d["max_dist"]  # nan -> False
        if near and tr.state == "normal" and tr.posture != LYING:
            tr.hand_off_since = None
            tr.hand_on_chest_since = tr.hand_on_chest_since or t
            held = t - tr.hand_on_chest_since
            if not tr.distress and held >= self.d["hold_s"] and self._stayed_put(tr, tr.hand_on_chest_since):
                tr.distress = True
                events.append(Event(round(t, 2), tr.track_id, CRITICAL, "distress",
                                    f"Possible cardiac distress: hand on chest for {held:.0f}s",
                                    [round(float(v), 1) for v in tr.last.box]))
            return
        tr.hand_on_chest_since = None
        if tr.distress:
            # Short gaps (a missed wrist, a brief adjustment) do not clear the alert.
            tr.hand_off_since = tr.hand_off_since or t
            if t - tr.hand_off_since >= self.d["clear_s"]:
                tr.distress, tr.hand_off_since = False, None
                events.append(Event(round(t, 2), tr.track_id, INFO, "distress_cleared", "Hand away from chest",
                                    [round(float(v), 1) for v in tr.last.box]))

    def _classify(self, tracks: list[Track], t: float) -> None:
        """Run the action model on every visible track's recent window (one batched GPU call)."""
        if self.recognizer is None or not tracks:
            return
        rec = self.recognizer
        windows = [rec.window_input(tr.window(t - rec.window / rec.fps - 0.5), t) for tr in tracks]
        for tr, p in zip(tracks, rec.predict(windows)):
            tr.probs = dict(zip(rec.actions, p.tolist()))
            fall_now = tr.probs["fall"] + tr.probs["fallen"]
            # Peak-hold: the "fall" motion lasts < 1 s and may end before the lying posture settles.
            # Linear decay from 1 to 0 over hold_s of wall time, whatever the frame rate.
            dt = t - tr.scored_at if tr.scored_at is not None else 0.0
            tr.fall_score = max(fall_now, tr.fall_score - dt / self.m["hold_s"])
            tr.scored_at = t

    def _smooth_posture(self, tr: Track) -> str:
        votes = Counter(s.posture for s in tr.window(tr.last.t - self.f["posture_smooth_s"]) if s.posture != UNKNOWN)
        return votes.most_common(1)[0][0] if votes else tr.posture

    def _handoff(self, people: list[Person], t: float) -> None:
        """Re-attach new track IDs to lost tracks of the same person, so their history survives.

        Two ways a tracker re-spawns someone under a new ID exactly when it matters:
          - during a fall: the box goes from tall to wide in < 1 s and appearance changes, so neither
            motion nor ReID matches. The feet stay put, so the new box's bottom-centre is near the old one.
          - while lying: detections are weak and intermittent; the person barely moves, so the new box
            overlaps the lost one.
        Without this, the new track has no pre-fall history and the fall looks like "already lying".
        """
        present = {p.track_id for p in people}
        for p in people:
            if p.track_id in self.alias:
                p.track_id = self.alias[p.track_id]
                continue
            if p.track_id in self.tracks:
                continue
            best, best_score = None, 0.0
            for tid, tr in self.tracks.items():
                gap = t - tr.last_seen
                if tid in present or gap <= 0:
                    continue
                if tr.state != "normal" and gap <= self.a["lost_keep_s"]:
                    score = iou(tr.last.box, p.box) if iou(tr.last.box, p.box) >= HANDOFF_IOU else 0.0
                elif gap <= HANDOFF_RECENT_S:
                    score = 1.0 - _foot_distance(tr.last.box, p.box) / HANDOFF_FOOT_DIST
                else:
                    continue
                if score > best_score:
                    best, best_score = tr, score
            if best is not None:
                self.alias[p.track_id] = best.track_id
                p.track_id = best.track_id
                present.add(best.track_id)

    def update(self, people: list[Person], t: float) -> list[Event]:
        events: list[Event] = []
        self._handoff(people, t)
        for p in people:
            tr = self.tracks.get(p.track_id)
            if tr is None:
                tr = self.tracks[p.track_id] = Track(p.track_id, state_since=t)
            feat = body_features(p.keypoints, p.box, self.f["kpt_conf"])
            tr.history.append(Sample(t, classify_posture(feat, self.f["lying_angle"], self.f["upright_angle"]),
                                     feat, p.keypoints, p.box))
            while tr.history[0].t < t - HISTORY_S:
                tr.history.popleft()
            tr.last_seen, tr.lost_reported = t, False
            tr.posture = self._smooth_posture(tr)
            tr.surface = self.context.rest_surface(p.box)
        self._classify([self.tracks[p.track_id] for p in people], t)
        for p in people:
            self._step(self.tracks[p.track_id], t, events)
            self._distress_step(self.tracks[p.track_id], t, events)

        seen = {p.track_id for p in people}
        for tid, tr in list(self.tracks.items()):
            if tid in seen:
                continue
            lost_for = t - tr.last_seen
            if tr.state == "fall_suspected" and t - tr.state_since >= self.a["confirm_s"]:
                # Occluded on the ground is still on the ground.
                self._set(tr, "fall_alert", t, "fall_confirmed", "FALL: person still down (occluded)", events)
            if tr.state in ("fall_suspected", "fall_alert", "still_alert") and not tr.lost_reported \
                    and lost_for >= 1.0:
                tr.lost_reported = True
                events.append(Event(round(t, 2), tid, WARNING, "track_lost",
                                    f"Lost sight of person in state {tr.state}", [float(v) for v in tr.last.box]))
            if lost_for > self.a["lost_keep_s"] and tr.state not in ("fall_alert", "still_alert"):
                del self.tracks[tid]
        return events
