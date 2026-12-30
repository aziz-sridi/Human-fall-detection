import math

from conftest import FPS, Clock, blend, box_of, lying, standing

from humanfall.context import SceneContext
from humanfall.features import LYING, STANDING, body_features, classify_posture, hand_chest_distance
from humanfall.monitor import FallMonitor


def test_synthetic_postures(cfg):
    f = cfg["fall"]
    for k, want in ((standing(), STANDING), (lying(), LYING)):
        feat = body_features(k, box_of(k), f["kpt_conf"])
        assert classify_posture(feat, f["lying_angle"], f["upright_angle"]) == want


def test_fast_fall_is_confirmed(clock):
    clock.hold(standing(), 2.0)
    clock.feed(blend(standing(), lying(), int(0.4 * FPS)))
    clock.hold(lying(), 7.0)
    kinds = clock.kinds()
    assert "fall_suspected" in kinds and "fall_confirmed" in kinds
    assert clock.monitor.tracks[1].state == "fall_alert"


def test_fall_then_getting_up_is_logged_not_alerted(clock):
    clock.hold(standing(), 2.0)
    clock.feed(blend(standing(), lying(), int(0.4 * FPS)))
    clock.hold(lying(), 2.0)
    clock.feed(blend(lying(), standing(), int(1.5 * FPS)))
    clock.hold(standing(), 2.0)
    kinds = clock.kinds()
    assert "fall_suspected" in kinds and "recovered" in kinds and "fall_confirmed" not in kinds


def test_slow_lie_down_on_floor_is_not_a_fall(clock):
    clock.hold(standing(), 2.0)
    clock.feed(blend(standing(), lying(), int(4.0 * FPS)))
    clock.hold(lying(), 6.0)
    kinds = clock.kinds()
    assert "lying_floor" in kinds
    assert not {"fall_suspected", "fall_confirmed"} & set(kinds)


def test_lying_on_a_bed_zone_is_resting(make_monitor):
    bed = {"name": "bed", "polygon": [[100, 300], [600, 300], [600, 460], [100, 460]]}
    clock = Clock(make_monitor(zones=[bed]))
    clock.hold(standing(), 2.0)
    clock.feed(blend(standing(), lying(), int(3.0 * FPS)))
    clock.hold(lying(), 6.0)
    assert "resting" in clock.kinds()
    assert clock.monitor.tracks[1].state == "resting"


def test_new_track_id_mid_fall_keeps_the_history(clock):
    """Trackers often re-spawn the person under a new ID during the fall itself."""
    frames = blend(standing(), lying(), int(0.4 * FPS))
    clock.hold(standing(), 2.0)
    clock.feed(frames[:6], tid=1)
    clock.feed(frames[6:], tid=7)
    clock.hold(lying(), 7.0, tid=7)
    falls = [e for e in clock.events if e.kind == "fall_confirmed"]
    assert falls and all(e.track_id == 1 for e in falls)


def test_hand_chest_distance():
    assert hand_chest_distance(standing(hand_on_chest=True), 0.3) < 0.2
    assert hand_chest_distance(standing(), 0.3) > 0.6
    k = standing()
    k[[9, 10], 2] = 0  # wrists not visible
    assert math.isnan(hand_chest_distance(k, 0.3))
    k = standing(hand_on_chest=True)
    k[5, 2] = 0  # half out of frame: one shoulder missing, chest point would be a guess
    assert math.isnan(hand_chest_distance(k, 0.3))


def test_hand_on_chest_raises_and_clears_distress(clock):
    clock.hold(standing(), 1.0)
    clock.hold(standing(hand_on_chest=True), 4.0)
    assert clock.kinds().count("distress") == 1
    assert clock.monitor.tracks[1].distress
    clock.hold(standing(), 2.0)
    assert "distress_cleared" in clock.kinds()
    assert not clock.monitor.tracks[1].distress


def test_brief_hand_on_chest_is_ignored(clock):
    clock.hold(standing(), 1.0)
    for _ in range(3):
        clock.hold(standing(hand_on_chest=True), 2.0)
        clock.hold(standing(), 0.5)
    assert "distress" not in clock.kinds()


def test_walking_with_hand_at_chest_is_not_distress(clock):
    """Holding a bag strap or phone at the chest while walking past the camera."""
    clock.hold(standing(), 1.0)
    clock.feed([standing(cx=100 + 4 * i, hand_on_chest=True) for i in range(int(5 * FPS))])
    assert "distress" not in clock.kinds()


def test_distress_can_be_disabled(cfg):
    c ={**cfg, "distress": {**cfg["distress"], "enabled": False}}
    clock = Clock(FallMonitor(c, SceneContext(c)))
    clock.hold(standing(hand_on_chest=True), 5.0)
    assert "distress" not in clock.kinds()
