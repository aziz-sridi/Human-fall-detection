from dataclasses import dataclass

import pytest

from icu.detection import IncidentDetector, assess_pose, calculate_angle


@dataclass
class Point:
    x: float = 0.5
    y: float = 0.5
    visibility: float = 1.0


def pose(*, fallen: bool = False, hand_on_chest: bool = False) -> list[Point]:
    points = [Point() for _ in range(33)]
    if fallen:
        points[11] = Point(0.30, 0.62)
        points[12] = Point(0.35, 0.62)
        points[23] = Point(0.62, 0.66)
        points[24] = Point(0.67, 0.66)
    else:
        points[11] = Point(0.40, 0.30)
        points[12] = Point(0.60, 0.30)
        points[23] = Point(0.43, 0.62)
        points[24] = Point(0.57, 0.62)

    points[15] = Point(0.25, 0.52)
    points[16] = Point(0.75, 0.52)
    if hand_on_chest:
        points[15] = Point(0.49, 0.40)
    return points


def test_calculate_angle_uses_degrees() -> None:
    assert calculate_angle((1, 0), (0, 0), (0, 1)) == pytest.approx(90)


def test_assess_pose_distinguishes_upright_and_fallen() -> None:
    upright = assess_pose(pose())
    fallen = assess_pose(pose(fallen=True))

    assert upright.fall_candidate is False
    assert fallen.fall_candidate is True
    assert fallen.torso_angle < 45


def test_incident_requires_temporal_confirmation() -> None:
    detector = IncidentDetector(fall_hold_seconds=0.8, cooldown_seconds=5)

    first = detector.update(pose(fallen=True), now=10.0)
    confirmed = detector.update(pose(fallen=True), now=10.9)
    duplicate = detector.update(pose(fallen=True), now=11.0)

    assert first.status == "warning"
    assert confirmed.alert_kind == "fall"
    assert duplicate.alert_kind is None


def test_hand_on_chest_is_a_distress_candidate() -> None:
    result = assess_pose(pose(hand_on_chest=True))
    assert result.distress_candidate is True
    assert result.fall_candidate is False


def test_sustained_hand_on_chest_emits_cardiac_distress_alert() -> None:
    detector = IncidentDetector(distress_hold_seconds=3.0, cooldown_seconds=5)

    first = detector.update(pose(hand_on_chest=True), now=10.0)
    confirmed = detector.update(pose(hand_on_chest=True), now=13.1)

    assert first.status == "warning"
    assert confirmed.alert_kind == "distress"
    assert confirmed.message == "Possible cardiac distress detected"
