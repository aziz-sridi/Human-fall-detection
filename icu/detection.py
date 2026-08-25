"""Pure pose heuristics and temporal incident confirmation.

The functions in this module intentionally avoid importing MediaPipe. That keeps the
decision logic testable and allows callers to pass any sequence of landmark-like
objects with ``x``, ``y``, and optional ``visibility`` attributes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class Landmark(Protocol):
    x: float
    y: float
    visibility: float


# MediaPipe Pose landmark indexes.
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24


@dataclass(frozen=True)
class PoseAssessment:
    fall_candidate: bool
    distress_candidate: bool
    torso_angle: float
    fall_score: float
    distress_score: float


@dataclass(frozen=True)
class DetectionResult:
    status: str
    message: str
    alert_kind: str | None
    confidence: float
    assessment: PoseAssessment


def calculate_angle(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float:
    """Return the smaller angle ABC in degrees."""
    first = math.atan2(a[1] - b[1], a[0] - b[0])
    second = math.atan2(c[1] - b[1], c[0] - b[0])
    angle = abs(math.degrees(second - first))
    return 360 - angle if angle > 180 else angle


def assess_pose(landmarks: Sequence[Landmark], min_visibility: float = 0.45) -> PoseAssessment:
    required = (
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_WRIST,
        RIGHT_WRIST,
        LEFT_HIP,
        RIGHT_HIP,
    )
    if len(landmarks) <= max(required):
        raise ValueError("Expected a complete pose landmark sequence")

    if any(getattr(landmarks[index], "visibility", 1.0) < min_visibility for index in required):
        return PoseAssessment(False, False, 90.0, 0.0, 0.0)

    left_shoulder = landmarks[LEFT_SHOULDER]
    right_shoulder = landmarks[RIGHT_SHOULDER]
    left_hip = landmarks[LEFT_HIP]
    right_hip = landmarks[RIGHT_HIP]
    left_wrist = landmarks[LEFT_WRIST]
    right_wrist = landmarks[RIGHT_WRIST]

    shoulder_mid = _midpoint(left_shoulder, right_shoulder)
    hip_mid = _midpoint(left_hip, right_hip)
    torso_dx = hip_mid[0] - shoulder_mid[0]
    torso_dy = hip_mid[1] - shoulder_mid[1]
    torso_angle = math.degrees(math.atan2(abs(torso_dy), abs(torso_dx) + 1e-9))

    shoulder_width = max(_distance(left_shoulder, right_shoulder), 1e-6)
    body_is_low = shoulder_mid[1] > 0.43 and hip_mid[1] > 0.53
    fall_score = _clamp((55.0 - torso_angle) / 35.0)
    fall_candidate = torso_angle < 45.0 and body_is_low

    chest = (shoulder_mid[0], shoulder_mid[1] + shoulder_width * 0.55)
    left_distance = _point_distance((left_wrist.x, left_wrist.y), chest) / shoulder_width
    right_distance = _point_distance((right_wrist.x, right_wrist.y), chest) / shoulder_width
    closest_hand = min(left_distance, right_distance)
    distress_score = _clamp((1.05 - closest_hand) / 0.75)
    distress_candidate = closest_hand < 0.7 and not fall_candidate

    return PoseAssessment(
        fall_candidate=fall_candidate,
        distress_candidate=distress_candidate,
        torso_angle=round(torso_angle, 1),
        fall_score=round(fall_score, 3),
        distress_score=round(distress_score, 3),
    )


class IncidentDetector:
    """Confirm pose candidates over time and suppress duplicate alerts."""

    def __init__(
        self,
        fall_hold_seconds: float = 0.8,
        distress_hold_seconds: float = 3.0,
        cooldown_seconds: float = 8.0,
    ) -> None:
        self.fall_hold_seconds = fall_hold_seconds
        self.distress_hold_seconds = distress_hold_seconds
        self.cooldown_seconds = cooldown_seconds
        self._fall_started: float | None = None
        self._distress_started: float | None = None
        self._last_alert = -math.inf

    def update(self, landmarks: Sequence[Landmark], now: float) -> DetectionResult:
        assessment = assess_pose(landmarks)
        self._fall_started = _candidate_start(assessment.fall_candidate, self._fall_started, now)
        self._distress_started = _candidate_start(
            assessment.distress_candidate, self._distress_started, now
        )

        fall_elapsed = _elapsed(self._fall_started, now)
        distress_elapsed = _elapsed(self._distress_started, now)
        cooldown_ready = now - self._last_alert >= self.cooldown_seconds

        if fall_elapsed >= self.fall_hold_seconds and cooldown_ready:
            self._last_alert = now
            return DetectionResult(
                "emergency",
                "Possible fall detected",
                "fall",
                max(0.75, assessment.fall_score),
                assessment,
            )

        if distress_elapsed >= self.distress_hold_seconds and cooldown_ready:
            self._last_alert = now
            return DetectionResult(
                "emergency",
                "Possible cardiac distress detected",
                "distress",
                max(0.7, assessment.distress_score),
                assessment,
            )

        if assessment.fall_candidate or assessment.distress_candidate:
            return DetectionResult(
                "warning",
                "Checking unusual movement",
                None,
                max(assessment.fall_score, assessment.distress_score),
                assessment,
            )

        return DetectionResult("monitoring", "Movement looks normal", None, 0.0, assessment)


def _candidate_start(candidate: bool, started: float | None, now: float) -> float | None:
    if not candidate:
        return None
    return now if started is None else started


def _elapsed(started: float | None, now: float) -> float:
    return 0.0 if started is None else now - started


def _midpoint(first: Landmark, second: Landmark) -> tuple[float, float]:
    return ((first.x + second.x) / 2, (first.y + second.y) / 2)


def _distance(first: Landmark, second: Landmark) -> float:
    return _point_distance((first.x, first.y), (second.x, second.y))


def _point_distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
