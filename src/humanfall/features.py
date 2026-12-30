"""Per-frame body geometry from COCO-17 keypoints. Shared by the live monitor and training scripts."""
import math
from dataclasses import dataclass

import numpy as np

L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST, L_HIP, R_HIP, L_KNEE, R_KNEE = 5, 6, 9, 10, 11, 12, 13, 14
CHEST_DOWN = 0.3  # chest point: this fraction of the way from the shoulder centre to the hip centre

LYING, SITTING, STANDING, BENT, UNKNOWN = "lying", "sitting", "standing", "bent", "unknown"
UPRIGHT = {SITTING, STANDING}
LYING_MIN_ASPECT = 0.8  # bbox width/height


@dataclass
class BodyFeatures:
    torso_angle: float   # deg between hip->shoulder and vertical-up; 0 upright, 90 horizontal, 180 head-down
    thigh_angle: float   # deg between hip->knee and vertical-down; 0 standing, ~90 sitting (side view)
    torso_len: float     # px
    thigh_len: float     # px
    hip_y: float         # px, image y of hip centre (bbox centre if hips missing)
    aspect: float        # bbox width / height
    scale: float         # px, rough body-height estimate for normalisation


def _mid(kpts: np.ndarray, a: int, b: int, conf: float) -> np.ndarray | None:
    pts = [kpts[i, :2] for i in (a, b) if kpts[i, 2] >= conf]
    return np.mean(pts, axis=0) if pts else None


def body_features(kpts: np.ndarray, box: np.ndarray, kpt_conf: float) -> BodyFeatures:
    w, h = float(box[2] - box[0]), float(box[3] - box[1])
    shoulder = _mid(kpts, L_SHOULDER, R_SHOULDER, kpt_conf)
    hip = _mid(kpts, L_HIP, R_HIP, kpt_conf)
    knee = _mid(kpts, L_KNEE, R_KNEE, kpt_conf)

    torso_angle = torso_len = thigh_angle = thigh_len = math.nan
    if shoulder is not None and hip is not None:
        dx, dy = shoulder - hip
        torso_len = math.hypot(dx, dy)
        torso_angle = math.degrees(math.atan2(abs(dx), -dy))
    if hip is not None and knee is not None:
        dx, dy = knee - hip
        thigh_len = math.hypot(dx, dy)
        thigh_angle = math.degrees(math.atan2(abs(dx), dy))

    scale = 3.0 * torso_len if torso_len == torso_len and torso_len > 5 else max(w, h)
    hip_y = float(hip[1]) if hip is not None else float((box[1] + box[3]) / 2)
    return BodyFeatures(torso_angle, thigh_angle, torso_len, thigh_len, hip_y, w / max(h, 1.0), scale)


def hand_chest_distance(kpts: np.ndarray, kpt_conf: float) -> float:
    """Distance from the closest visible wrist to the chest, in torso lengths (nan if not measurable).

    Needs the whole torso: with one shoulder or hip missing (person half out of frame, side view) the
    chest point is guessed from one side and any arm hanging nearby looks like a hand on the chest.
    """
    if (kpts[[L_SHOULDER, R_SHOULDER, L_HIP, R_HIP], 2] < kpt_conf).any():
        return math.nan
    shoulder = _mid(kpts, L_SHOULDER, R_SHOULDER, kpt_conf)
    hip = _mid(kpts, L_HIP, R_HIP, kpt_conf)
    wrists = [kpts[i, :2] for i in (L_WRIST, R_WRIST) if kpts[i, 2] >= kpt_conf]
    if not wrists:
        return math.nan
    torso = float(np.linalg.norm(hip - shoulder))
    if torso < 5:
        return math.nan
    chest = shoulder + CHEST_DOWN * (hip - shoulder)
    return min(float(np.linalg.norm(w - chest)) for w in wrists) / torso


def classify_posture(f: BodyFeatures, lying_angle: float, upright_angle: float) -> str:
    """Single-frame posture from geometry (rule-based; replaced by the learned model on day 2)."""
    if math.isnan(f.torso_angle):
        return LYING if f.aspect > 1.4 else UNKNOWN
    # A horizontal torso inside a tall box is someone bending, kneeling or crouching, not lying.
    if (f.torso_angle >= lying_angle and f.aspect >= LYING_MIN_ASPECT) or (f.torso_angle >= 45 and f.aspect > 1.2):
        return LYING
    if f.torso_angle <= upright_angle:
        if math.isnan(f.thigh_angle):
            return STANDING if f.aspect < 0.6 else SITTING
        thigh_short = f.thigh_len < 0.5 * f.torso_len  # thigh pointing at the camera
        return SITTING if f.thigh_angle > 50 or thigh_short else STANDING
    return BENT
