"""Canonical upper-body + 21-pt hands + 68-pt face pose processing for ASL puppet production.

Designed around COCO-WholeBody 133 keypoints (as output by DWPose / RTMPose via ``rtmlib``),
with One-Euro smoothing, dropped-hand interpolation, signer-invariant canonical normalization,
optional fixed-bone-length arm retargeting, 2D palm-facing normals, and facial non-manual
marker (NMM) feature extraction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# COCO-WholeBody 133 index layout
UPPER_BODY_INDICES = np.arange(0, 13, dtype=np.int64)  # nose, eyes, ears, shoulders, elbows, wrists, hips (13)
FACE_INDICES = np.arange(23, 91, dtype=np.int64)  # 68-point face (68)
LEFT_HAND_INDICES = np.arange(91, 112, dtype=np.int64)  # 21-point left hand (21)
RIGHT_HAND_INDICES = np.arange(112, 133, dtype=np.int64)  # 21-point right hand (21)

# Packed canonical tensor layout: [T, 123, 2]
#   0..12   -> upper body (13)
#   13..33  -> left hand (21)
#   34..54  -> right hand (21)
#   55..122 -> face (68)
CANONICAL_TOTAL_POINTS = 13 + 21 + 21 + 68
SLICE_BODY = slice(0, 13)
SLICE_LHAND = slice(13, 34)
SLICE_RHAND = slice(34, 55)
SLICE_FACE = slice(55, 123)

# Within UPPER_BODY_INDICES (0..12)
IDX_NOSE = 0
IDX_LEYE = 1
IDX_REYE = 2
IDX_LSHOULDER = 5
IDX_RSHOULDER = 6
IDX_LELBOW = 7
IDX_RELBOW = 8
IDX_LWRIST = 9
IDX_RWRIST = 10
IDX_LHIP = 11
IDX_RHIP = 12

# Canonical bone lengths in shoulder-width units
CANONICAL_UPPER_ARM = 0.78
CANONICAL_FOREARM = 0.72
CANONICAL_HAND_SCALE = 0.24  # wrist-to-middle-MCP distance in shoulder-width units


@dataclass(frozen=True)
class CanonicalClip:
    """Processed, signer-invariant ASL pose clip ready for viewer playback or tokenization."""

    fps: float
    # [T, 123, 2] float32 in canonical coordinates:
    # origin = clip-median mid-shoulder, +x right (viewer), +y down, unit = shoulder width.
    xy: np.ndarray
    # [T, 123] float32 confidence in [0, 1]
    conf: np.ndarray
    # [T, 2] float32 palm-facing score in [-1, 1] for (left_hand, right_hand); >0 = palm faces camera
    palm_facing: np.ndarray
    # Dict of per-frame 1D float32 NMM signals: brow_raise, brow_furrow, eye_open, mouth_open, head_yaw, head_roll
    nmm: dict[str, np.ndarray]
    # Clip-level diagnostic quality & NMM summary metrics
    stats: dict[str, float]


def extract_wholebody_parts(keypoints_133: np.ndarray, scores_133: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack raw COCO-WholeBody [T, 133, 2] and [T, 133] into canonical 123-point order."""
    if keypoints_133.ndim != 3 or keypoints_133.shape[1] < 133 or keypoints_133.shape[2] < 2:
        raise ValueError(f"Expected keypoints shape [T, >=133, >=2], got {keypoints_133.shape}")
    if scores_133.shape[:2] != keypoints_133.shape[:2]:
        raise ValueError(f"Scores shape {scores_133.shape} does not match keypoints {keypoints_133.shape[:2]}")

    indices = np.concatenate([UPPER_BODY_INDICES, LEFT_HAND_INDICES, RIGHT_HAND_INDICES, FACE_INDICES])
    xy = np.asarray(keypoints_133[:, indices, :2], dtype=np.float32)
    conf = np.asarray(scores_133[:, indices], dtype=np.float32)
    return xy, conf


def interpolate_low_confidence(
    xy: np.ndarray,
    conf: np.ndarray,
    *,
    conf_thresh: float = 0.30,
    max_gap: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate dropped keypoints across gaps up to ``max_gap`` frames.

    Also treats exact (0, 0) detections as missing regardless of confidence.
    """
    t_len, n_pts, _ = xy.shape
    out_xy = xy.astype(np.float32, copy=True)
    out_conf = conf.astype(np.float32, copy=True)

    nonzero = (np.abs(out_xy[:, :, 0]) + np.abs(out_xy[:, :, 1])) > 1e-4
    valid = (out_conf >= conf_thresh) & nonzero

    for j in range(n_pts):
        v = valid[:, j]
        if v.all():
            continue
        if not v.any():
            out_conf[:, j] = 0.0
            continue
        good_idx = np.flatnonzero(v)
        # Leading edge gap: short -> hold with soft conf; long (> max_gap) -> hold to avoid (0,0) spike, mark conf=0.0
        first_good = int(good_idx[0])
        if first_good > 0:
            out_xy[:first_good, j] = out_xy[first_good, j]
            out_conf[:first_good, j] = out_conf[first_good, j] * 0.5 if first_good <= max_gap else 0.0
        # Trailing edge gap: short -> hold with soft conf; long (> max_gap) -> hold to avoid (0,0) spike, mark conf=0.0
        last_good = int(good_idx[-1])
        tail_gap = t_len - 1 - last_good
        if tail_gap > 0:
            out_xy[last_good + 1 :, j] = out_xy[last_good, j]
            out_conf[last_good + 1 :, j] = out_conf[last_good, j] * 0.5 if tail_gap <= max_gap else 0.0

        # Interior gaps: <= max_gap -> linear interp; > max_gap -> hold last valid value & mark conf=0.0 (excluded from loss)
        for a, b in zip(good_idx[:-1], good_idx[1:], strict=True):
            gap = int(b - a - 1)
            if gap <= 0:
                continue
            if gap <= max_gap:
                alpha = np.linspace(0.0, 1.0, gap + 2, dtype=np.float32)[1:-1, None]
                out_xy[a + 1 : b, j] = (1.0 - alpha) * out_xy[a, j] + alpha * out_xy[b, j]
                out_conf[a + 1 : b, j] = 0.5 * (out_conf[a, j] + out_conf[b, j]) * 0.7
            else:
                out_xy[a + 1 : b, j] = out_xy[a, j]
                out_conf[a + 1 : b, j] = 0.0

    return out_xy, out_conf


def _smoothing_alpha(cutoff_hz: np.ndarray | float, dt: float) -> np.ndarray | float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


def _one_euro_pass(xy: np.ndarray, fps: float, min_cutoff: float, beta: float, d_cutoff: float) -> np.ndarray:
    t_len = xy.shape[0]
    dt = 1.0 / max(fps, 1.0)
    out = np.empty_like(xy, dtype=np.float32)
    out[0] = xy[0]
    dx_hat = np.zeros_like(xy[0], dtype=np.float32)
    alpha_d = float(_smoothing_alpha(d_cutoff, dt))

    for t in range(1, t_len):
        dx = (xy[t] - out[t - 1]) / dt
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * dx_hat
        cutoff = min_cutoff + beta * np.abs(dx_hat)
        alpha = _smoothing_alpha(cutoff, dt)
        out[t] = alpha * xy[t] + (1.0 - alpha) * out[t - 1]
    return out


def one_euro_smooth(
    xy: np.ndarray,
    fps: float,
    *,
    min_cutoff: float = 1.8,
    beta: float = 0.08,
    d_cutoff: float = 1.0,
) -> np.ndarray:
    """Zero-phase (forward-backward) One-Euro filter: kills jitter with no temporal phase lag."""
    if xy.shape[0] < 3:
        return xy.astype(np.float32, copy=True)
    fwd = _one_euro_pass(xy, fps, min_cutoff, beta, d_cutoff)
    bwd = _one_euro_pass(xy[::-1], fps, min_cutoff, beta, d_cutoff)[::-1]
    return (0.5 * (fwd + bwd)).astype(np.float32)


def _project_unit(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-5, vec / np.maximum(norm, 1e-5), fallback)
    return safe


def _retarget_arm_and_hand(
    body_xy: np.ndarray,
    hand_xy: np.ndarray,
    hand_conf: np.ndarray,
    shoulder_idx: int,
    elbow_idx: int,
    wrist_idx: int,
    *,
    conf_thresh: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce fixed upper-arm / forearm bone lengths and anchor the 21-pt hand to the canonical wrist."""
    body_out = body_xy.copy()
    hand_out = hand_xy.copy()

    shoulder = body_out[:, shoulder_idx]
    elbow_dir = _project_unit(body_xy[:, elbow_idx] - shoulder, np.array([0.0, 1.0], dtype=np.float32))
    new_elbow = shoulder + elbow_dir * CANONICAL_UPPER_ARM

    forearm_dir = _project_unit(body_xy[:, wrist_idx] - body_xy[:, elbow_idx], np.array([0.0, 1.0], dtype=np.float32))
    new_wrist = new_elbow + forearm_dir * CANONICAL_FOREARM

    body_out[:, elbow_idx] = new_elbow
    body_out[:, wrist_idx] = new_wrist

    # Anchor local hand coordinates onto new_wrist, rescaled cleanly to canonical palm scale
    raw_hand_wrist = hand_xy[:, 0:1, :]
    local_hand = hand_xy - raw_hand_wrist
    palm_vecs = local_hand[:, 9, :]  # middle MCP relative to wrist
    palm_lens = np.linalg.norm(palm_vecs, axis=-1)
    valid_palm = (hand_conf[:, 0] >= conf_thresh) & (hand_conf[:, 9] >= conf_thresh) & (palm_lens > 1e-4)
    if valid_palm.any():
        med_palm = float(np.median(palm_lens[valid_palm]))
        scale = CANONICAL_HAND_SCALE / max(med_palm, 1e-4)
        # Clamp extreme zoom adjustments so partial occlusions don't explode hand size
        scale = float(np.clip(scale, 0.5, 2.0))
        local_hand = local_hand * scale

    hand_out = new_wrist[:, None, :] + local_hand
    return body_out, hand_out


def compute_palm_facing(lhand_xy: np.ndarray, rhand_xy: np.ndarray) -> np.ndarray:
    """Estimate 2D palm-facing orientation in [-1, 1] from wrist -> index MCP x pinky MCP cross product.

    In image coordinates (+x right, +y down):
      - For the signer's RIGHT hand (typically viewer's left), palm toward camera gives index->pinky clockwise
        => cross(index - wrist, pinky - wrist) > 0.
      - For the signer's LEFT hand (typically viewer's right), palm toward camera is mirrored => cross < 0.
    Returns [T, 2] for (left_hand, right_hand) where >0 means palm faces camera, <0 means back of hand.
    """
    def _hand_cross(hand: np.ndarray, sign: float) -> np.ndarray:
        v_idx = hand[:, 5] - hand[:, 0]  # index MCP
        v_pnk = hand[:, 17] - hand[:, 0]  # pinky MCP
        cross = v_idx[:, 0] * v_pnk[:, 1] - v_idx[:, 1] * v_pnk[:, 0]
        denom = np.linalg.norm(v_idx, axis=-1) * np.linalg.norm(v_pnk, axis=-1) + 1e-6
        return np.clip(sign * (cross / denom), -1.0, 1.0).astype(np.float32)

    left_score = _hand_cross(lhand_xy, sign=-1.0)
    right_score = _hand_cross(rhand_xy, sign=+1.0)
    return np.stack([left_score, right_score], axis=-1)


def extract_facial_nmm(face_xy: np.ndarray) -> dict[str, np.ndarray]:
    """Extract 6 scale-invariant facial non-manual marker (NMM) time series from 68-pt face landmarks."""
    # Eye centers (68-pt iBUG indices: right eye 36..41, left eye 42..47)
    reye_c = face_xy[:, 36:42].mean(axis=1)
    leye_c = face_xy[:, 42:48].mean(axis=1)
    eye_vec = leye_c - reye_c
    iod = np.maximum(np.linalg.norm(eye_vec, axis=-1), 1e-4)  # inter-ocular distance

    # Eyebrow raise: vertical distance from eye centers up to brow centers (+y is down)
    rbrow_c = face_xy[:, 17:22].mean(axis=1)
    lbrow_c = face_xy[:, 22:27].mean(axis=1)
    brow_raise = 0.5 * ((reye_c[:, 1] - rbrow_c[:, 1]) + (leye_c[:, 1] - lbrow_c[:, 1])) / iod

    # Brow furrow: horizontal proximity of inner brow points (21 and 22)
    inner_brow_dist = np.linalg.norm(face_xy[:, 22] - face_xy[:, 21], axis=-1) / iod
    brow_furrow = -inner_brow_dist  # higher = more furrowed

    # Eye openness: vertical lid separation / eye width
    reye_h = 0.5 * (
        np.linalg.norm(face_xy[:, 37] - face_xy[:, 41], axis=-1)
        + np.linalg.norm(face_xy[:, 38] - face_xy[:, 40], axis=-1)
    )
    leye_h = 0.5 * (
        np.linalg.norm(face_xy[:, 43] - face_xy[:, 47], axis=-1)
        + np.linalg.norm(face_xy[:, 44] - face_xy[:, 46], axis=-1)
    )
    eye_open = 0.5 * (reye_h + leye_h) / iod

    # Mouth aperture: inner lip vertical height (62-66, 63-65) normalized by IOD
    mouth_h = 0.5 * (
        np.linalg.norm(face_xy[:, 62] - face_xy[:, 66], axis=-1)
        + np.linalg.norm(face_xy[:, 63] - face_xy[:, 65], axis=-1)
    )
    mouth_open = mouth_h / iod

    # Head yaw proxy: horizontal nose-tip offset from eye midpoint normalized by IOD
    eye_mid = 0.5 * (reye_c + leye_c)
    nose_tip = face_xy[:, 30]
    head_yaw = (nose_tip[:, 0] - eye_mid[:, 0]) / iod

    # Head roll (tilt) in radians
    head_roll = np.arctan2(eye_vec[:, 1], eye_vec[:, 0])

    return {
        "brow_raise": brow_raise.astype(np.float32),
        "brow_furrow": brow_furrow.astype(np.float32),
        "eye_open": eye_open.astype(np.float32),
        "mouth_open": mouth_open.astype(np.float32),
        "head_yaw": head_yaw.astype(np.float32),
        "head_roll": head_roll.astype(np.float32),
    }


def _headshake_score(head_yaw: np.ndarray) -> float:
    """Measure oscillating yaw energy (zero-crossings * amplitude) characteristic of ASL negation headshakes."""
    if len(head_yaw) < 4:
        return 0.0
    centered = head_yaw - float(np.median(head_yaw))
    signs = np.sign(centered)
    # Count sign flips exceeding a small deadzone
    active = np.abs(centered) > 0.03
    if active.sum() < 3:
        return 0.0
    s_act = signs[active]
    flips = int(np.sum(s_act[1:] * s_act[:-1] < 0))
    amp = float(np.percentile(np.abs(centered), 90))
    return float(flips * amp)


def canonicalize_wholebody_clip(
    keypoints_133: np.ndarray,
    scores_133: np.ndarray,
    *,
    fps: float = 15.0,
    conf_thresh: float = 0.55,
    max_gap: int = 8,
    smooth: bool = True,
    enforce_bone_lengths: bool = False,
) -> CanonicalClip:
    """Full Gate-0 canonicalization pipeline: pack -> interpolate -> normalize -> smooth -> (optional retarget) -> NMMs.

    Defaults keep true normalized 2D elbow/wrist coordinates (``enforce_bone_lengths=False``) so 3D arm
    foreshortening and ASL body-location anchors (chin, chest, forehead) are preserved, and use
    ``conf_thresh=0.55`` calibrated to RTMW SimCC confidence percentiles.
    """
    xy, conf = extract_wholebody_parts(keypoints_133, scores_133)

    # Raw validity diagnostics before interpolation (include p10 raw conf so SimCC quality isn't saturated at 1.0)
    raw_lhand_valid = float(((conf[:, SLICE_LHAND] >= conf_thresh).mean(axis=1) >= 0.5).mean())
    raw_rhand_valid = float(((conf[:, SLICE_RHAND] >= conf_thresh).mean(axis=1) >= 0.5).mean())
    raw_face_valid = float(((conf[:, SLICE_FACE] >= conf_thresh).mean(axis=1) >= 0.5).mean())
    raw_lhand_conf_p10 = float(np.percentile(conf[:, SLICE_LHAND], 10))
    raw_rhand_conf_p10 = float(np.percentile(conf[:, SLICE_RHAND], 10))
    raw_face_conf_p10 = float(np.percentile(conf[:, SLICE_FACE], 10))

    xy, conf = interpolate_low_confidence(xy, conf, conf_thresh=conf_thresh, max_gap=max_gap)

    # Canonical clip-level torso origin and shoulder-width scale
    l_sh = xy[:, IDX_LSHOULDER]
    r_sh = xy[:, IDX_RSHOULDER]
    sh_valid = (conf[:, IDX_LSHOULDER] >= conf_thresh) & (conf[:, IDX_RSHOULDER] >= conf_thresh)
    if sh_valid.any():
        origin = np.median(0.5 * (l_sh[sh_valid] + r_sh[sh_valid]), axis=0).astype(np.float32)
        shoulder_width = float(np.median(np.linalg.norm(l_sh[sh_valid] - r_sh[sh_valid], axis=-1)))
    else:
        origin = np.median(0.5 * (l_sh + r_sh), axis=0).astype(np.float32)
        shoulder_width = float(np.median(np.linalg.norm(l_sh - r_sh, axis=-1)))

    shoulder_width = max(shoulder_width, 1e-3)
    xy = (xy - origin[None, None, :]) / shoulder_width

    if smooth:
        xy = one_euro_smooth(xy, fps=fps)

    body_xy = xy[:, SLICE_BODY]
    lhand_xy = xy[:, SLICE_LHAND]
    rhand_xy = xy[:, SLICE_RHAND]
    face_xy = xy[:, SLICE_FACE]

    if enforce_bone_lengths:
        body_xy, lhand_xy = _retarget_arm_and_hand(
            body_xy, lhand_xy, conf[:, SLICE_LHAND], IDX_LSHOULDER, IDX_LELBOW, IDX_LWRIST
        )
        body_xy, rhand_xy = _retarget_arm_and_hand(
            body_xy, rhand_xy, conf[:, SLICE_RHAND], IDX_RSHOULDER, IDX_RELBOW, IDX_RWRIST
        )
        xy = np.concatenate([body_xy, lhand_xy, rhand_xy, face_xy], axis=1)

    palm_facing = compute_palm_facing(lhand_xy, rhand_xy)
    nmm = extract_facial_nmm(face_xy)

    # Wrist jerk diagnostic (mean absolute 3rd difference)
    wrists = xy[:, [IDX_LWRIST, IDX_RWRIST], :]
    if len(wrists) >= 4:
        jerk = float(np.linalg.norm(np.diff(wrists, n=3, axis=0), axis=-1).mean() * (fps**3))
    else:
        jerk = 0.0

    brow_base = float(np.percentile(nmm["brow_raise"], 10))
    furrow_base = float(np.percentile(nmm["brow_furrow"], 10))
    stats = {
        "num_frames": float(len(xy)),
        "duration_sec": float(len(xy) / max(fps, 1.0)),
        "raw_lhand_valid_frac": raw_lhand_valid,
        "raw_rhand_valid_frac": raw_rhand_valid,
        "raw_face_valid_frac": raw_face_valid,
        "raw_lhand_conf_p10": raw_lhand_conf_p10,
        "raw_rhand_conf_p10": raw_rhand_conf_p10,
        "raw_face_conf_p10": raw_face_conf_p10,
        "brow_raise_delta_p95": float(np.percentile(nmm["brow_raise"] - brow_base, 95)),
        "brow_furrow_delta_p95": float(np.percentile(nmm["brow_furrow"] - furrow_base, 95)),
        "headshake_score": _headshake_score(nmm["head_yaw"]),
        "mouth_open_p95": float(np.percentile(nmm["mouth_open"], 95)),
        "wrist_jerk": jerk,
    }

    return CanonicalClip(
        fps=float(fps),
        xy=xy.astype(np.float32),
        conf=conf.astype(np.float32),
        palm_facing=palm_facing.astype(np.float32),
        nmm=nmm,
        stats=stats,
    )


def clip_to_viewer_dict(
    clip: CanonicalClip,
    *,
    clip_id: str,
    english: str = "",
    gloss: str = "",
    nmm_tag: str = "",
    source: str = "real",
    round_digits: int = 4,
) -> dict[str, Any]:
    """Serialize a CanonicalClip to a compact JSON object consumed by ``asl_puppet/viewer/index.html``."""
    return {
        "id": clip_id,
        "source": source,
        "fps": clip.fps,
        "english": english,
        "gloss": gloss,
        "nmm_tag": nmm_tag,
        "stats": {k: round(float(v), 4) for k, v in clip.stats.items()},
        "xy": np.round(clip.xy, round_digits).tolist(),
        "palm_facing": np.round(clip.palm_facing, 3).tolist(),
        "nmm": {k: np.round(v, 4).tolist() for k, v in clip.nmm.items()},
    }
