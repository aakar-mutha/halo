"""Convert `HenryH101/MoGloss` RTMPose 133-pt COCO-WholeBody `.npz` clips to canonical 123-pt poses.

`HenryH101/MoGloss` provides ~1.1M continuous and isolated ASL clips extracted with the same
`rtmlib` COCO-WholeBody 133-keypoint layout (`RTMW-dw-l-m`, sampled every 2nd video frame ≈ 15 FPS)
as our How2Sign pipeline (`asl_puppet.data.pose_schema`).

Critical geometric detail handled here:
  MoGloss stores keypoints as `(x / frame_width, y / frame_height)`. Dividing `x` and `y` by
  different frame dimensions stretches `y` by the video's aspect ratio `W / H` (e.g., 1.778x on
  16:9 landscape, 0.5625x on 9:16 portrait). Multiplying `x` by `aspect = W / H` restores exact
  isotropic pixel proportions before `canonicalize_wholebody_clip()` normalizes by shoulder width.
  We estimate `aspect` from near-frontal facial proportions (`eye_to_chin / inter_ocular_dist`,
  which has CV ~ 1.7% across real isotropic signers), optionally snap to standard video ratios,
  and support video-level pooling across clips from the same `video_id`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from asl_puppet.data.convert_asl_citizen import _RESTING_HAND_TEMPLATE
from asl_puppet.data.pose_schema import (
    CANONICAL_HAND_SCALE,
    FACE_INDICES,
    LEFT_HAND_INDICES,
    RIGHT_HAND_INDICES,
    CanonicalClip,
    canonicalize_wholebody_clip,
)

# Standard video aspect ratios (W / H)
STANDARD_ASPECT_RATIOS: tuple[float, ...] = (
    16.0 / 9.0,  # 1.7778 (HD landscape)
    3.0 / 2.0,   # 1.5000
    4.0 / 3.0,   # 1.3333 (SD landscape)
    1.0,         # 1.0000 (square)
    3.0 / 4.0,   # 0.7500 (portrait 3:4)
    2.0 / 3.0,   # 0.6667 (portrait 2:3)
    9.0 / 16.0,  # 0.5625 (portrait 9:16)
)

# Empirical isotropic reference constants calibrated on 2,010 known 16:9 How2Sign MoGloss clips
# (verified 1-to-1 against ground-truth iamaakar/asl/how2sign/val_v2: wrist_corr=0.9997, body_mpjpe=0.0101):
#   face_h = |chin_y - mid_eye_y|, iod_x = |leye_x - reye_x|, jaw_w = |jaw16_x - jaw0_x|
DEFAULT_REF_FACE_H_OVER_IOD: float = 1.9061
DEFAULT_REF_FACE_H_OVER_JAW: float = 0.8345
DEFAULT_REF_HEAD_DY_OVER_SH: float = 0.545


def _snap_aspect_ratio(est: float, *, snap_tol: float = 0.08) -> float:
    """Snap a continuous aspect-ratio estimate to the nearest standard W/H ratio if within relative tolerance."""
    best = min(STANDARD_ASPECT_RATIOS, key=lambda r: abs(est - r) / r)
    if abs(est - best) / best <= snap_tol:
        return float(best)
    return float(est)


def estimate_clip_aspect_ratio(
    keypoints_133: np.ndarray,
    scores_133: np.ndarray,
    *,
    ref_face_h_over_iod: float = DEFAULT_REF_FACE_H_OVER_IOD,
    ref_face_h_over_jaw: float = DEFAULT_REF_FACE_H_OVER_JAW,
    ref_head_dy_over_sh: float = DEFAULT_REF_HEAD_DY_OVER_SH,
    conf_thresh: float = 0.35,
    snap_standard: bool = True,
    snap_tol: float = 0.08,
) -> tuple[float, str]:
    """Estimate `W / H` aspect ratio of a `(x/W, y/H)` normalized COCO-WholeBody 133-pt clip.

    Returns `(aspect_ratio, method)` where `method` is one of `"face_iod"`, `"face_jaw"`,
    `"head_shoulder"`, or `"fallback_16_9"`.
    """
    kp = np.asarray(keypoints_133, dtype=np.float32)
    sc = np.asarray(scores_133, dtype=np.float32)
    if kp.ndim != 3 or kp.shape[1] < 133 or kp.shape[0] < 1:
        return 16.0 / 9.0, "fallback_16_9"

    face = kp[:, FACE_INDICES, :2]
    fsc = sc[:, FACE_INDICES]

    reye = face[:, 36:42].mean(axis=1)
    leye = face[:, 42:48].mean(axis=1)
    reye_ok = fsc[:, 36:42].mean(axis=1) >= conf_thresh
    leye_ok = fsc[:, 42:48].mean(axis=1) >= conf_thresh
    chin_ok = fsc[:, 8] >= conf_thresh
    nose_ok = fsc[:, 30] >= conf_thresh

    iod_x = np.abs(leye[:, 0] - reye[:, 0])
    eye_y = 0.5 * (reye[:, 1] + leye[:, 1])
    chin_y = face[:, 8, 1]
    face_h = np.abs(chin_y - eye_y)

    eye_mid_x = 0.5 * (reye[:, 0] + leye[:, 0])
    nose_x = face[:, 30, 0]
    yaw_ratio = np.abs(nose_x - eye_mid_x) / np.maximum(iod_x, 1e-5)

    # Prefer near-frontal frames where horizontal IOD is not foreshortened by yaw
    face_valid = (
        reye_ok
        & leye_ok
        & chin_ok
        & nose_ok
        & np.isfinite(iod_x)
        & np.isfinite(face_h)
        & (iod_x > 1e-3)
        & (face_h > 1e-3)
    )
    frontal = face_valid & (yaw_ratio < 0.28)
    mask = frontal if int(frontal.sum()) >= 3 else face_valid

    if int(mask.sum()) >= 2:
        raw_ratio = float(np.median(face_h[mask] / iod_x[mask]))
        est = raw_ratio / max(ref_face_h_over_iod, 1e-4)
        # Cross-check with jaw width if available to guard against eye-detection glitches
        jaw_ok = mask & (fsc[:, 0] >= conf_thresh) & (fsc[:, 16] >= conf_thresh)
        if int(jaw_ok.sum()) >= 2:
            jaw_w = np.abs(face[jaw_ok, 16, 0] - face[jaw_ok, 0, 0])
            good_j = jaw_w > 1e-3
            if int(good_j.sum()) >= 2:
                est_jaw = float(np.median(face_h[jaw_ok][good_j] / jaw_w[good_j])) / max(ref_face_h_over_jaw, 1e-4)
                est = 0.7 * est + 0.3 * est_jaw
        est = float(np.clip(est, 0.45, 2.50))
        if snap_standard:
            est = _snap_aspect_ratio(est, snap_tol=snap_tol)
        return est, "face_iod"

    # Fallback: nose-to-mid-shoulder vertical vs shoulder width
    ls, rs, nose = kp[:, 5, :2], kp[:, 6, :2], kp[:, 0, :2]
    body_ok = (
        (sc[:, 5] >= conf_thresh)
        & (sc[:, 6] >= conf_thresh)
        & (sc[:, 0] >= conf_thresh)
        & np.isfinite(ls).all(axis=-1)
        & np.isfinite(rs).all(axis=-1)
        & np.isfinite(nose).all(axis=-1)
    )
    if int(body_ok.sum()) >= 2:
        sh_dx = np.abs(ls[body_ok, 0] - rs[body_ok, 0])
        head_dy = np.abs(0.5 * (ls[body_ok, 1] + rs[body_ok, 1]) - nose[body_ok, 1])
        good_b = (sh_dx > 1e-3) & (head_dy > 1e-3)
        if int(good_b.sum()) >= 2:
            est = float(np.median(head_dy[good_b] / sh_dx[good_b])) / max(ref_head_dy_over_sh, 1e-4)
            est = float(np.clip(est, 0.45, 2.50))
            if snap_standard:
                est = _snap_aspect_ratio(est, snap_tol=snap_tol)
            return est, "head_shoulder"

    return 16.0 / 9.0, "fallback_16_9"


def _trim_isolated_rest_frames(
    kp133: np.ndarray,
    sc133: np.ndarray,
    *,
    min_keep: int = 9,
    pad: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Trim leading/trailing resting frames on isolated-sign clips based on wrist elevation & motion."""
    t_len = kp133.shape[0]
    if t_len <= min_keep:
        return kp133, sc133

    sh_y = 0.5 * (kp133[:, 5, 1] + kp133[:, 6, 1])
    sh_w = np.maximum(np.linalg.norm(kp133[:, 5] - kp133[:, 6], axis=-1), 1e-3)
    med_sw = float(np.median(sh_w))

    lw, rw = kp133[:, 9], kp133[:, 10]
    lw_ok = (sc133[:, 9] > 0.35) & ((np.abs(lw[:, 0]) + np.abs(lw[:, 1])) > 1e-4)
    rw_ok = (sc133[:, 10] > 0.35) & ((np.abs(rw[:, 0]) + np.abs(rw[:, 1])) > 1e-4)
    # Wrist velocity in shoulder-width units/frame (only across consecutive valid detections -> ignores (0,0) spikes!)
    vel = np.zeros(t_len, dtype=np.float32)
    if t_len >= 2:
        vl = np.where(lw_ok[1:] & lw_ok[:-1], np.linalg.norm(np.diff(lw, axis=0), axis=-1), 0.0)
        vr = np.where(rw_ok[1:] & rw_ok[:-1], np.linalg.norm(np.diff(rw, axis=0), axis=-1), 0.0)
        vel[1:] = np.maximum(vl, vr) / max(med_sw, 1e-4)

    # Elevated if either wrist is above 1.15 * shoulder_width below shoulders (y increases downward)
    elev_l = lw_ok & ((lw[:, 1] - sh_y) < 1.15 * med_sw)
    elev_r = rw_ok & ((rw[:, 1] - sh_y) < 1.15 * med_sw)
    active = (elev_l | elev_r) & (vel > 0.025)
    if not active.any():
        active = vel > 0.025
    if not active.any():
        return kp133, sc133

    idx = np.flatnonzero(active)
    start = max(0, int(idx[0]) - pad)
    end = min(t_len, int(idx[-1]) + pad + 1)
    if end - start < min_keep:
        mid = (start + end) // 2
        start = max(0, mid - min_keep // 2)
        end = min(t_len, start + min_keep)
        start = max(0, end - min_keep)
    return kp133[start:end], sc133[start:end]


def _fill_completely_absent_hands(kp133: np.ndarray, sc133: np.ndarray, *, conf_thresh: float = 0.30) -> None:
    """In-place: if a hand is never detected in the clip, anchor a clean resting hand template at the wrist."""
    sh_w = np.linalg.norm(kp133[:, 5] - kp133[:, 6], axis=-1)
    sh_ok = (sc133[:, 5] >= conf_thresh) & (sc133[:, 6] >= conf_thresh) & (sh_w > 1e-4)
    med_sw = float(np.median(sh_w[sh_ok])) if sh_ok.any() else float(np.median(sh_w))
    if not math.isfinite(med_sw) or med_sw <= 1e-4:
        return
    palm_scale = CANONICAL_HAND_SCALE * med_sw

    for sh_i, el_i, wr_i, h_idx, x_mirror in (
        (5, 7, 9, LEFT_HAND_INDICES, 1.0),
        (6, 8, 10, RIGHT_HAND_INDICES, -1.0),
    ):
        el_ok = (sc133[:, el_i] >= 0.20) & ((np.abs(kp133[:, el_i, 0]) + np.abs(kp133[:, el_i, 1])) > 1e-4)
        if not el_ok.any():
            kp133[:, el_i] = kp133[:, sh_i] + np.array([x_mirror * 0.15 * med_sw, 0.72 * med_sw], dtype=np.float32)
            sc133[:, el_i] = 0.05

        wr_ok = (sc133[:, wr_i] >= 0.20) & ((np.abs(kp133[:, wr_i, 0]) + np.abs(kp133[:, wr_i, 1])) > 1e-4)
        if not wr_ok.any():
            kp133[:, wr_i] = kp133[:, el_i] + np.array([-x_mirror * 0.08 * med_sw, 0.62 * med_sw], dtype=np.float32)
            sc133[:, wr_i] = 0.05

        h_wrist_c = sc133[:, int(h_idx[0])]
        h_wrist_xy = kp133[:, int(h_idx[0])]
        h_valid = (h_wrist_c >= 0.25) & ((np.abs(h_wrist_xy[:, 0]) + np.abs(h_wrist_xy[:, 1])) > 1e-4)
        if not h_valid.any():
            tpl = _RESTING_HAND_TEMPLATE.copy()
            tpl[:, 0] *= x_mirror
            kp133[:, h_idx, :] = kp133[:, wr_i : wr_i + 1, :] + (tpl[None, :, :] * palm_scale)
            sc133[:, h_idx] = 0.0


def mogloss_npz_to_canonical(
    keypoints_133: np.ndarray,
    scores_133: np.ndarray,
    *,
    fps: float = 15.0,
    aspect_ratio: float | None = None,
    ref_face_h_over_iod: float = DEFAULT_REF_FACE_H_OVER_IOD,
    snap_standard: bool = True,
    trim_rest: bool = False,
    conf_thresh: float = 0.50,
    smooth: bool = True,
) -> tuple[CanonicalClip, dict[str, Any]]:
    """Convert one `HenryH101/MoGloss` RTMPose `(T, 133, 2)` + `(T, 133)` clip to our CanonicalClip.

    Note on `conf_thresh`: MoGloss used RTMW-dw-l-m (256x192) whose SimCC confidence scale is
    very close to our RTMW extractor; `conf_thresh=0.50` cleanly preserves valid detections while
    interpolating short dropped-hand gaps (<= 8 frames).
    """
    kp = np.asarray(keypoints_133, dtype=np.float32).copy()
    sc = np.asarray(scores_133, dtype=np.float32).copy()
    if kp.ndim != 3 or kp.shape[1] < 133 or kp.shape[2] < 2:
        raise ValueError(f"Expected [T, 133, 2] keypoints, got {kp.shape}")
    if sc.shape[:2] != kp.shape[:2]:
        raise ValueError(f"Scores shape {sc.shape} does not match keypoints {kp.shape[:2]}")

    kp = kp[:, :133, :2]
    sc = sc[:, :133]

    # Sanitize NaNs/Infs
    bad_kp = ~np.isfinite(kp).all(axis=-1)
    bad_sc = ~np.isfinite(sc)
    if bad_kp.any():
        kp[bad_kp] = 0.0
        sc[bad_kp] = 0.0
    if bad_sc.any():
        sc[bad_sc] = 0.0

    # 1. Restore isotropic aspect ratio: (x / W) * (W / H) = x / H, matching (y / H)
    if aspect_ratio is None:
        est_ar, ar_method = estimate_clip_aspect_ratio(
            kp, sc, ref_face_h_over_iod=ref_face_h_over_iod, snap_standard=snap_standard
        )
    else:
        est_ar, ar_method = float(aspect_ratio), "provided"

    kp[:, :, 0] *= est_ar

    # 2. Optional rest trimming for isolated sign datasets
    raw_frames = int(kp.shape[0])
    if trim_rest:
        kp, sc = _trim_isolated_rest_frames(kp, sc)

    # 3. Handle completely absent off-hand cleanly before canonicalization
    _fill_completely_absent_hands(kp, sc)

    # 4. Run identical canonicalization pipeline as How2Sign
    clip = canonicalize_wholebody_clip(
        kp,
        sc,
        fps=float(fps),
        conf_thresh=conf_thresh,
        max_gap=8,
        smooth=smooth,
        enforce_bone_lengths=False,
    )
    info = {
        "aspect_ratio": round(float(est_ar), 4),
        "aspect_method": ar_method,
        "raw_frames": raw_frames,
        "kept_frames": int(len(clip.xy)),
    }
    return clip, info


def clip_passes_quality_filter(
    clip: CanonicalClip,
    *,
    min_frames: int = 6,
    max_frames: int = 450,
    min_face_valid: float = 0.35,
    min_any_hand_valid: float = 0.25,
    max_coord_abs: float = 6.0,
    max_head_jump: float = 0.85,
) -> tuple[bool, str]:
    """Reject corrupt / occluded / multi-person-swap / non-signing clips before saving."""
    t_len = int(len(clip.xy))
    if t_len < min_frames:
        return False, "too_short"
    if t_len > max_frames:
        return False, "too_long"
    if not np.isfinite(clip.xy).all():
        return False, "non_finite"
    if float(np.max(np.abs(clip.xy))) > max_coord_abs:
        return False, "coord_outlier"
    # Nose in canonical mid-shoulder coords should sit above shoulders (y in [-1.4, 0.15])
    med_nose_y = float(np.median(clip.xy[:, 0, 1]))
    if not (-1.40 <= med_nose_y <= 0.15):
        return False, "bad_head_geometry"
    # Guard against multi-person detector ID swaps (sudden huge nose teleportation)
    if t_len >= 2:
        nose_jumps = np.linalg.norm(np.diff(clip.xy[:, 0], axis=0), axis=-1)
        if float(np.max(nose_jumps)) > max_head_jump:
            return False, "person_swap_jump"
    if clip.stats.get("raw_face_valid_frac", 0.0) < min_face_valid:
        return False, "low_face_valid"
    best_hand = max(
        clip.stats.get("raw_lhand_valid_frac", 0.0),
        clip.stats.get("raw_rhand_valid_frac", 0.0),
    )
    if best_hand < min_any_hand_valid:
        return False, "low_hand_valid"
    # Anatomical hand integrity guard: reject any spiderweb finger stretch or detached hand
    for sl, w_idx in ((slice(13, 34), 9), (slice(34, 55), 10)):
        h = clip.xy[:, sl]
        gap = float(np.linalg.norm(h[:, 0] - clip.xy[:, w_idx], axis=-1).max())
        if gap > 0.08:
            return False, "hand_wrist_detached"
        for b in (1, 5, 9, 13, 17):
            for k in range(3):
                if float(np.linalg.norm(h[:, b + k + 1] - h[:, b + k], axis=-1).max()) > 0.28:
                    return False, "hand_finger_stretch"
    return True, "ok"
