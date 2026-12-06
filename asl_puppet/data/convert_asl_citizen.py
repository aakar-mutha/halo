"""Convert MediaPipe Holistic `.pose` (ASL-Citizen) & hand JSONs (Fingerspelling) to canonical 123-pt poses.

Zero-external-dependency pure-Python `pose-format` v0.1/v0.2 binary parser that maps MediaPipe Holistic
543/576 keypoints directly into our exact COCO-WholeBody 123-pt canonical layout (`asl_puppet.data.pose_schema`),
preserving 100% identical left/right chirality, shoulder-width scaling, 15.0 FPS cadence, and facial NMM geometry
as our How2Sign DWPose clips.

Also provides a deterministic geometric phonological analyzer (`extract_phonological_plan`) that extracts
handshape cluster, anatomical location, movement primitive, two-hand symmetry, and palm orientation directly
from canonical poses — powering both sign-interleaved generation and minimal-pair phonological evaluation.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from asl_puppet.data.pose_schema import (
    CANONICAL_HAND_SCALE,
    IDX_LELBOW,
    IDX_LEYE,
    IDX_LHIP,
    IDX_LSHOULDER,
    IDX_LWRIST,
    IDX_NOSE,
    IDX_RELBOW,
    IDX_REYE,
    IDX_RHIP,
    IDX_RSHOULDER,
    IDX_RWRIST,
    SLICE_FACE,
    SLICE_LHAND,
    SLICE_RHAND,
    CanonicalClip,
    canonicalize_wholebody_clip,
    compute_palm_facing,
)

# MediaPipe Pose (33 landmarks) -> COCO upper-body 13 indices (0..12):
# nose, leye, reye, lear, rear, lshoulder, rshoulder, lelbow, relbow, lwrist, rwrist, lhip, rhip
MP_POSE_TO_COCO13 = np.array([0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24], dtype=np.int64)

# Standard MediaPipe 468 Face Mesh -> 68-pt iBUG/COCO-WholeBody face landmarks (exact chirality match verified)
MP_FACE468_TO_IBUG68 = np.array(
    [
        # Jawline (0-16)
        162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,
        # Right Eyebrow (17-21)
        71, 63, 105, 66, 107,
        # Left Eyebrow (22-26)
        336, 296, 334, 293, 301,
        # Nose Bridge (27-30)
        168, 197, 5, 4,
        # Lower Nose / Nostrils (31-35)
        75, 97, 2, 326, 305,
        # Right Eye (36-41)
        33, 160, 158, 133, 153, 144,
        # Left Eye (42-47)
        362, 385, 387, 263, 373, 380,
        # Outer Lip (48-59)
        61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
        # Inner Lip (60-67)
        78, 82, 13, 312, 308, 317, 14, 87,
    ],
    dtype=np.int64,
)

# Subtle natural downward resting hand template (21 pts, relative to wrist, in palm-length units)
_RESTING_HAND_TEMPLATE = np.array(
    [
        [0.00, 0.00],  # 0 wrist
        [0.18, 0.16], [0.28, 0.34], [0.30, 0.50], [0.26, 0.64],  # 1-4 thumb
        [0.14, 0.45], [0.16, 0.72], [0.14, 0.90], [0.10, 1.04],  # 5-8 index
        [0.03, 0.48], [0.03, 0.78], [0.02, 0.96], [0.00, 1.10],  # 9-12 middle
        [-0.08, 0.46], [-0.09, 0.74], [-0.09, 0.91], [-0.09, 1.03],  # 13-16 ring
        [-0.18, 0.42], [-0.20, 0.65], [-0.20, 0.80], [-0.19, 0.90],  # 17-20 pinky
    ],
    dtype=np.float32,
)


def parse_pose_format_bytes(raw: bytes) -> dict[str, Any]:
    """Pure-Python parser for `pose-format` v0.1/v0.2 binary `.pose` files (no external `pose_format` dep).

    Returns dict with keys: ``fps``, ``width``, ``height``, ``components`` (dict of name -> (offset, count)),
    ``xyz`` float32 ``[T, P, 3]``, and ``conf`` float32 ``[T, P]`` for person 0.
    """
    pos = 0
    raw_len = len(raw)

    def rd(fmt: str) -> tuple[Any, ...]:
        nonlocal pos
        sz = struct.calcsize(fmt)
        if pos + sz > raw_len:
            raise ValueError(f"Truncated .pose file at offset {pos} (need {sz} bytes, len={raw_len})")
        vals = struct.unpack_from(fmt, raw, pos)
        pos += sz
        return vals

    def rd_str() -> str:
        nonlocal pos
        (n,) = rd("<H")
        s = raw[pos : pos + n].decode("utf-8", errors="replace")
        pos += n
        return s

    (version,) = rd("<f")
    width, height, _depth = rd("<HHH")
    (n_comp,) = rd("<H")

    components: dict[str, tuple[int, int]] = {}
    total_pts = 0
    for _ in range(n_comp):
        name = rd_str()
        _fmt = rd_str()
        n_pts, n_limbs, n_colors = rd("<HHH")
        for _ in range(n_pts):
            rd_str()
        pos += n_limbs * 4 + n_colors * 6
        components[name] = (total_pts, n_pts)
        total_pts += n_pts

    # Body header: v0.2 uses <fIH (float32 fps, uint32 n_frames, uint16 n_people); v0.1 uses <HHH
    rem = raw_len - pos
    if version >= 0.15:
        fps, n_frames, n_people = rd("<fIH")
    else:
        fps_u16, n_frames, n_people = rd("<HHH")
        fps = float(fps_u16)

    if n_frames <= 0 or n_people <= 0:
        raise ValueError(f"Empty pose body: fps={fps}, n_frames={n_frames}, n_people={n_people}")

    n_xyz = n_frames * n_people * total_pts * 3
    n_conf = n_frames * n_people * total_pts
    expected_bytes = (n_xyz + n_conf) * 4
    if raw_len - pos < expected_bytes:
        raise ValueError(f"Short pose payload: have {raw_len - pos}, need {expected_bytes}")

    xyz_all = np.frombuffer(raw, dtype="<f4", count=n_xyz, offset=pos).reshape(n_frames, n_people, total_pts, 3)
    conf_all = np.frombuffer(raw, dtype="<f4", count=n_conf, offset=pos + n_xyz * 4).reshape(
        n_frames, n_people, total_pts
    )
    return {
        "version": float(version),
        "fps": float(fps) if fps > 1.0 else 30.0,
        "width": int(width),
        "height": int(height),
        "components": components,
        "xyz": np.array(xyz_all[:, 0], dtype=np.float32, copy=True),
        "conf": np.array(conf_all[:, 0], dtype=np.float32, copy=True),
    }


def _resample_sequence(xy: np.ndarray, conf: np.ndarray, src_fps: float, dst_fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample [T, J, 2] and [T, J] smoothly from src_fps to dst_fps via linear interpolation."""
    t_src = xy.shape[0]
    if t_src <= 1 or abs(src_fps - dst_fps) < 0.25:
        return xy, conf
    dur = (t_src - 1) / max(src_fps, 1.0)
    t_dst = max(2, int(round(dur * dst_fps)) + 1)
    src_grid = np.linspace(0.0, float(t_src - 1), t_src, dtype=np.float32)
    dst_grid = np.linspace(0.0, float(t_src - 1), t_dst, dtype=np.float32)

    out_xy = np.empty((t_dst, xy.shape[1], 2), dtype=np.float32)
    out_conf = np.empty((t_dst, conf.shape[1]), dtype=np.float32)
    idx_lo = np.floor(dst_grid).astype(np.int64)
    idx_hi = np.minimum(idx_lo + 1, t_src - 1)
    alpha = (dst_grid - idx_lo)[:, None, None]

    # Avoid blending across zero/missing detections
    c_lo = conf[idx_lo]
    c_hi = conf[idx_hi]
    valid_lo = c_lo > 0.05
    valid_hi = c_hi > 0.05
    both = valid_lo & valid_hi

    out_xy = np.where(
        both[:, :, None],
        (1.0 - alpha) * xy[idx_lo] + alpha * xy[idx_hi],
        np.where(valid_lo[:, :, None], xy[idx_lo], xy[idx_hi]),
    )
    out_conf = np.where(
        both,
        (1.0 - alpha[:, :, 0]) * c_lo + alpha[:, :, 0] * c_hi,
        np.where(valid_lo, c_lo, c_hi),
    )
    return out_xy.astype(np.float32), out_conf.astype(np.float32)


def _trim_isolated_rest_edges(
    xy: np.ndarray,
    *,
    min_frames: int = 9,
    pad_frames: int = 2,
) -> tuple[int, int]:
    """Gently trim leading/trailing dead webcam frames where both wrists are stationary at rest."""
    t_len = len(xy)
    if t_len <= min_frames + 2 * pad_frames:
        return 0, t_len

    lw = xy[:, IDX_LWRIST]
    rw = xy[:, IDX_RWRIST]
    vel = np.zeros((t_len,), dtype=np.float32)
    vel[1:] = np.linalg.norm(np.diff(lw, axis=0), axis=-1) + np.linalg.norm(np.diff(rw, axis=0), axis=-1)
    vel[0] = vel[1]

    # Active = either wrist lifted above lower-chest/hip (y < 0.95) OR moving faster than threshold
    lifted = (lw[:, 1] < 0.95) | (rw[:, 1] < 0.95)
    v_thresh = max(0.025, float(np.percentile(vel, 65)) * 0.28)
    active = lifted | (vel >= v_thresh)
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return 0, t_len

    start = max(0, int(idx[0]) - pad_frames)
    end = min(t_len, int(idx[-1]) + 1 + pad_frames)
    if end - start < min_frames:
        mid = (start + end) // 2
        start = max(0, mid - min_frames // 2)
        end = min(t_len, start + min_frames)
        start = max(0, end - min_frames)
    return start, end


def mediapipe_holistic_to_canonical(
    xyz: np.ndarray,
    conf: np.ndarray,
    components: dict[str, tuple[int, int]],
    *,
    src_fps: float = 30.0,
    target_fps: float = 15.0,
    trim_rest: bool = True,
) -> CanonicalClip:
    """Convert MediaPipe Holistic [T, P, 3] + conf [T, P] into a 15 FPS canonical 123-pt CanonicalClip."""
    p_off, p_n = components["POSE_LANDMARKS"]
    f_off, f_n = components["FACE_LANDMARKS"]
    lh_off, lh_n = components["LEFT_HAND_LANDMARKS"]
    rh_off, rh_n = components["RIGHT_HAND_LANDMARKS"]
    if p_n < 25 or f_n < 468 or lh_n < 21 or rh_n < 21:
        raise ValueError(f"Unexpected MediaPipe component sizes: {components}")

    t_len = xyz.shape[0]
    pose_xy = xyz[:, p_off : p_off + p_n, :2].copy()
    pose_c = conf[:, p_off : p_off + p_n].copy()
    face_xy = xyz[:, f_off : f_off + f_n, :2].copy()
    face_c = conf[:, f_off : f_off + f_n].copy()
    lh_xy = xyz[:, lh_off : lh_off + lh_n, :2].copy()
    lh_c = conf[:, lh_off : lh_off + lh_n].copy()
    rh_xy = xyz[:, rh_off : rh_off + rh_n, :2].copy()
    rh_c = conf[:, rh_off : rh_off + rh_n].copy()

    # Sanitize NaNs/Infs
    for arr, c_arr in ((pose_xy, pose_c), (face_xy, face_c), (lh_xy, lh_c), (rh_xy, rh_c)):
        bad = ~np.isfinite(arr).all(axis=-1)
        if bad.any():
            arr[bad] = 0.0
            c_arr[bad] = 0.0

    # Estimate pixel shoulder width so missing wrists/hands get placed cleanly at anatomical resting scale
    l_sh = pose_xy[:, 11]
    r_sh = pose_xy[:, 12]
    sh_ok = (pose_c[:, 11] > 0.25) & (pose_c[:, 12] > 0.25)
    if sh_ok.any():
        px_sw = float(np.median(np.linalg.norm(l_sh[sh_ok] - r_sh[sh_ok], axis=-1)))
    else:
        px_sw = float(np.median(np.linalg.norm(l_sh - r_sh, axis=-1)))
    px_sw = max(px_sw, 20.0)
    palm_px = CANONICAL_HAND_SCALE * px_sw

    # Fix missing/out-of-frame body wrists & hands BEFORE canonicalization so (0,0) never jumps above head!
    for sh_i, el_i, wr_i, h_xy, h_c, x_mirror in (
        (11, 13, 15, lh_xy, lh_c, 1.0),
        (12, 14, 16, rh_xy, rh_c, -1.0),
    ):
        # Snap body wrist to hand wrist on frames where MediaPipe hand detector succeeded
        h_valid_frame = (h_c[:, 0] > 0.25) & ((np.abs(h_xy[:, 0, 0]) + np.abs(h_xy[:, 0, 1])) > 1e-3)
        pose_xy[h_valid_frame, wr_i] = h_xy[h_valid_frame, 0]
        pose_c[h_valid_frame, wr_i] = np.maximum(pose_c[h_valid_frame, wr_i], h_c[h_valid_frame, 0])

        # If body elbow is completely missing, hang from shoulder
        el_ok = (pose_c[:, el_i] > 0.20) & ((np.abs(pose_xy[:, el_i, 0]) + np.abs(pose_xy[:, el_i, 1])) > 1e-3)
        if not el_ok.any():
            pose_xy[:, el_i] = pose_xy[:, sh_i] + np.array([x_mirror * 0.15 * px_sw, 0.72 * px_sw], dtype=np.float32)
            pose_c[:, el_i] = 0.05

        # If body wrist is completely missing (never seen in clip), hang naturally below elbow
        wr_ok = (pose_c[:, wr_i] > 0.20) & ((np.abs(pose_xy[:, wr_i, 0]) + np.abs(pose_xy[:, wr_i, 1])) > 1e-3)
        if not wr_ok.any():
            pose_xy[:, wr_i] = pose_xy[:, el_i] + np.array([-x_mirror * 0.08 * px_sw, 0.62 * px_sw], dtype=np.float32)
            pose_c[:, wr_i] = 0.05

        # If hand is completely absent for entire clip (e.g., 1-handed sign), place clean resting palm at wrist
        if not h_valid_frame.any():
            tpl = _RESTING_HAND_TEMPLATE.copy()
            tpl[:, 0] *= x_mirror
            h_xy[:] = pose_xy[:, wr_i : wr_i + 1, :] + (tpl[None, :, :] * palm_px)
            h_c[:] = 0.0

    # Pack into COCO-WholeBody 133-pt layout so canonicalize_wholebody_clip runs identically to How2Sign
    kp133 = np.zeros((t_len, 133, 2), dtype=np.float32)
    sc133 = np.zeros((t_len, 133), dtype=np.float32)
    kp133[:, :13] = pose_xy[:, MP_POSE_TO_COCO13]
    sc133[:, :13] = pose_c[:, MP_POSE_TO_COCO13]
    kp133[:, 23:91] = face_xy[:, MP_FACE468_TO_IBUG68]
    sc133[:, 23:91] = face_c[:, MP_FACE468_TO_IBUG68]
    kp133[:, 91:112] = lh_xy
    sc133[:, 91:112] = lh_c
    kp133[:, 112:133] = rh_xy
    sc133[:, 112:133] = rh_c

    # Resample to exact 15.0 FPS
    kp133, sc133 = _resample_sequence(kp133, sc133, src_fps=src_fps, dst_fps=target_fps)

    # Canonicalize with exact same shoulder-width norm + One-Euro smoothing as How2Sign
    clip = canonicalize_wholebody_clip(
        kp133,
        sc133,
        fps=target_fps,
        conf_thresh=0.35,
        max_gap=8,
        smooth=True,
        enforce_bone_lengths=False,
    )

    if trim_rest and len(clip.xy) > 13:
        s, e = _trim_isolated_rest_edges(clip.xy)
        if s > 0 or e < len(clip.xy):
            xy_t = clip.xy[s:e]
            conf_t = clip.conf[s:e]
            pf_t = clip.palm_facing[s:e]
            nmm_t = {k: v[s:e] for k, v in clip.nmm.items()}
            stats_t = dict(clip.stats)
            stats_t["num_frames"] = float(len(xy_t))
            stats_t["duration_sec"] = float(len(xy_t) / max(target_fps, 1.0))
            stats_t["trimmed_head"] = float(s)
            stats_t["trimmed_tail"] = float(len(clip.xy) - e)
            clip = CanonicalClip(
                fps=clip.fps,
                xy=xy_t.astype(np.float32),
                conf=conf_t.astype(np.float32),
                palm_facing=pf_t.astype(np.float32),
                nmm=nmm_t,
                stats=stats_t,
            )
    return clip


def convert_pose_file_bytes(raw: bytes, *, target_fps: float = 15.0, trim_rest: bool = True) -> CanonicalClip:
    """Parse raw `.pose` bytes and return a 15 FPS canonical 123-pt CanonicalClip."""
    parsed = parse_pose_format_bytes(raw)
    return mediapipe_holistic_to_canonical(
        parsed["xyz"],
        parsed["conf"],
        parsed["components"],
        src_fps=parsed["fps"],
        target_fps=target_fps,
        trim_rest=trim_rest,
    )


def fingerspelling_json_to_local_hand(raw_json: str | list[dict[str, float]]) -> np.ndarray:
    """Convert a 21-pt MediaPipe hand JSON (e.g. `sid220/asl-now-fingerspelling`) into canonical wrist-local [21, 2]."""
    pts = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    if not isinstance(pts, list) or len(pts) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {type(pts).__name__} len={len(pts) if isinstance(pts, list) else -1}")
    xy = np.array([[float(p["x"]), float(p["y"])] for p in pts], dtype=np.float32)
    local = xy - xy[0:1]
    palm_len = float(np.linalg.norm(local[9]))  # wrist -> middle MCP
    scale = CANONICAL_HAND_SCALE / max(palm_len, 1e-4)
    return (local * scale).astype(np.float32)


def _classify_handshape_geom(hand_local: np.ndarray) -> str:
    """Deterministic Stokoe-style handshape class from wrist-local [21, 2] finger extension ratios."""
    palm = max(float(np.linalg.norm(hand_local[9])), 1e-4)
    # Extension = tip distance from wrist / palm length (extended finger ~1.6-2.1, curled ~0.6-1.15)
    thumb_ext = float(np.linalg.norm(hand_local[4] - hand_local[1])) / palm
    idx_ext = float(np.linalg.norm(hand_local[8])) / palm
    mid_ext = float(np.linalg.norm(hand_local[12])) / palm
    rng_ext = float(np.linalg.norm(hand_local[16])) / palm
    pnk_ext = float(np.linalg.norm(hand_local[20])) / palm

    # Thumb-to-index tip pinch distance (detects O / F / pinch shapes)
    pinch = float(np.linalg.norm(hand_local[4] - hand_local[8])) / palm
    # Index-to-middle spread (detects V/5 vs B/H)
    im_spread = float(np.linalg.norm(hand_local[8] - hand_local[12])) / palm

    e_t = thumb_ext > 1.05
    e_i = idx_ext > 1.38
    e_m = mid_ext > 1.38
    e_r = rng_ext > 1.32
    e_p = pnk_ext > 1.22

    if pinch < 0.38 and e_m and e_r and e_p:
        return "F-ok"
    if pinch < 0.42 and not e_m and not e_r:
        return "O-pinch"
    n_four = int(e_i) + int(e_m) + int(e_r) + int(e_p)
    if n_four == 4:
        return "5-open" if (e_t and im_spread > 0.34) else "B-flat"
    if n_four == 0:
        return "A-thumb" if e_t else "S-fist"
    if e_i and not e_m and not e_r and not e_p:
        return "L-open" if e_t else "1-index"
    if e_i and e_m and not e_r and not e_p:
        return "V-two" if im_spread > 0.30 else "H-pair"
    if e_i and e_m and e_r and not e_p:
        return "W-three"
    if e_p and not e_i and not e_m and not e_r:
        return "Y-horns" if e_t else "I-pinky"
    if e_i and e_p and not e_m and not e_r:
        return "ILY-horns"
    return "C-curved"


def extract_phonological_plan(xy: np.ndarray) -> dict[str, str]:
    """Deterministically extract ASL phonological descriptors (hand use, handshape, location, movement, palm).

    Designed for both:
      1. Sign-interleaved LLM planning (`plan="2H:R hs:5-open loc:forehead mov:tap palm:out"`)
      2. Deterministic phonological minimal-pair evaluation (cannot be gamed by a learned judge).
    """
    t_len = len(xy)
    if t_len < 2:
        return {"hands": "R", "hs": "5-open", "loc": "neutral", "mov": "hold", "palm": "out", "plan": "hands:R hs:5-open loc:neutral mov:hold palm:out"}

    lw = xy[:, IDX_LWRIST]
    rw = xy[:, IDX_RWRIST]
    l_path = float(np.linalg.norm(np.diff(lw, axis=0), axis=-1).sum())
    r_path = float(np.linalg.norm(np.diff(rw, axis=0), axis=-1).sum())
    l_high = float((lw[:, 1] < 0.80).mean())
    r_high = float((rw[:, 1] < 0.80).mean())

    l_active = (l_path > 0.25) or (l_high > 0.30)
    r_active = (r_path > 0.25) or (r_high > 0.30)

    if l_active and r_active:
        # Check mirror symmetry of x-velocity vs same-direction
        lv = np.diff(lw, axis=0)
        rv = np.diff(rw, axis=0)
        sym_dot = float((-lv[:, 0] * rv[:, 0] + lv[:, 1] * rv[:, 1]).mean())
        hands = "2H-sym" if sym_dot > 0.0 else "2H-asym"
        dom_is_right = r_path >= l_path
    elif r_active:
        hands = "R"
        dom_is_right = True
    elif l_active:
        hands = "L"
        dom_is_right = False
    else:
        hands = "R"
        dom_is_right = r_path >= l_path

    dom_w = rw if dom_is_right else lw
    dom_h = xy[:, SLICE_RHAND] if dom_is_right else xy[:, SLICE_LHAND]
    # Focus on peak signing window (middle 60% of clip)
    i0 = max(0, int(t_len * 0.2))
    i1 = max(i0 + 1, int(t_len * 0.8))
    mid_xy = xy[i0:i1]
    mid_w = dom_w[i0:i1].mean(axis=0)

    # Anatomical location relative to face/shoulders
    nose = mid_xy[:, IDX_NOSE].mean(axis=0)
    face = mid_xy[:, SLICE_FACE].mean(axis=0)
    chin = face[8]
    forehead = np.array([nose[0], float(face[17:27, 1].mean()) - 0.08], dtype=np.float32)
    l_sh = mid_xy[:, IDX_LSHOULDER].mean(axis=0)
    r_sh = mid_xy[:, IDX_RSHOULDER].mean(axis=0)
    chest = 0.5 * (l_sh + r_sh) + np.array([0.0, 0.32], dtype=np.float32)
    waist = 0.5 * (mid_xy[:, IDX_LHIP].mean(axis=0) + mid_xy[:, IDX_RHIP].mean(axis=0))

    anchors = {
        "forehead": forehead,
        "face": nose,
        "chin": chin,
        "shoulder-R": r_sh,
        "shoulder-L": l_sh,
        "chest": chest,
        "waist": waist,
    }
    best_loc, best_d = min(((k, float(np.linalg.norm(mid_w - v))) for k, v in anchors.items()), key=lambda kv: kv[1])
    loc = best_loc if best_d < 0.34 else ("high" if mid_w[1] < -0.25 else "neutral")

    # Movement primitive from dominant wrist trajectory
    path_len = float(np.linalg.norm(np.diff(dom_w, axis=0), axis=-1).sum())
    disp = dom_w[-1] - dom_w[0]
    disp_norm = float(np.linalg.norm(disp))
    vel = np.diff(dom_w, axis=0)
    # Count direction reversals on dominant axis (detects tap / shake / circular repetition)
    x_flips = int(np.sum(np.sign(vel[1:, 0]) * np.sign(vel[:-1, 0]) < 0)) if len(vel) >= 2 else 0
    y_flips = int(np.sum(np.sign(vel[1:, 1]) * np.sign(vel[:-1, 1]) < 0)) if len(vel) >= 2 else 0

    if path_len < 0.16:
        mov = "hold"
    elif path_len > 2.2 * max(disp_norm, 0.08) and (x_flips >= 2 and y_flips >= 2):
        mov = "circle"
    elif path_len > 1.8 * max(disp_norm, 0.08) and (x_flips >= 2 or y_flips >= 2):
        mov = "tap" if y_flips >= x_flips else "shake"
    elif abs(disp[1]) >= abs(disp[0]):
        mov = "up" if disp[1] < 0 else "down"
    else:
        mov = "out" if ((disp[0] < 0) == dom_is_right) else "in"

    # Dominant handshape at mid-clip
    hand_local = (dom_h[i0:i1] - dom_h[i0:i1, 0:1]).mean(axis=0)
    hs = _classify_handshape_geom(hand_local)

    # Dominant palm orientation
    pf = compute_palm_facing(xy[i0:i1, SLICE_LHAND], xy[i0:i1, SLICE_RHAND])
    dom_pf = float(pf[:, 1 if dom_is_right else 0].mean())
    palm = "out" if dom_pf > 0.25 else ("in" if dom_pf < -0.25 else "side")

    plan = f"hands:{hands} hs:{hs} loc:{loc} mov:{mov} palm:{palm}"
    return {"hands": hands, "hs": hs, "loc": loc, "mov": mov, "palm": palm, "plan": plan}
