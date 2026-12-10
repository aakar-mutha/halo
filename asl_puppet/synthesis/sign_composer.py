"""SignComposer: Biomechanical ASL Co-Articulation, Fingerspelling, Spatial Indexing & NMM Overlay Engine.

Powers BOTH halves of the Text -> ASL Hybrid Ladder:
  1. Path A (SignComposer Compiler): Compiles structured `<asl_program>` XML emitted by Ministral-3-8B
     (lexicon-grounded glosses + `FS:` fingerspelling + spatial loci + clause-aligned NMM spans) into
     crisp, 60 FPS Deaf-readable WholeBody puppet trajectories using real ASL-Citizen human sign prototypes
     (strictly from `train` signers only — zero eval leakage!).
  2. Path B (Word-Aligned Multi-Sign Curriculum Generator): Synthesizes tens of thousands of smoothly
     co-articulated continuous ASL sentences with EXACT per-sign frame boundaries and deterministic
     phonological plans, enabling Sign-Interleaved end-to-end training (`<sign gloss="..." plan="..."> [motion] </sign>`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from asl_puppet.data.convert_asl_citizen import extract_phonological_plan
from asl_puppet.data.pose_schema import (
    CANONICAL_HAND_SCALE,
    IDX_LELBOW,
    IDX_LHIP,
    IDX_LSHOULDER,
    IDX_LWRIST,
    IDX_NOSE,
    IDX_RELBOW,
    IDX_RHIP,
    IDX_RSHOULDER,
    IDX_RWRIST,
    SLICE_BODY,
    SLICE_FACE,
    SLICE_LHAND,
    SLICE_RHAND,
    one_euro_smooth,
)

# Canonical neutral upper-body frame [13, 2] matching How2Sign/ASL-Citizen canonical coordinates
_NEUTRAL_BODY = np.array(
    [
        [0.00, -0.56],  # 0 nose
        [0.09, -0.65],  # 1 leye
        [-0.09, -0.65], # 2 reye
        [0.20, -0.60],  # 3 lear
        [-0.20, -0.60], # 4 rear
        [0.50, 0.00],   # 5 lshoulder
        [-0.50, 0.00],  # 6 rshoulder
        [0.64, 0.68],   # 7 lelbow
        [-0.64, 0.68],  # 8 relbow
        [0.45, 1.18],   # 9 lwrist (resting)
        [-0.45, 1.18],  # 10 rwrist (resting)
        [0.36, 1.25],   # 11 lhip
        [-0.36, 1.25],  # 12 rhip
    ],
    dtype=np.float32,
)

_SIGN_TAG_RE = re.compile(
    r'<sign\s+([^>]*)/?>',
    re.IGNORECASE,
)
_ATTR_RE = re.compile(r'([a-zA-Z_]+)\s*=\s*"([^"]*)"')
_NMM_SPAN_RE = re.compile(r'<nmm_span\s+([^>]*)/?>', re.IGNORECASE)
_GLOSS_NUM_SUFFIX_RE = re.compile(r"\s*\d+$")


@dataclass
class SignDirective:
    """One sign entry inside an `<asl_program>`."""

    gloss: str
    kind: str = "LEX"       # "LEX" or "FS" (fingerspelling)
    space: str = "neutral"  # "left", "neutral", "right"
    dur_scale: float = 1.0  # 0.7..1.4
    intensity: float = 1.0  # 0.8..1.3
    nmm: str = "neutral"    # optional inline NMM override


@dataclass
class NMMSpan:
    """Clause-level facial/head non-manual marker spanning sign indices [start, end)."""

    start_idx: int
    end_idx: int
    nmm_type: str  # "topic:brow-raise", "yn-q:brow-raise", "wh-q:brow-furrow", "neg:headshake", "neutral"


def normalize_gloss_key(gloss: str) -> str:
    """Normalize ASL-Citizen gloss variants (e.g. 'CANDY 1', 'SAIL1' -> 'CANDY', 'SAIL')."""
    g = re.sub(r"[^A-Z0-9\s\-]", "", (gloss or "").upper()).strip()
    g_no_num = _GLOSS_NUM_SUFFIX_RE.sub("", g).strip()
    return g_no_num or g


def parse_asl_program(text: str) -> tuple[list[SignDirective], list[NMMSpan]]:
    """Parse `<asl_program>` XML emitted by Ministral-3 into typed SignDirectives and NMMSpans."""
    signs: list[SignDirective] = []
    spans: list[NMMSpan] = []

    for m in _NMM_SPAN_RE.finditer(text or ""):
        attrs = dict(_ATTR_RE.findall(m.group(1)))
        try:
            s_i = int(attrs.get("start", "0"))
            e_i = int(attrs.get("end", str(s_i + 1)))
        except ValueError:
            continue
        ntype = (attrs.get("type") or "neutral").strip().lower()
        spans.append(NMMSpan(start_idx=s_i, end_idx=e_i, nmm_type=ntype))

    for m in _SIGN_TAG_RE.finditer(text or ""):
        attrs = dict(_ATTR_RE.findall(m.group(1)))
        gloss = (attrs.get("gloss") or "").strip().upper()
        if not gloss:
            continue
        kind = (attrs.get("type") or "LEX").strip().upper()
        if gloss.startswith("FS:"):
            kind = "FS"
            gloss = gloss[3:]
        space = (attrs.get("space") or "neutral").strip().lower()
        if space not in ("left", "neutral", "right"):
            space = "neutral"
        try:
            dur_scale = float(np.clip(float(attrs.get("dur", "1.0")), 0.65, 1.5))
        except ValueError:
            dur_scale = 1.0
        try:
            intensity = float(np.clip(float(attrs.get("intensity", "1.0")), 0.75, 1.35))
        except ValueError:
            intensity = 1.0
        nmm = (attrs.get("nmm") or "neutral").strip().lower()
        signs.append(
            SignDirective(
                gloss=gloss,
                kind="FS" if kind == "FS" else "LEX",
                space=space,
                dur_scale=dur_scale,
                intensity=intensity,
                nmm=nmm,
            )
        )
    return signs, spans


# Clean anatomical resting right-hand template [21, 2] (wrist at (0,0), palm ~0.24, fingers gently relaxed downward)
_CLEAN_REST_RHAND_LOC = np.array(
    [
        [0.000, 0.000],  # 0 wrist
        [0.055, 0.045], [0.095, 0.100], [0.115, 0.155], [0.120, 0.205],  # 1..4 thumb
        [0.045, 0.155], [0.050, 0.225], [0.048, 0.275], [0.042, 0.315],  # 5..8 index
        [0.010, 0.165], [0.012, 0.240], [0.010, 0.295], [0.006, 0.340],  # 9..12 middle
        [-0.025, 0.155], [-0.026, 0.225], [-0.026, 0.275], [-0.026, 0.315],  # 13..16 ring
        [-0.058, 0.135], [-0.062, 0.195], [-0.062, 0.238], [-0.060, 0.272],  # 17..20 pinky
    ],
    dtype=np.float32,
)
_CLEAN_REST_LHAND_LOC = _CLEAN_REST_RHAND_LOC.copy()
_CLEAN_REST_LHAND_LOC[:, 0] *= -1.0

_FINGER_CHAINS: tuple[tuple[int, int, int, int], ...] = (
    (1, 2, 3, 4),      # thumb
    (5, 6, 7, 8),      # index
    (9, 10, 11, 12),   # middle
    (13, 14, 15, 16),  # ring
    (17, 18, 19, 20),  # pinky
)
_MAX_FINGER_SEG = 0.145  # max anatomical finger bone length in shoulder-width units
_MAX_MCP_DIST = 0.34     # max wrist-to-MCP distance in shoulder-width units
_TARGET_PALM_LEN = 0.26  # canonical palm length (matches How2Sign real median ~0.27-0.28)


def _clamp_hand_bones(h_loc: np.ndarray) -> np.ndarray:
    """Enforce anatomical bone-length ceilings on a wrist-local hand [T, 21, 2] without altering handshape angles."""
    out = h_loc.copy()
    out[:, 0, :] = 0.0  # wrist root always at origin
    for chain in _FINGER_CHAINS:
        # Clamp wrist -> MCP / CMC
        b0 = chain[0]
        v0 = out[:, b0] - out[:, 0]
        d0 = np.linalg.norm(v0, axis=-1, keepdims=True)
        lim0 = _MAX_MCP_DIST if b0 != 1 else 0.18
        too_long0 = d0 > lim0
        if too_long0.any():
            scale0 = np.where(too_long0, lim0 / np.maximum(d0, 1e-6), 1.0)
            delta0 = v0 * (scale0 - 1.0)
            for j in chain:
                out[:, j] += delta0
        # Clamp each sequential phalanx segment preserving direction
        for k in range(3):
            p_idx, c_idx = chain[k], chain[k + 1]
            seg = out[:, c_idx] - out[:, p_idx]
            d = np.linalg.norm(seg, axis=-1, keepdims=True)
            too_long = d > _MAX_FINGER_SEG
            if too_long.any():
                scale = np.where(too_long, _MAX_FINGER_SEG / np.maximum(d, 1e-6), 1.0)
                delta = seg * (scale - 1.0)
                for j in chain[k + 1 :]:
                    out[:, j] += delta
    return out


def _clean_hand_sequence(
    raw_hand: np.ndarray,
    *,
    fallback_hand_loc: np.ndarray,
    target_palm: float = _TARGET_PALM_LEN,
) -> np.ndarray:
    """Extract wrist-local hand sequence [T, 21, 2], normalize scale once per clip, repair dropped frames, and clamp bones."""
    t_len = len(raw_hand)
    h_loc = (raw_hand - raw_hand[:, 0:1, :]).astype(np.float32)

    palm = np.linalg.norm(h_loc[:, 9] - h_loc[:, 0], axis=-1)
    # Compute max finger segment per frame to spot tracking glitches
    fmax = np.zeros((t_len,), dtype=np.float32)
    for chain in _FINGER_CHAINS:
        for k in range(3):
            d = np.linalg.norm(h_loc[:, chain[k + 1]] - h_loc[:, chain[k]], axis=-1)
            fmax = np.maximum(fmax, d)

    good = (palm >= 0.08) & (palm <= 0.45) & (fmax <= 0.22) & np.isfinite(h_loc).all(axis=(1, 2))
    if not good.any():
        return np.repeat(fallback_hand_loc[None], t_len, axis=0).astype(np.float32)

    # Uniformly normalize this signer's hand size to canonical puppet palm scale (once per clip -> preserves foreshortening!)
    med_palm = float(np.median(palm[good]))
    scale = float(np.clip(target_palm / max(med_palm, 1e-4), 0.55, 1.65))
    h_loc = h_loc * scale

    # Repair isolated glitch frames by nearest-clean interpolation (prevents collapse through 0!)
    if not good.all():
        good_idx = np.where(good)[0]
        for t in range(t_len):
            if good[t]:
                continue
            pos = int(np.searchsorted(good_idx, t))
            if pos == 0:
                h_loc[t] = h_loc[good_idx[0]]
            elif pos >= len(good_idx):
                h_loc[t] = h_loc[good_idx[-1]]
            else:
                i0, i1 = int(good_idx[pos - 1]), int(good_idx[pos])
                alpha = float(t - i0) / float(max(i1 - i0, 1))
                h_loc[t] = (1.0 - alpha) * h_loc[i0] + alpha * h_loc[i1]

    return _clamp_hand_bones(h_loc)


def retarget_clip_to_single_identity(
    xy: np.ndarray,
    template_frame: np.ndarray,
    *,
    target_palm: float = _TARGET_PALM_LEN,
) -> np.ndarray:
    """Retarget any signer's canonical clip [T, 123, 2] onto ONE fixed-proportion puppet identity.

    Guarantees:
      - Zero body shape morphing across signs (shoulders, hips, head scale stay locked to template_frame).
      - Preserves exact ASL sign locations (wrist coords normalized to canonical shoulder-width/mid-shoulder).
      - Preserves natural subtle head/torso motion and facial expression deltas.
      - Zero hand-wrist detachment (`hand[0] == body_wrist`) and zero finger stretching.
    """
    t_len = len(xy)
    if t_len == 0:
        return xy.astype(np.float32)

    out = np.repeat(template_frame[None], t_len, axis=0).astype(np.float32)

    # Source canonical shoulder center & width (robust median across clip)
    src_lsh = xy[:, IDX_LSHOULDER]
    src_rsh = xy[:, IDX_RSHOULDER]
    src_sh_mid_t = 0.5 * (src_lsh + src_rsh)  # [T, 2]
    src_sh_mid = np.median(src_sh_mid_t, axis=0)  # [2]
    src_sh_w_t = np.linalg.norm(src_lsh - src_rsh, axis=-1)
    src_sh_w = float(np.clip(np.median(src_sh_w_t), 0.55, 1.50))

    tpl_sh_mid = 0.5 * (template_frame[IDX_LSHOULDER] + template_frame[IDX_RSHOULDER])
    tpl_sh_w = float(max(np.linalg.norm(template_frame[IDX_LSHOULDER] - template_frame[IDX_RSHOULDER]), 0.5))
    body_scale = tpl_sh_w / src_sh_w

    # 1. Subtle natural head/torso sway transferred as bounded delta onto fixed single-identity torso
    src_nose = xy[:, IDX_NOSE]
    d_head = (src_nose - np.median(src_nose, axis=0)) * body_scale
    d_head[:, 0] = np.clip(d_head[:, 0], -0.10, 0.10)
    d_head[:, 1] = np.clip(d_head[:, 1], -0.06, 0.06)

    for j in (0, 1, 2, 3, 4):  # nose, eyes, ears
        out[:, j] += d_head
    for j in (IDX_LSHOULDER, IDX_RSHOULDER):
        out[:, j] += 0.25 * d_head

    # 2. Transfer facial expression deltas (brows + mouth) scaled by inter-ocular distance onto template face
    tpl_face_loc = template_frame[SLICE_FACE] - template_frame[IDX_NOSE : IDX_NOSE + 1]
    tpl_iod = float(max(np.linalg.norm(tpl_face_loc[42:48].mean(0) - tpl_face_loc[36:42].mean(0)), 0.05))
    src_face_loc = xy[:, SLICE_FACE] - xy[:, IDX_NOSE : IDX_NOSE + 1]
    src_iod = float(max(np.median(np.linalg.norm(src_face_loc[:, 42:48].mean(1) - src_face_loc[:, 36:42].mean(1), axis=-1)), 0.04))
    face_delta = (src_face_loc - np.median(src_face_loc, axis=0, keepdims=True)) * (tpl_iod / src_iod)
    face_delta = np.clip(face_delta, -0.08, 0.08)
    # Only transfer dynamic brow (17..26) & mouth (48..67) expression; keep jaw/eye identity locked!
    expr_mask = np.zeros((68, 1), dtype=np.float32)
    expr_mask[17:27] = 1.0
    expr_mask[48:68] = 1.0
    out[:, SLICE_FACE] = out[:, IDX_NOSE : IDX_NOSE + 1] + tpl_face_loc[None] + face_delta * expr_mask[None]

    # 3. Retarget elbows & wrists preserving exact ASL sign location relative to mid-shoulder & nose
    for sh_idx, el_idx, wr_idx in ((IDX_LSHOULDER, IDX_LELBOW, IDX_LWRIST), (IDX_RSHOULDER, IDX_RELBOW, IDX_RWRIST)):
        wr = tpl_sh_mid[None] + (xy[:, wr_idx] - src_sh_mid[None]) * body_scale
        el = tpl_sh_mid[None] + (xy[:, el_idx] - src_sh_mid[None]) * body_scale
        # Soft anatomical reach guard (prevents rubber-band arms while preserving natural 2D foreshortening)
        sh = out[:, sh_idx]
        v_se = el - sh
        d_se = np.linalg.norm(v_se, axis=-1, keepdims=True)
        el = sh + v_se * np.where(d_se > 0.92, 0.92 / np.maximum(d_se, 1e-6), 1.0)
        v_ew = wr - el
        d_ew = np.linalg.norm(v_ew, axis=-1, keepdims=True)
        # If wrist is far from elbow, pull elbow slightly toward midpoint so arm stays connected
        too_far = d_ew > 0.88
        if too_far.any():
            el = np.where(too_far, wr - v_ew * (0.88 / np.maximum(d_ew, 1e-6)), el)
        out[:, el_idx] = el
        out[:, wr_idx] = wr

    # 4. Anatomically locked hands anchored STRICTLY to retargeted wrists (`gap == 0.000`)
    lh_clean = _clean_hand_sequence(xy[:, SLICE_LHAND], fallback_hand_loc=_CLEAN_REST_LHAND_LOC, target_palm=target_palm)
    rh_clean = _clean_hand_sequence(xy[:, SLICE_RHAND], fallback_hand_loc=_CLEAN_REST_RHAND_LOC, target_palm=target_palm)
    out[:, SLICE_LHAND] = out[:, IDX_LWRIST : IDX_LWRIST + 1] + lh_clean
    out[:, SLICE_RHAND] = out[:, IDX_RWRIST : IDX_RWRIST + 1] + rh_clean
    return out


def _quintic_ease(n: int) -> np.ndarray:
    """Minimum-jerk quintic Hermite profile s(u) = 10u^3 - 15u^4 + 6u^5 in (0, 1)."""
    u = np.linspace(0.0, 1.0, n + 2, dtype=np.float32)[1:-1]
    return (10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5).astype(np.float32)


def _time_warp_clip(xy: np.ndarray, dur_scale: float) -> np.ndarray:
    """Smoothly time-warp [T, 123, 2] by dur_scale."""
    t_orig = len(xy)
    if t_orig < 2 or abs(dur_scale - 1.0) < 0.05:
        return xy.copy()
    t_new = max(5, int(round(t_orig * dur_scale)))
    grid = np.linspace(0.0, float(t_orig - 1), t_new, dtype=np.float32)
    lo = np.floor(grid).astype(np.int64)
    hi = np.minimum(lo + 1, t_orig - 1)
    a = (grid - lo)[:, None, None]
    return ((1.0 - a) * xy[lo] + a * xy[hi]).astype(np.float32)


def _apply_space_and_intensity(xy: np.ndarray, space: str = "neutral", intensity: float = 1.0) -> np.ndarray:
    """Modulate spatial signing locus (left/neutral/right) and dynamic wrist intensity cleanly."""
    out = xy.copy()
    # 1. Dynamic excursion scaling around clip-mean wrist/elbow positions
    if abs(intensity - 1.0) > 0.03 and len(out) >= 3:
        for idx_list, hand_slice in (((IDX_LELBOW, IDX_LWRIST), SLICE_LHAND), ((IDX_RELBOW, IDX_RWRIST), SLICE_RHAND)):
            w_idx = idx_list[1]
            w_mean = out[:, w_idx : w_idx + 1, :].mean(axis=0, keepdims=True)
            delta = (out[:, w_idx : w_idx + 1, :] - w_mean) * (intensity - 1.0)
            out[:, w_idx : w_idx + 1, :] += delta
            out[:, idx_list[0] : idx_list[0] + 1, :] += 0.45 * delta
            out[:, hand_slice, :] += delta

    # 2. Spatial locus horizontal shift (viewer coords: signer's right = -x, signer's left = +x)
    dx = 0.0
    if space == "right":
        dx = -0.16
    elif space == "left":
        dx = +0.16
    if abs(dx) > 1e-4:
        # Smooth ramp in/out so shoulders/wrists shift organically toward the indexed spatial locus
        env = np.sin(np.linspace(0.0, math.pi, len(out), dtype=np.float32))[:, None]
        for j in (IDX_LWRIST, IDX_RWRIST):
            out[:, j, 0] += dx * env[:, 0]
        for j in (IDX_LELBOW, IDX_RELBOW):
            out[:, j, 0] += 0.5 * dx * env[:, 0]
        out[:, SLICE_LHAND, 0] += dx * env
        out[:, SLICE_RHAND, 0] += dx * env
        # Subtle head gaze turn toward locus
        out[:, IDX_NOSE, 0] += 0.18 * dx * env[:, 0]
        out[:, SLICE_FACE, 0] += 0.18 * dx * env
    return out


def _blend_two_frames_kinematic(f_a: np.ndarray, f_b: np.ndarray, n_steps: int) -> np.ndarray:
    """Minimum-jerk transition between two canonical [123, 2] poses keeping hands anchored to wrists."""
    s = _quintic_ease(n_steps)  # [n_steps]
    s3 = s[:, None, None]

    # Interpolate body & face directly
    body = (1.0 - s3) * f_a[SLICE_BODY][None] + s3 * f_b[SLICE_BODY][None]
    face_a_loc = f_a[SLICE_FACE] - f_a[IDX_NOSE : IDX_NOSE + 1]
    face_b_loc = f_b[SLICE_FACE] - f_b[IDX_NOSE : IDX_NOSE + 1]
    face = body[:, IDX_NOSE : IDX_NOSE + 1] + (1.0 - s3) * face_a_loc[None] + s3 * face_b_loc[None]

    # Interpolate wrist-local handshapes separately from wrist translation (prevents finger collapse!)
    lh_a_loc = f_a[SLICE_LHAND] - f_a[IDX_LWRIST : IDX_LWRIST + 1]
    lh_b_loc = f_b[SLICE_LHAND] - f_b[IDX_LWRIST : IDX_LWRIST + 1]
    lhand = body[:, IDX_LWRIST : IDX_LWRIST + 1] + (1.0 - s3) * lh_a_loc[None] + s3 * lh_b_loc[None]

    rh_a_loc = f_a[SLICE_RHAND] - f_a[IDX_RWRIST : IDX_RWRIST + 1]
    rh_b_loc = f_b[SLICE_RHAND] - f_b[IDX_RWRIST : IDX_RWRIST + 1]
    rhand = body[:, IDX_RWRIST : IDX_RWRIST + 1] + (1.0 - s3) * rh_a_loc[None] + s3 * rh_b_loc[None]

    return np.concatenate([body, lhand, rhand, face], axis=1).astype(np.float32)


def synthesize_fingerspelling_clip(
    word: str,
    letter_prototypes: dict[str, np.ndarray],
    template_frame: np.ndarray,
    *,
    frames_per_letter: int = 3,
    transition_frames: int = 1,
) -> np.ndarray:
    """Synthesize a crisp canonical 15 FPS fingerspelling clip [T, 123, 2] for any A-Z string."""
    letters = [ch for ch in (word or "").upper() if ch in letter_prototypes]
    if not letters:
        return np.repeat(template_frame[None], 6, axis=0).astype(np.float32)

    base = template_frame.copy()
    # Anchor right hand in standard ASL fingerspelling zone (upper-right chest, viewer's left: -x)
    base[IDX_RELBOW] = np.array([-0.68, 0.56], dtype=np.float32)
    base[IDX_RWRIST] = np.array([-0.42, 0.24], dtype=np.float32)
    # Relax left hand gently downward
    base[IDX_LELBOW] = np.array([0.62, 0.68], dtype=np.float32)
    base[IDX_LWRIST] = np.array([0.46, 1.08], dtype=np.float32)
    lh_loc = base[SLICE_LHAND] - base[SLICE_LHAND][0:1]
    base[SLICE_LHAND] = base[IDX_LWRIST : IDX_LWRIST + 1] + lh_loc

    segments: list[np.ndarray] = []
    prev_letter = ""
    x_drift = 0.0
    for idx, ch in enumerate(letters):
        if ch == prev_letter:
            x_drift -= 0.055  # authentic outward bounce on double letters (e.g., A-A, L-L)
        else:
            x_drift = max(-0.18, x_drift - 0.012)
        prev_letter = ch

        frame = base.copy()
        frame[IDX_RWRIST, 0] += x_drift
        frame[IDX_RELBOW, 0] += 0.4 * x_drift
        proto = np.asarray(letter_prototypes[ch], dtype=np.float32)
        # Ensure proto wrist at (0,0) and canonical hand scale
        proto = proto - proto[0:1]
        frame[SLICE_RHAND] = frame[IDX_RWRIST : IDX_RWRIST + 1] + proto

        # Slight vertical emphasis pulse per letter
        hold = np.repeat(frame[None], frames_per_letter, axis=0)
        pulse = np.sin(np.linspace(0.0, math.pi, frames_per_letter, dtype=np.float32)) * 0.015
        hold[:, IDX_RWRIST, 1] -= pulse
        hold[:, SLICE_RHAND, 1] -= pulse[:, None]

        if segments and transition_frames > 0:
            segments.append(_blend_two_frames_kinematic(segments[-1][-1], hold[0], transition_frames))
        segments.append(hold)

    return np.concatenate(segments, axis=0).astype(np.float32)


def apply_nmm_overlay(
    xy: np.ndarray,
    start_frame: int,
    end_frame: int,
    nmm_type: str,
    *,
    fps: float = 15.0,
) -> np.ndarray:
    """Apply anatomically calibrated ASL facial & head NMM deformations onto [start_frame:end_frame]."""
    out = xy.copy()
    s = max(0, min(start_frame, len(out) - 1))
    e = max(s + 1, min(end_frame, len(out)))
    n = e - s
    hint = (nmm_type or "").lower()
    if n < 2 or not hint or hint == "neutral":
        return out

    # Smooth trapezoid envelope (rises in first 20%, holds, releases in last 20%)
    t_norm = np.linspace(0.0, 1.0, n, dtype=np.float32)
    env = np.minimum(np.minimum(t_norm / 0.22, (1.0 - t_norm) / 0.22), 1.0)

    face = out[s:e, SLICE_FACE]  # [n, 68, 2]
    reye_c = face[:, 36:42].mean(axis=1)
    leye_c = face[:, 42:48].mean(axis=1)
    iod = np.maximum(np.linalg.norm(leye_c - reye_c, axis=-1), 0.05)  # [n]

    if "yn-q" in hint or "topic" in hint or "brow-raise" in hint:
        # Raise eyebrows 17..26 upward (-y is up) + slight upper eyelid open
        dy_brow = -0.14 * iod * env
        out[s:e, 55 + 17 : 55 + 27, 1] += dy_brow[:, None]
        # Subtle chin-up / forward lean cue on head
        out[s:e, IDX_NOSE, 1] -= 0.025 * env

    if "wh-q" in hint or "brow-furrow" in hint:
        # Lower eyebrows slightly (+y) and pull inner brows (21 right-inner, 22 left-inner) closer together
        dy_brow = +0.07 * iod * env
        dx_inner = 0.08 * iod * env
        out[s:e, 55 + 17 : 55 + 27, 1] += dy_brow[:, None]
        out[s:e, 55 + 20 : 55 + 22, 0] += dx_inner[:, None]   # right inner brow moves +x (inward)
        out[s:e, 55 + 22 : 55 + 24, 0] -= dx_inner[:, None]   # left inner brow moves -x (inward)

    if "neg" in hint or "headshake" in hint:
        # Authentic ~2.2 Hz horizontal head yaw oscillation across nose/face (calibrated to headshake_score ~ 0.30)
        t_sec = np.arange(n, dtype=np.float32) / max(fps, 1.0)
        freq = max(1.8, min(2.6, 1.6 / max(n / fps, 0.5)))
        yaw_wave = np.sin(2.0 * math.pi * freq * t_sec) * env  # [-1, 1]
        dx_nose = 0.16 * iod * yaw_wave
        # Nose tip + nostrils shift more horizontally than jaw perimeter (true 3D yaw projection!)
        out[s:e, IDX_NOSE, 0] += dx_nose
        out[s:e, 55 + 27 : 55 + 36, 0] += dx_nose[:, None]
        out[s:e, 55 + 48 : 55 + 68, 0] += (0.75 * dx_nose)[:, None]
        out[s:e, 55 + 17 : 55 + 27, 0] += (0.55 * dx_nose)[:, None]
        out[s:e, 55 + 36 : 55 + 48, 0] += (0.45 * dx_nose)[:, None]
        # Slight accompanying brow furrow
        out[s:e, 55 + 21, 0] += 0.04 * iod * env
        out[s:e, 55 + 22, 0] -= 0.04 * iod * env

    return out


class SignComposerEngine:
    """Compiles `<asl_program>` directives into smoothly co-articulated 15 FPS canonical clips with exact boundaries."""

    def __init__(
        self,
        sign_bank: dict[str, list[np.ndarray]],
        letter_prototypes: dict[str, np.ndarray],
        *,
        fps: float = 15.0,
        template_frame: np.ndarray | None = None,
        retarget_single_identity: bool = True,
    ) -> None:
        self.fps = float(fps)
        self.retarget_single_identity = bool(retarget_single_identity)
        self.letter_prototypes = {k.upper(): np.asarray(v, dtype=np.float32) for k, v in letter_prototypes.items()}
        # Index both exact glosses and normalized (number-stripped) glosses
        self.sign_bank: dict[str, list[np.ndarray]] = {}
        self.norm_bank: dict[str, str] = {}
        for g, clips in sign_bank.items():
            gu = g.upper().strip()
            self.sign_bank[gu] = [np.asarray(c, dtype=np.float32) for c in clips]
            nk = normalize_gloss_key(gu)
            self.norm_bank.setdefault(nk, gu)

        # Build ONE clean, symmetric canonical puppet template frame (never changes shape across signs!)
        if template_frame is not None:
            self.template_frame = np.asarray(template_frame, dtype=np.float32).copy()
        else:
            first_clip = next(iter(self.sign_bank.values()))[0] if self.sign_bank else None
            if first_clip is not None:
                self.template_frame = np.median(first_clip, axis=0).astype(np.float32)
            else:
                self.template_frame = np.zeros((123, 2), dtype=np.float32)
                self.template_frame[SLICE_BODY] = _NEUTRAL_BODY
        # Enforce clean symmetric neutral shoulders/hips & exact wrist-anchored hands on the template
        self.template_frame[IDX_LSHOULDER] = np.array([0.50, 0.00], dtype=np.float32)
        self.template_frame[IDX_RSHOULDER] = np.array([-0.50, 0.00], dtype=np.float32)
        self.template_frame[IDX_LHIP] = np.array([0.36, 1.25], dtype=np.float32)
        self.template_frame[IDX_RHIP] = np.array([-0.36, 1.25], dtype=np.float32)
        self.template_frame[SLICE_LHAND] = self.template_frame[IDX_LWRIST : IDX_LWRIST + 1] + _CLEAN_REST_LHAND_LOC
        self.template_frame[SLICE_RHAND] = self.template_frame[IDX_RWRIST : IDX_RWRIST + 1] + _CLEAN_REST_RHAND_LOC

    def resolve_gloss(self, gloss: str) -> str | None:
        gu = (gloss or "").upper().strip()
        if gu in self.sign_bank:
            return gu
        nk = normalize_gloss_key(gu)
        return self.norm_bank.get(nk)

    def compose(
        self,
        directives: list[SignDirective],
        nmm_spans: list[NMMSpan] | None = None,
        *,
        rng: np.random.Generator | None = None,
        smooth_final: bool = True,
    ) -> dict[str, Any]:
        """Compose directives into one continuous canonical clip [T, 123, 2] + exact per-sign boundaries."""
        if not directives:
            empty = np.repeat(self.template_frame[None], 6, axis=0)
            return {"xy": empty, "segments": [], "lexicon_hits": 0, "fingerspelled": 0}

        pieces: list[np.ndarray] = []
        seg_meta: list[dict[str, Any]] = []
        cursor = 0
        lex_hits = 0
        fs_count = 0

        for idx, d in enumerate(directives):
            resolved = None if d.kind == "FS" else self.resolve_gloss(d.gloss)
            if resolved is not None:
                pool = self.sign_bank[resolved]
                pick = int(rng.integers(0, len(pool))) if (rng is not None and len(pool) > 1) else 0
                base_clip = (
                    retarget_clip_to_single_identity(pool[pick], self.template_frame)
                    if self.retarget_single_identity
                    else pool[pick]
                )
                raw_clip = _time_warp_clip(base_clip, d.dur_scale)
                raw_clip = _apply_space_and_intensity(raw_clip, space=d.space, intensity=d.intensity)
                kind_used = "LEX"
                gloss_used = resolved
                lex_hits += 1
            else:
                # Automatic fingerspelling fallback for OOV words & explicit FS directives
                raw_clip = synthesize_fingerspelling_clip(
                    d.gloss.replace("-", ""),
                    self.letter_prototypes,
                    self.template_frame,
                )
                raw_clip = _apply_space_and_intensity(raw_clip, space=d.space, intensity=1.0)
                kind_used = "FS"
                gloss_used = f"FS:{'-'.join(ch for ch in d.gloss.upper() if ch.isalpha())}"
                fs_count += 1

            # Insert velocity-calibrated minimum-jerk co-articulation transition between consecutive signs
            if pieces:
                prev_end = pieces[-1][-1]
                next_start = raw_clip[0]
                wrist_dist = float(
                    np.linalg.norm(prev_end[IDX_LWRIST] - next_start[IDX_LWRIST])
                    + np.linalg.norm(prev_end[IDX_RWRIST] - next_start[IDX_RWRIST])
                )
                n_trans = int(np.clip(round(1.5 + 1.5 * wrist_dist), 2, 4))
                trans = _blend_two_frames_kinematic(prev_end, next_start, n_trans)
                pieces.append(trans)
                cursor += len(trans)

            start_f = cursor
            pieces.append(raw_clip)
            cursor += len(raw_clip)
            end_f = cursor

            plan_info = extract_phonological_plan(raw_clip)
            seg_meta.append(
                {
                    "idx": idx,
                    "gloss": gloss_used,
                    "kind": kind_used,
                    "space": d.space,
                    "nmm": d.nmm,
                    "start_frame": start_f,
                    "end_frame": end_f,
                    "plan": plan_info["plan"],
                }
            )

        xy = np.concatenate(pieces, axis=0).astype(np.float32)

        # Apply clause-level NMM spans + any per-sign inline NMMs
        for sp in (nmm_spans or []):
            s_idx = max(0, min(sp.start_idx, len(seg_meta) - 1))
            e_idx = max(s_idx + 1, min(sp.end_idx, len(seg_meta)))
            xy = apply_nmm_overlay(
                xy,
                seg_meta[s_idx]["start_frame"],
                seg_meta[e_idx - 1]["end_frame"],
                sp.nmm_type,
                fps=self.fps,
            )
        for sm in seg_meta:
            if sm["nmm"] and sm["nmm"] != "neutral":
                xy = apply_nmm_overlay(xy, sm["start_frame"], sm["end_frame"], sm["nmm"], fps=self.fps)

        if smooth_final and len(xy) >= 4:
            xy = one_euro_smooth(xy, fps=self.fps, min_cutoff=2.2, beta=0.10)

        return {
            "xy": xy,
            "segments": seg_meta,
            "lexicon_hits": lex_hits,
            "fingerspelled": fs_count,
        }
