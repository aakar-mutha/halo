"""Unit tests for `asl_puppet.data.convert_mogloss`."""

from __future__ import annotations

import numpy as np
import pytest

from asl_puppet.data.convert_mogloss import (
    DEFAULT_REF_FACE_H_OVER_IOD,
    DEFAULT_REF_FACE_H_OVER_JAW,
    clip_passes_quality_filter,
    estimate_clip_aspect_ratio,
    mogloss_npz_to_canonical,
)
from asl_puppet.data.pose_schema import (
    CANONICAL_TOTAL_POINTS,
    FACE_INDICES,
    LEFT_HAND_INDICES,
    RIGHT_HAND_INDICES,
)


def _make_synthetic_isotropic_kp133(t_len: int = 24, width: float = 1280.0, height: float = 720.0) -> tuple[np.ndarray, np.ndarray]:
    """Build a realistic frontal upper-body + face + hands 133-pt sequence in (x/W, y/H) coords."""
    kp_px = np.zeros((t_len, 133, 2), dtype=np.float32)
    sc = np.full((t_len, 133), 0.92, dtype=np.float32)

    cx, cy = width * 0.5, height * 0.55
    sw = min(width, height) * 0.36  # shoulder width in isotropic pixels

    # Upper body (0..12)
    kp_px[:, 0] = [cx, cy - 0.54 * sw]  # nose
    kp_px[:, 1] = [cx + 0.07 * sw, cy - 0.62 * sw]  # leye
    kp_px[:, 2] = [cx - 0.07 * sw, cy - 0.62 * sw]  # reye
    kp_px[:, 3] = [cx + 0.16 * sw, cy - 0.60 * sw]  # lear
    kp_px[:, 4] = [cx - 0.16 * sw, cy - 0.60 * sw]  # rear
    kp_px[:, 5] = [cx + 0.50 * sw, cy]  # lshoulder
    kp_px[:, 6] = [cx - 0.50 * sw, cy]  # rshoulder
    kp_px[:, 7] = [cx + 0.62 * sw, cy + 0.65 * sw]  # lelbow
    kp_px[:, 8] = [cx - 0.62 * sw, cy + 0.65 * sw]  # relbow

    t = np.linspace(0.0, 2.0 * np.pi, t_len, dtype=np.float32)
    kp_px[:, 9, 0] = cx + 0.30 * sw + 0.08 * sw * np.sin(t)
    kp_px[:, 9, 1] = cy + 0.30 * sw - 0.12 * sw * np.cos(t)
    kp_px[:, 10, 0] = cx - 0.28 * sw + 0.10 * sw * np.cos(t)
    kp_px[:, 10, 1] = cy + 0.25 * sw - 0.15 * sw * np.sin(t)
    kp_px[:, 11] = [cx + 0.36 * sw, cy + 1.35 * sw]
    kp_px[:, 12] = [cx - 0.36 * sw, cy + 1.35 * sw]

    # 68-pt face with exact reference proportions: face_h / iod_x == DEFAULT_REF_FACE_H_OVER_IOD
    iod = 0.14 * sw
    eye_y = cy - 0.62 * sw
    face_h = DEFAULT_REF_FACE_H_OVER_IOD * iod
    jaw_w = face_h / DEFAULT_REF_FACE_H_OVER_JAW
    face_local = np.zeros((68, 2), dtype=np.float32)
    # Jawline 0..16
    jaw_x = np.linspace(-0.5 * jaw_w, 0.5 * jaw_w, 17, dtype=np.float32)
    jaw_y = eye_y + face_h * np.sin(np.linspace(0.1, np.pi - 0.1, 17, dtype=np.float32))
    face_local[0:17, 0] = cx + jaw_x
    face_local[0:17, 1] = jaw_y
    face_local[8] = [cx, eye_y + face_h]
    # Brows 17..26
    face_local[17:22, 0] = cx - np.linspace(0.85, 0.25, 5) * iod
    face_local[17:22, 1] = eye_y - 0.35 * iod
    face_local[22:27, 0] = cx + np.linspace(0.25, 0.85, 5) * iod
    face_local[22:27, 1] = eye_y - 0.35 * iod
    # Nose 27..35
    face_local[27:31, 0] = cx
    face_local[27:31, 1] = np.linspace(eye_y, eye_y + 0.48 * face_h, 4)
    face_local[31:36, 0] = cx + np.linspace(-0.22, 0.22, 5) * iod
    face_local[31:36, 1] = eye_y + 0.52 * face_h
    # Right eye 36..41, Left eye 42..47
    face_local[36:42, 0] = cx - 0.5 * iod
    face_local[36:42, 1] = eye_y
    face_local[42:48, 0] = cx + 0.5 * iod
    face_local[42:48, 1] = eye_y
    # Mouth 48..67
    face_local[48:68, 0] = cx
    face_local[48:68, 1] = eye_y + 0.72 * face_h
    kp_px[:, FACE_INDICES] = face_local[None, :, :]

    # Hands anchored at wrists
    hand_offsets = np.zeros((21, 2), dtype=np.float32)
    for k in range(1, 21):
        hand_offsets[k] = [((k % 5) - 2) * 0.04 * sw, -(k // 4) * 0.05 * sw]
    kp_px[:, LEFT_HAND_INDICES] = kp_px[:, 9:10, :] + hand_offsets[None, :, :]
    kp_px[:, RIGHT_HAND_INDICES] = kp_px[:, 10:11, :] + hand_offsets[None, :, :]

    # Normalize exactly like MoGloss: x / W, y / H
    kp_norm = kp_px.copy()
    kp_norm[:, :, 0] /= width
    kp_norm[:, :, 1] /= height
    return kp_norm, sc


@pytest.mark.parametrize(
    ("width", "height"),
    [(1280.0, 720.0), (640.0, 480.0), (512.0, 512.0), (720.0, 1280.0)],
)
def test_aspect_ratio_recovery_and_invariance(width: float, height: float) -> None:
    kp_norm, sc = _make_synthetic_isotropic_kp133(t_len=24, width=width, height=height)
    ar, method = estimate_clip_aspect_ratio(kp_norm, sc)
    assert method == "face_iod"
    assert ar == pytest.approx(width / height, rel=1e-3)

    clip_w, info = mogloss_npz_to_canonical(kp_norm, sc, fps=15.0)
    assert clip_w.xy.shape == (24, CANONICAL_TOTAL_POINTS, 2)
    assert info["aspect_ratio"] == pytest.approx(width / height, rel=1e-3)
    ok, reason = clip_passes_quality_filter(clip_w)
    assert ok, reason

    # Canonical output must be identical across 16:9, 4:3, 1:1, and 9:16 encodings of the same pose!
    kp_sq, sc_sq = _make_synthetic_isotropic_kp133(t_len=24, width=512.0, height=512.0)
    clip_sq, _ = mogloss_npz_to_canonical(kp_sq, sc_sq, fps=15.0)
    assert np.allclose(clip_w.xy, clip_sq.xy, atol=1e-3)


def test_absent_left_hand_handled_cleanly() -> None:
    kp_norm, sc = _make_synthetic_isotropic_kp133(t_len=20, width=1280.0, height=720.0)
    kp_norm[:, LEFT_HAND_INDICES] = 0.0
    sc[:, LEFT_HAND_INDICES] = 0.0

    clip, _ = mogloss_npz_to_canonical(kp_norm, sc, fps=15.0)
    assert np.isfinite(clip.xy).all()
    ok, reason = clip_passes_quality_filter(clip)
    assert ok, reason
    # Left hand should stay near left wrist, not jump to origin
    lw = clip.xy[:, 9]
    lh_wrist = clip.xy[:, 13]
    assert float(np.max(np.linalg.norm(lh_wrist - lw, axis=-1))) < 0.15


def test_person_swap_jump_rejected() -> None:
    kp_norm, sc = _make_synthetic_isotropic_kp133(t_len=20, width=1280.0, height=720.0)
    # Teleport entire person sideways mid-clip (multi-person detector ID swap)
    kp_norm[10:, :, 0] += 0.45
    clip, _ = mogloss_npz_to_canonical(kp_norm, sc, fps=15.0, smooth=False)
    ok, reason = clip_passes_quality_filter(clip)
    assert not ok
    assert reason == "person_swap_jump"


def test_staggered_finger_dropout_no_spiderweb() -> None:
    """Regression test: staggered leading/trailing finger dropouts while wrist moves must never stretch fingers."""
    kp_norm, sc = _make_synthetic_isotropic_kp133(t_len=30, width=1280.0, height=720.0)
    # Move left wrist & left hand smoothly upward by 0.6 shoulder-widths across clip
    dy = np.linspace(0.0, -0.25, 30, dtype=np.float32)
    kp_norm[:, 9, 1] += dy
    kp_norm[:, LEFT_HAND_INDICES, 1] += dy[:, None]
    # Staggered leading dropouts: thumb tips drop on frames 0..15 while wrist is valid from frame 0
    sc[:15, LEFT_HAND_INDICES[1:5]] = 0.1
    sc[:8, LEFT_HAND_INDICES[5:13]] = 0.1
    sc[22:, LEFT_HAND_INDICES[13:]] = 0.1

    clip, _ = mogloss_npz_to_canonical(kp_norm, sc, fps=15.0, smooth=False)
    ok, reason = clip_passes_quality_filter(clip)
    assert ok, reason
    lh = clip.xy[:, 13:34]
    gap = float(np.linalg.norm(lh[:, 0] - clip.xy[:, 9], axis=-1).max())
    assert gap < 1e-4
    for b in (1, 5, 9, 13, 17):
        for k in range(3):
            fseg = float(np.linalg.norm(lh[:, b + k + 1] - lh[:, b + k], axis=-1).max())
            assert fseg < 0.25, f"Spiderweb finger stretch detected: {fseg}"


def test_swapped_offhand_snapped_to_opposite_wrist_repaired() -> None:
    """Regression test: off-hand hallucinated onto opposite signing wrist is rejected and anchored to own wrist."""
    kp_norm, sc = _make_synthetic_isotropic_kp133(t_len=24, width=1280.0, height=720.0)
    # Copy left hand coords onto right hand (simulating RTMPose hallucinating missing right hand on left wrist!)
    kp_norm[:, RIGHT_HAND_INDICES] = kp_norm[:, LEFT_HAND_INDICES]
    sc[:, RIGHT_HAND_INDICES] = 0.90

    clip, _ = mogloss_npz_to_canonical(kp_norm, sc, fps=15.0, smooth=False)
    ok, reason = clip_passes_quality_filter(clip)
    assert ok, reason
    rw = clip.xy[:, 10]
    rh0 = clip.xy[:, 34]
    assert float(np.linalg.norm(rh0 - rw, axis=-1).max()) < 1e-4
