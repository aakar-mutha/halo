"""Unit tests for Gate-0 ASL canonical pose schema, NMM signals, and zip-streaming clip discovery."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from asl_puppet.data.extract_poses import (
    ClipSpec,
    canonical_clip_to_parquet_row,
    discover_clips,
    infer_linguistic_nmm_hint,
)
from asl_puppet.data.pose_schema import (
    CANONICAL_FOREARM,
    CANONICAL_TOTAL_POINTS,
    CANONICAL_UPPER_ARM,
    IDX_LELBOW,
    IDX_LSHOULDER,
    IDX_LWRIST,
    IDX_RELBOW,
    IDX_RSHOULDER,
    IDX_RWRIST,
    canonicalize_wholebody_clip,
    clip_to_viewer_dict,
    compute_palm_facing,
    interpolate_low_confidence,
    one_euro_smooth,
)


def _make_synthetic_wholebody(t_len: int = 30, *, brow_raise_delta: float = 0.0, headshake: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean synthetic COCO-WholeBody [T, 133, 2] and [T, 133] in pixel space (640x480)."""
    kps = np.zeros((t_len, 133, 2), dtype=np.float32)
    scs = np.full((t_len, 133), 0.95, dtype=np.float32)

    cx, cy, sw = 320.0, 240.0, 140.0  # center, shoulder width in pixels
    for t in range(t_len):
        u = t / max(t_len - 1, 1)
        yaw = 12.0 * np.sin(u * np.pi * 6.0) if headshake else 0.0
        # Upper body (0..12)
        kps[t, 0] = [cx + yaw, cy - 75.0]
        kps[t, 1] = [cx + 15.0 + yaw, cy - 85.0]
        kps[t, 2] = [cx - 15.0 + yaw, cy - 85.0]
        kps[t, 3] = [cx + 30.0, cy - 80.0]
        kps[t, 4] = [cx - 30.0, cy - 80.0]
        kps[t, 5] = [cx + sw / 2, cy]  # left shoulder
        kps[t, 6] = [cx - sw / 2, cy]  # right shoulder
        kps[t, 7] = [cx + sw / 2 + 20.0, cy + 95.0]  # left elbow
        kps[t, 8] = [cx - sw / 2 - 20.0, cy + 95.0]  # right elbow
        kps[t, 9] = [cx + 40.0 + 15.0 * np.sin(u * np.pi), cy + 25.0]  # left wrist
        kps[t, 10] = [cx - 40.0 - 15.0 * np.cos(u * np.pi), cy + 25.0]  # right wrist
        kps[t, 11] = [cx + 50.0, cy + 160.0]
        kps[t, 12] = [cx - 50.0, cy + 160.0]

        # Face (23..90 = 68 pts)
        fc = 23
        for i in range(17):
            a = np.pi - (i / 16.0) * np.pi
            kps[t, fc + i] = [cx + yaw - np.cos(a) * 35.0, cy - 75.0 + np.sin(a) * 42.0]
        # Brows (17..21 right, 22..26 left)
        for i in range(5):
            kps[t, fc + 17 + i] = [cx + yaw - 24.0 + i * 4.5, cy - 95.0 - brow_raise_delta * np.sin(u * np.pi)]
            kps[t, fc + 22 + i] = [cx + yaw + 6.0 + i * 4.5, cy - 95.0 - brow_raise_delta * np.sin(u * np.pi)]
        # Nose (27..35), tip at 30
        for i in range(9):
            kps[t, fc + 27 + i] = [cx + yaw, cy - 86.0 + i * 2.5]
        # Eyes (36..41 right, 42..47 left)
        for i in range(6):
            a = (i / 6.0) * 2 * np.pi
            kps[t, fc + 36 + i] = [cx - 14.0 + np.cos(a) * 6.0, cy - 85.0 + np.sin(a) * 3.0]
            kps[t, fc + 42 + i] = [cx + 14.0 + np.cos(a) * 6.0, cy - 85.0 + np.sin(a) * 3.0]
        # Mouth (48..67)
        for i in range(20):
            a = (i / 20.0) * 2 * np.pi
            kps[t, fc + 48 + i] = [cx + yaw + np.cos(a) * 12.0, cy - 55.0 + np.sin(a) * 5.0]

        # Hands: 91..111 left hand, 112..132 right hand
        for offset, wrist_idx, sign in ((91, 9, +1.0), (112, 10, -1.0)):
            w = kps[t, wrist_idx]
            kps[t, offset + 0] = w
            for f in range(5):
                for seg in range(4):
                    idx = offset + 1 + f * 4 + seg
                    kps[t, idx] = [w[0] + sign * (12.0 - f * 6.0), w[1] - 18.0 - seg * 8.0]

    return kps, scs


def test_interpolate_low_confidence_fills_short_gaps():
    xy = np.zeros((16, 2, 2), dtype=np.float32)
    xy[:, 0, 0] = np.arange(16, dtype=np.float32)
    xy[:, 1, 0] = 5.0
    conf = np.ones((16, 2), dtype=np.float32)
    # Short gap (2 frames <= max_gap=4) on joint 0 -> linearly interpolated with nonzero conf
    xy[4:6, 0] = 0.0
    conf[4:6, 0] = 0.05
    # Long gap (6 frames > max_gap=4) on joint 1 -> held at last valid value (no 0,0 spike!) with conf=0.0
    xy[5:11, 1] = 0.0
    conf[5:11, 1] = 0.02

    out_xy, out_conf = interpolate_low_confidence(xy, conf, conf_thresh=0.3, max_gap=4)
    np.testing.assert_allclose(out_xy[4, 0, 0], 4.0, atol=1e-4)
    np.testing.assert_allclose(out_xy[5, 0, 0], 5.0, atol=1e-4)
    assert out_conf[4, 0] > 0.3 and out_conf[5, 0] > 0.3
    np.testing.assert_allclose(out_xy[5:11, 1, 0], 5.0, atol=1e-4)
    np.testing.assert_allclose(out_conf[5:11, 1], 0.0, atol=1e-6)


def test_one_euro_reduces_jitter():
    rng = np.random.default_rng(42)
    clean = np.linspace(0.0, 1.0, 40, dtype=np.float32)[:, None, None]
    noisy = clean + rng.normal(0.0, 0.03, size=clean.shape).astype(np.float32)
    smoothed = one_euro_smooth(noisy, fps=15.0)
    raw_err = np.abs(noisy - clean).mean()
    smooth_err = np.abs(smoothed - clean).mean()
    assert smooth_err < raw_err


def test_canonicalize_enforces_fixed_bones_and_detects_nmms():
    kps_neutral, scs = _make_synthetic_wholebody(30, brow_raise_delta=0.0, headshake=False)
    kps_ynq, _ = _make_synthetic_wholebody(30, brow_raise_delta=12.0, headshake=False)
    kps_neg, _ = _make_synthetic_wholebody(30, brow_raise_delta=0.0, headshake=True)

    c_neutral = canonicalize_wholebody_clip(kps_neutral, scs, fps=15.0, enforce_bone_lengths=True)
    c_ynq = canonicalize_wholebody_clip(kps_ynq, scs, fps=15.0, enforce_bone_lengths=True)
    c_neg = canonicalize_wholebody_clip(kps_neg, scs, fps=15.0, enforce_bone_lengths=True)

    assert c_neutral.xy.shape == (30, CANONICAL_TOTAL_POINTS, 2)
    assert c_neutral.palm_facing.shape == (30, 2)

    # Check fixed arm bone lengths hold across every frame
    l_upper = np.linalg.norm(c_neutral.xy[:, IDX_LELBOW] - c_neutral.xy[:, IDX_LSHOULDER], axis=-1)
    l_fore = np.linalg.norm(c_neutral.xy[:, IDX_LWRIST] - c_neutral.xy[:, IDX_LELBOW], axis=-1)
    r_upper = np.linalg.norm(c_neutral.xy[:, IDX_RELBOW] - c_neutral.xy[:, IDX_RSHOULDER], axis=-1)
    r_fore = np.linalg.norm(c_neutral.xy[:, IDX_RWRIST] - c_neutral.xy[:, IDX_RELBOW], axis=-1)
    np.testing.assert_allclose(l_upper, CANONICAL_UPPER_ARM, atol=1e-4)
    np.testing.assert_allclose(r_upper, CANONICAL_UPPER_ARM, atol=1e-4)
    np.testing.assert_allclose(l_fore, CANONICAL_FOREARM, atol=1e-4)
    np.testing.assert_allclose(r_fore, CANONICAL_FOREARM, atol=1e-4)

    # Default mode (enforce_bone_lengths=False) preserves foreshortened 2D arm lengths
    c_default = canonicalize_wholebody_clip(kps_neutral, scs, fps=15.0)
    default_fore = np.linalg.norm(c_default.xy[:, IDX_LWRIST] - c_default.xy[:, IDX_LELBOW], axis=-1)
    assert not np.allclose(default_fore, CANONICAL_FOREARM, atol=1e-2)

    # NMM discrimination: brow raise fires on YN-Q, headshake fires on Negation
    assert c_ynq.stats["brow_raise_delta_p95"] > c_neutral.stats["brow_raise_delta_p95"] + 0.15
    assert c_neg.stats["headshake_score"] > c_neutral.stats["headshake_score"] + 0.5

    # Viewer JSON & Parquet row serialization
    vdict = clip_to_viewer_dict(c_ynq, clip_id="test_1", english="Did you see it?", nmm_tag="yn-q")
    encoded = json.dumps(vdict)
    assert len(encoded) > 100
    row = canonical_clip_to_parquet_row(ClipSpec("test_1", "a.mp4", "how2sign", "val", "Did you see it?"), c_ynq)
    assert row["xy_shape"] == [30, CANONICAL_TOTAL_POINTS, 2]
    assert row["nmm_text_hint"] == "yn-q"


def test_palm_facing_flips_sign_when_hand_mirrors():
    hand = np.zeros((1, 21, 2), dtype=np.float32)
    hand[0, 0] = [0.0, 0.0]  # wrist
    hand[0, 5] = [0.1, -0.2]  # index MCP
    hand[0, 17] = [-0.1, -0.2]  # pinky MCP
    flipped = hand.copy()
    flipped[:, :, 0] *= -1.0

    pf_a = compute_palm_facing(hand, hand)
    pf_b = compute_palm_facing(flipped, flipped)
    assert pf_a[0, 0] * pf_b[0, 0] < 0
    assert pf_a[0, 1] * pf_b[0, 1] < 0


def test_discover_clips_from_zip_and_nmm_filter(tmp_path: Path):
    zpath = tmp_path / "val.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("clips/clip_a.mp4", b"fake")
        zf.writestr("clips/clip_b.mp4", b"fake")
        zf.writestr("clips/clip_c.mp4", b"fake")

    csv_path = tmp_path / "how2sign_realigned_val.csv"
    csv_path.write_text(
        "VIDEO_ID\tSENTENCE_NAME\tSENTENCE\n"
        "v1\tclip_a\tToday we bake sourdough bread.\n"
        "v1\tclip_b\tWhere did you put the keys?\n"
        "v2\tclip_c\tI do not want to go.\n",
        encoding="utf-8",
    )

    all_clips = discover_clips(
        video_dir=None, zip_path=zpath, dataset="how2sign", split="val", csv_path=csv_path, max_clips=None
    )
    assert [c.clip_id for c in all_clips] == ["clip_a", "clip_b", "clip_c"]
    assert all_clips[0].video_id == "v1" and all_clips[0].signer_id == ""

    sharded = discover_clips(
        video_dir=None, zip_path=zpath, dataset="how2sign", split="val", csv_path=csv_path, max_clips=None, clip_start=1, clip_end=3
    )
    assert [c.clip_id for c in sharded] == ["clip_b", "clip_c"]

    nmm_clips = discover_clips(
        video_dir=None,
        zip_path=zpath,
        dataset="how2sign",
        split="val",
        csv_path=csv_path,
        max_clips=None,
        filter_nmm_slice=True,
    )
    assert [c.clip_id for c in nmm_clips] == ["clip_b", "clip_c"]
    assert infer_linguistic_nmm_hint("Where did you put the keys?") == "wh-q"
    assert infer_linguistic_nmm_hint("Did you see that?") == "yn-q"
    assert infer_linguistic_nmm_hint("I don't know where?") == "wh-q+neg"
