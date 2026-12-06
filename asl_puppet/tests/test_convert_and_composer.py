"""Unit tests for ASL-Citizen MediaPipe converter, phonological analyzer, and SignComposer engine."""

from __future__ import annotations

import struct

import numpy as np

from asl_puppet.data.convert_asl_citizen import (
    convert_pose_file_bytes,
    extract_phonological_plan,
    fingerspelling_json_to_local_hand,
)
from asl_puppet.data.pose_schema import SLICE_FACE, _headshake_score, extract_facial_nmm
from asl_puppet.synthesis.sign_composer import SignComposerEngine, parse_asl_program
from asl_puppet.data.generate_asl_programs_nebius import canonicalize_program_xml


def _make_synthetic_pose_bytes(n_frames: int = 30, fps: float = 30.0) -> bytes:
    """Build a minimal valid pose-format v0.2 binary with 543 MediaPipe Holistic points."""
    buf = bytearray()
    buf += struct.pack("<f", 0.2)
    buf += struct.pack("<HHH", 640, 480, 0)
    comps = [
        ("POSE_LANDMARKS", 33),
        ("FACE_LANDMARKS", 468),
        ("LEFT_HAND_LANDMARKS", 21),
        ("RIGHT_HAND_LANDMARKS", 21),
    ]
    buf += struct.pack("<H", len(comps))
    for name, n_pts in comps:
        nb = name.encode("utf-8")
        fb = b"XYZC"
        buf += struct.pack("<H", len(nb)) + nb
        buf += struct.pack("<H", len(fb)) + fb
        buf += struct.pack("<HHH", n_pts, 0, 0)
        for i in range(n_pts):
            pb = f"P{i}".encode("utf-8")
            buf += struct.pack("<H", len(pb)) + pb

    total_pts = sum(n for _, n in comps)
    buf += struct.pack("<fIH", fps, n_frames, 1)

    xyz = np.zeros((n_frames, 1, total_pts, 3), dtype=np.float32)
    conf = np.ones((n_frames, 1, total_pts), dtype=np.float32)
    # Set shoulders, eyes, nose, elbows, wrists in clean 640x480 image coords
    xyz[:, 0, 0, :2] = [320.0, 180.0]   # nose
    xyz[:, 0, 2, :2] = [345.0, 160.0]   # leye
    xyz[:, 0, 5, :2] = [295.0, 160.0]   # reye
    xyz[:, 0, 11, :2] = [420.0, 320.0]  # lshoulder
    xyz[:, 0, 12, :2] = [220.0, 320.0]  # rshoulder
    xyz[:, 0, 13, :2] = [450.0, 420.0]  # lelbow
    xyz[:, 0, 14, :2] = [190.0, 420.0]  # relbow
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    xyz[:, 0, 15, 0] = 430.0
    xyz[:, 0, 15, 1] = 450.0
    xyz[:, 0, 16, 0] = 240.0 + 40.0 * np.sin(2.0 * np.pi * t)
    xyz[:, 0, 16, 1] = 220.0 - 30.0 * np.cos(2.0 * np.pi * t)

    # Populate face around nose
    xyz[:, 0, 33 : 33 + 468, 0] = 320.0
    xyz[:, 0, 33 : 33 + 468, 1] = 180.0
    # Left hand completely missing (1-handed sign!)
    conf[:, 0, 33 + 468 : 33 + 468 + 21] = 0.0
    # Right hand present & moving at right wrist
    rh_off = 33 + 468 + 21
    for j in range(21):
        xyz[:, 0, rh_off + j, 0] = xyz[:, 0, 16, 0] + (j % 5) * 4.0
        xyz[:, 0, rh_off + j, 1] = xyz[:, 0, 16, 1] - (j // 4) * 10.0

    buf += xyz.astype("<f4").tobytes()
    buf += conf.astype("<f4").tobytes()
    return bytes(buf)


def test_convert_pose_and_missing_hand_hygiene() -> None:
    raw = _make_synthetic_pose_bytes(n_frames=30, fps=30.0)
    clip = convert_pose_file_bytes(raw, target_fps=15.0, trim_rest=False)
    assert clip.xy.shape == (15, 123, 2)
    assert np.isfinite(clip.xy).all()
    # Missing left hand must stay anchored near left wrist, NOT jump to (-1.6, -1.6)
    lhand_err = np.linalg.norm(clip.xy[:, 13, :] - clip.xy[:, 9, :], axis=-1).max()
    assert lhand_err < 0.05
    plan = extract_phonological_plan(clip.xy)
    assert "hands:" in plan["plan"] and "hs:" in plan["plan"] and "loc:" in plan["plan"]


def test_fingerspelling_and_sign_composer_nmm() -> None:
    raw = _make_synthetic_pose_bytes(n_frames=30, fps=30.0)
    clip = convert_pose_file_bytes(raw, target_fps=15.0, trim_rest=False)
    # Build synthetic 21-pt hand JSON
    hand_pts = [{"x": 0.5 + (i % 5) * 0.01, "y": 0.5 - (i // 4) * 0.03, "z": 0.0} for i in range(21)]
    proto = fingerspelling_json_to_local_hand(hand_pts)
    assert proto.shape == (21, 2)
    assert abs(float(np.linalg.norm(proto[9])) - 0.24) < 1e-3

    engine = SignComposerEngine(
        sign_bank={"HELLO": [clip.xy], "WORLD": [clip.xy]},
        letter_prototypes={ch: proto for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
    )
    xml, stats = canonicalize_program_xml(
        """<asl_program>
        <nmm_span start="0" end="2" type="neg:headshake" />
        <sign idx="0" gloss="HELLO" type="LEX" space="left" dur="1.0" />
        <sign idx="1" gloss="AAKAR" type="FS" space="right" dur="1.0" />
        </asl_program>""",
        exact_lexicon={"HELLO", "WORLD"},
        norm_to_exact={"HELLO": "HELLO", "WORLD": "WORLD"},
    )
    assert xml is not None and stats["lex_hits"] == 1 and stats["fs_explicit"] == 1
    dirs, spans = parse_asl_program(xml)
    out = engine.compose(dirs, spans)
    assert out["xy"].shape[1:] == (123, 2)
    assert len(out["segments"]) == 2
    assert out["segments"][0]["end_frame"] < out["segments"][1]["start_frame"]
    # Verify negation headshake NMM actually injected non-zero yaw oscillation
    nmm = extract_facial_nmm(out["xy"][:, SLICE_FACE])
    assert _headshake_score(nmm["head_yaw"]) > 0.01
