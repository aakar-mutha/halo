"""Unit tests for the factored 6-part FSQ motion tokenizer, baselines, and Ceiling Test B gates."""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import torch

from asl_puppet.data.pose_schema import CANONICAL_TOTAL_POINTS, IDX_LWRIST, IDX_NOSE, IDX_RWRIST, SLICE_FACE, SLICE_LHAND, SLICE_RHAND
from asl_puppet.tokenizer.fsq_tokenizer import (
    PART_NAMES,
    FSQConfig,
    FactoredASLTokenizer,
    FiniteScalarQuantizer,
    build_gate_table_payload,
    check_ceiling_b_gates,
    compute_trivial_baselines,
    evaluate_roundtrip_metrics,
    merge_canonical_parts,
    split_canonical_parts,
)
from asl_puppet.tokenizer.train_fsq import judge_gate_table_file, split_grouped_by_session_and_sentence


def _make_canonical_batch(b: int = 2, t: int = 31) -> torch.Tensor:
    """Create a realistic [B, T, 123, 2] canonical tensor where hand wrists match body wrists and nose matches."""
    rng = np.random.default_rng(7)
    xy = rng.normal(0.0, 0.25, size=(b, t, CANONICAL_TOTAL_POINTS, 2)).astype(np.float32)
    xy[:, :, SLICE_LHAND.start, :] = xy[:, :, IDX_LWRIST, :]
    xy[:, :, SLICE_RHAND.start, :] = xy[:, :, IDX_RWRIST, :]
    xy[:, :, SLICE_FACE.start + 30, :] = xy[:, :, IDX_NOSE, :]
    return torch.from_numpy(xy)


def test_split_and_merge_canonical_parts_exact_roundtrip():
    xy = _make_canonical_batch(2, 18)
    parts = split_canonical_parts(xy)
    assert parts["torso"].shape == (2, 18, 18)
    assert parts["larm"].shape == (2, 18, 4)
    assert parts["rarm"].shape == (2, 18, 4)
    assert parts["lhand"].shape == (2, 18, 40)
    assert parts["rhand"].shape == (2, 18, 40)
    assert parts["face"].shape == (2, 18, 136)

    merged = merge_canonical_parts(parts)
    torch.testing.assert_close(merged, xy, atol=1e-5, rtol=1e-5)


def test_fsq_index_roundtrip_and_gradients():
    fsq = FiniteScalarQuantizer((8, 6, 6))
    z = torch.randn(4, 10, 3, requires_grad=True)
    z_q, idx = fsq(z)
    assert idx.shape == (4, 10)
    assert idx.min() >= 0 and idx.max() < 8 * 6 * 6

    z_q_from_idx = fsq.indices_to_codes(idx)
    torch.testing.assert_close(z_q_from_idx, z_q.detach(), atol=1e-5, rtol=1e-5)

    loss = (z_q**2).mean()
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_factored_tokenizer_forward_backward_compact_ascii_and_baselines(tmp_path: Path):
    cfg = FSQConfig(
        stride=3,
        hidden_dim=32,
        torso_levels=(4, 4),
        larm_levels=(4, 4),
        rarm_levels=(4, 4),
        lhand_levels=(4, 4),
        rhand_levels=(4, 4),
        face_levels=(4, 4),
    )
    model = FactoredASLTokenizer(cfg)

    # Non-multiple of stride (31 % 3 == 1) verifies padding & trimming
    xy = _make_canonical_batch(2, 31)
    model.fit_norm_stats([xy[0].numpy(), xy[1].numpy()])
    # Verify uniform scalar std on non-face parts (prevents inflating static torso/elbow channels)
    for part in ("torso", "larm", "rarm", "lhand", "rhand"):
        std = model.parts[part].in_std
        assert torch.allclose(std, std[0].expand_as(std))

    recon_xy, tgt_parts, rec_parts, indices = model(xy)
    assert recon_xy.shape == xy.shape
    for name in PART_NAMES:
        assert indices[name].shape == (2, 11)  # ceil(31 / 3)

    mask = torch.ones((2, 31), dtype=torch.bool)
    mask[1, 22:] = False
    loss, logs = model.compute_loss(tgt_parts, rec_parts, mask=mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert logs["total_loss"] > 0

    # Single-clip encode -> compact Tekken-aligned ASCII -> parse -> decode
    clip_np = xy[0].numpy()
    codes = model.encode_clip(clip_np)
    ascii_str = model.codes_to_text(codes)
    assert ascii_str.startswith("<motion> ") and ascii_str.endswith(" </motion>")
    # Each step is strictly 11 ASCII chars
    tokens = ascii_str.removeprefix("<motion> ").removesuffix(" </motion>").split()
    assert len(tokens) == 11 and all(len(tok) == 11 for tok in tokens)

    parsed, stats = model.text_to_codes(ascii_str)
    assert stats["has_tags"] == 1.0
    assert stats["valid_tuple_frac"] == 1.0
    assert stats["in_range_frac"] == 1.0
    for name in PART_NAMES:
        np.testing.assert_array_equal(parsed[name], codes[name])

    decoded = model.decode_clip(parsed, target_len=len(clip_np))
    assert decoded.shape == clip_np.shape

    # Malformed string degrades gracefully and reports low validity & out-of-range
    # 'a0a0a0a0a0a' = all 0s (in range); 'Z9Z9Z9Z9Z9Z' = all max (out of range for 16-code test cfg)
    _, bad_stats = model.text_to_codes("<motion> a0a0a0a0a0a GARBAGE Z9Z9Z9Z9Z9Z </motion>")
    assert bad_stats["num_steps"] == 2.0
    assert bad_stats["valid_tuple_frac"] < 0.7
    assert bad_stats["in_range_frac"] == 0.5

    # Ceiling Test B metrics (including head-motion), trivial baselines, gate table JSON, and file-based judge
    metrics = evaluate_roundtrip_metrics([clip_np], [decoded], [parsed], cfg)
    for k in (
        "wrist_mpjpe",
        "lwrist_mpjpe",
        "rwrist_mpjpe",
        "wrist_path_ratio",
        "wrist_traj_corr",
        "head_mpjpe",
        "head_path_ratio",
        "head_traj_corr",
        "nmm_head_yaw_corr",
        "nmm_head_roll_corr",
        "headshake_energy_ratio",
        "torso_mpjpe",
        "lhand_local_mpjpe",
        "rhand_local_mpjpe",
        "face_local_mpjpe",
        "palm_facing_acc",
        "larm_codebook_util",
        "rarm_codebook_util",
    ):
        assert k in metrics and np.isfinite(metrics[k])

    baselines = compute_trivial_baselines([clip_np], stride=3)
    assert baselines["per_clip_static"]["wrist_mpjpe"] > 0
    assert baselines["per_clip_static"]["head_mpjpe"] > 0
    assert baselines["keep_every_3rd_frame"]["wrist_mpjpe"] < baselines["per_clip_static"]["wrist_mpjpe"]
    gates = check_ceiling_b_gates(metrics, baselines)
    for gk in ("wrist_mpjpe", "head_mpjpe", "head_path_ratio", "head_traj_corr", "nmm_head_yaw_corr", "nmm_head_roll_corr"):
        assert gk in gates["checks"]

    payload = build_gate_table_payload(
        metrics=metrics,
        baselines=baselines,
        gates=gates,
        run_meta={"best_epoch": 1, "train_clips": 1, "val_clips": 1, "is_val_prototype": True},
    )
    assert payload["schema"] == "asl_puppet.ceiling_b_gate_table.v1"
    assert all("keep_every_3rd_frame" in row for row in payload["comparison_table"])
    row_names = {row["metric"] for row in payload["comparison_table"]}
    assert {"wrist_mpjpe", "head_mpjpe", "head_path_ratio", "head_traj_corr", "nmm_head_roll_corr"}.issubset(row_names)

    gate_file = tmp_path / "ceiling_b_gate_table.json"
    gate_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    verdict = judge_gate_table_file(gate_file)
    assert verdict is gates["all_numeric_gates_passed"]


def test_session_and_sentence_split_prevents_leakage():
    clips = [
        {"clip_id": "c1", "video_id": "v1", "english": "Hello world."},
        {"clip_id": "c2", "video_id": "v1", "english": "Second line in v1."},
        {"clip_id": "c3", "video_id": "v2", "english": "Hello world."},  # duplicate sentence in v2
        {"clip_id": "c4", "video_id": "v3", "english": "Independent sentence three."},
        {"clip_id": "c5", "video_id": "v4", "english": "Independent sentence four."},
        {"clip_id": "c6", "video_id": "v5", "english": "Independent sentence five."},
    ]
    tr, va = split_grouped_by_session_and_sentence(clips, val_frac=0.3, seed=0)
    tr_vids = {c["video_id"] for c in tr}
    va_vids = {c["video_id"] for c in va}
    tr_sents = {c["english"].lower() for c in tr}
    va_sents = {c["english"].lower() for c in va}
    assert tr_vids.isdisjoint(va_vids)
    assert tr_sents.isdisjoint(va_sents)
