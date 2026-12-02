"""Unit tests for the factored per-part FSQ motion tokenizer and Ceiling Test B metrics."""

from __future__ import annotations

import numpy as np
import torch

from asl_puppet.data.pose_schema import CANONICAL_TOTAL_POINTS, IDX_LWRIST, IDX_NOSE, IDX_RWRIST, SLICE_FACE, SLICE_LHAND, SLICE_RHAND
from asl_puppet.tokenizer.fsq_tokenizer import (
    PART_NAMES,
    FSQConfig,
    FactoredASLTokenizer,
    FiniteScalarQuantizer,
    evaluate_roundtrip_metrics,
    merge_canonical_parts,
    split_canonical_parts,
)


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
    assert parts["body"].shape == (2, 18, 26)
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

    loss = (z_q ** 2).mean()
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_factored_tokenizer_forward_backward_and_ascii_roundtrip():
    cfg = FSQConfig(stride=3, hidden_dim=32, body_levels=(4, 4), lhand_levels=(4, 4), rhand_levels=(4, 4), face_levels=(4, 4))
    model = FactoredASLTokenizer(cfg)

    # Non-multiple of stride (31 % 3 == 1) verifies padding & trimming
    xy = _make_canonical_batch(2, 31)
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

    # Single-clip encode -> ASCII -> parse -> decode
    clip_np = xy[0].numpy()
    codes = model.encode_clip(clip_np)
    ascii_str = model.codes_to_text(codes)
    assert ascii_str.startswith("<motion> ") and ascii_str.endswith(" </motion>")

    parsed, stats = model.text_to_codes(ascii_str)
    assert stats["has_tags"] == 1.0
    assert stats["valid_tuple_frac"] == 1.0
    assert stats["in_range_frac"] == 1.0
    for name in PART_NAMES:
        np.testing.assert_array_equal(parsed[name], codes[name])

    decoded = model.decode_clip(parsed, target_len=len(clip_np))
    assert decoded.shape == clip_np.shape

    # Malformed string degrades gracefully and reports low validity
    _, bad_stats = model.text_to_codes("<motion> B001 L002 R003 F004 | GARBAGE | B999 L000 R000 F000 </motion>")
    assert bad_stats["num_steps"] == 2.0
    assert bad_stats["valid_tuple_frac"] < 0.7
    assert bad_stats["in_range_frac"] == 0.5

    # Ceiling Test B metrics run cleanly
    metrics = evaluate_roundtrip_metrics([clip_np], [decoded], [parsed], cfg)
    for k in ("body_mpjpe", "lhand_local_mpjpe", "rhand_local_mpjpe", "face_local_mpjpe", "palm_facing_acc", "lhand_codebook_util"):
        assert k in metrics and np.isfinite(metrics[k])
