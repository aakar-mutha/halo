"""Unit tests for Gate 1: DTW/NMM metrics, RetrievalFloor, ASL-Citizen recognizer, R-Precision, Nebius parser, and GRPO reward."""

from __future__ import annotations

import numpy as np
import torch
import yaml
from pathlib import Path

from asl_puppet.data.annotate_gloss_nebius import parse_gloss_response, reconcile_nmm_with_video
from asl_puppet.data.build_halo_datasets import (
    ASL_SYSTEM_PROMPT,
    format_asl_conversation,
    normalize_english,
    parse_structured_output,
    score_grpo_completion,
)
from asl_puppet.data.pose_schema import CANONICAL_TOTAL_POINTS, IDX_LWRIST, IDX_NOSE, IDX_RWRIST, SLICE_FACE, SLICE_LHAND, SLICE_RHAND
from asl_puppet.eval.metrics import banded_dtw_path, compute_clip_pose_metrics, paired_bootstrap_test
from asl_puppet.eval.r_precision import TextMotionDualEncoder, compute_r_precision, hash_encode_text
from asl_puppet.eval.retrieval_baseline import RetrievalFloor
from asl_puppet.eval.sign_recognizer import ASLCitizenSignRecognizer, spot_glosses_in_clip
from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer


def _make_clip(t: int = 30, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xy = rng.normal(0.0, 0.2, size=(t, CANONICAL_TOTAL_POINTS, 2)).astype(np.float32)
    xy[:, SLICE_LHAND.start] = xy[:, IDX_LWRIST]
    xy[:, SLICE_RHAND.start] = xy[:, IDX_RWRIST]
    xy[:, SLICE_FACE.start + 30] = xy[:, IDX_NOSE]
    return xy


def test_dtw_metrics_zero_error_on_identical_and_bootstrap():
    clip = _make_clip(24, seed=1)
    m_same = compute_clip_pose_metrics(clip, clip, fps=15.0, nmm_hint="neutral")
    assert m_same["body_dtw_mpjpe"] < 1e-5
    assert m_same["wrist_dtw_mpjpe"] < 1e-5
    assert abs(m_same["wrist_path_ratio"] - 1.0) < 1e-4
    assert m_same["lhand_local_dtw_mpjpe"] < 1e-5
    assert m_same["rhand_local_dtw_mpjpe"] < 1e-5
    assert m_same["palm_facing_dtw_acc"] == 1.0
    assert m_same["duration_ratio"] == 1.0
    assert m_same["nmm_match"] == 1.0

    # Compound & wh-q / topic NMM scoring (wh-q uses brow_furrow, compound scores both tags)
    for tag in ("wh-q", "wh-q+neg", "yn-q+neg", "topic:brow-raise"):
        mt = compute_clip_pose_metrics(clip, clip, fps=15.0, nmm_hint=tag)
        assert "pred_brow_furrow_delta" in mt and 0.0 <= mt["nmm_match"] <= 1.0

    # Time-warped version (2x slower) still aligns with near-zero DTW error
    warped = np.repeat(clip, 2, axis=0)
    m_warp = compute_clip_pose_metrics(warped, clip, fps=15.0)
    assert m_warp["body_dtw_mpjpe"] < 1e-4

    # Paired bootstrap detects clear improvement
    res = paired_bootstrap_test([0.2, 0.3, 0.25, 0.28, 0.22], [0.7, 0.8, 0.75, 0.78, 0.72], higher_is_better=True)
    assert res["improvement"] > 0.4
    assert res["p_value"] < 0.01


def test_retrieval_floor_finds_closest_sentence():
    train = [
        {"clip_id": "c1", "english": "How do you bake sourdough bread?", "xy": _make_clip(15, 1)},
        {"clip_id": "c2", "english": "Do not cut the wire before unplugging.", "xy": _make_clip(15, 2)},
        {"clip_id": "c3", "english": "Where did you put the car keys?", "xy": _make_clip(15, 3)},
    ]
    floor = RetrievalFloor().fit(train)
    hit, sim = floor.retrieve("Where are my car keys?")
    assert hit["clip_id"] == "c3"
    assert sim > 0.2


def test_asl_citizen_recognizer_and_sliding_window_spotting():
    vocab = ["HELLO", "THANK-YOU", "NOT", "WHERE", "BREAD"]
    model = ASLCitizenSignRecognizer(num_classes=len(vocab), hidden_dim=32)
    xy = torch.from_numpy(_make_clip(24, 5)).unsqueeze(0)
    mask = torch.ones((1, 24), dtype=torch.bool)
    logits = model(xy, mask)
    assert logits.shape == (1, len(vocab))

    spot = spot_glosses_in_clip(model, vocab, _make_clip(40, 6), ["HELLO", "UNKNOWN_SIGN", "NOT"], window=16, hop=8, top_k=3)
    assert spot["covered_glosses"] == 2.0
    assert 0.0 <= spot["spot_topk_recall"] <= 1.0
    assert 0.0 <= spot["mean_target_prob"] <= 1.0


def test_r_precision_dual_encoder_and_eval():
    model = TextMotionDualEncoder(embed_dim=32, hidden_dim=32, vocab_buckets=256)
    texts = [f"Sentence number {i} about ASL?" for i in range(8)]
    clips = [_make_clip(20, i) for i in range(8)]

    ids, tmask = zip(*(hash_encode_text(t, vocab_buckets=256) for t in texts), strict=True)
    xy_b = torch.from_numpy(np.stack(clips, axis=0))
    xy_m = torch.ones((8, 20), dtype=torch.bool)
    loss = model.contrastive_loss(xy_b, xy_m, torch.from_numpy(np.stack(ids)), torch.from_numpy(np.stack(tmask)))
    loss.backward()
    assert torch.isfinite(loss)

    res = compute_r_precision(model, texts, clips, batch_size=4)
    assert 0.0 <= res["r_precision_top1"] <= 1.0
    assert res["r_precision_top3"] >= res["r_precision_top1"]


def test_nebius_parser_and_grpo_reward_prefers_valid_matching_motion():
    gloss, nmm = parse_gloss_response('```json\n{"gloss": "YOU UNDERSTAND SIGN", "nmm": "yn-q:brow-raise"}\n```')
    assert gloss == "YOU UNDERSTAND SIGN"
    assert nmm == "yn-q:brow-raise"

    reconciled = reconcile_nmm_with_video("neutral", headshake_score=0.45, brow_raise_delta=0.05, text_hint="neg")
    assert "neg:headshake" in reconciled

    # Check Halo conversation schema pins system prompt & normalizes English cleanly
    msgs = format_asl_conversation("Don't go!", "NOT GO", "neg:headshake", "<motion> a0a0a0a0a0a </motion>")
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == ASL_SYSTEM_PROMPT
    assert normalize_english("  Don't   Go!! ") == "don't go"
    assert parse_structured_output(msgs[2]["content"])["gloss"] == "NOT GO"

    # GRPO reward scores valid reconstructed motion higher than garbage completion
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
    tok = FactoredASLTokenizer(cfg).eval()
    ref_xy = _make_clip(24, seed=9)
    codes = tok.encode_clip(ref_xy)
    good_completion = f"<gloss> BREAD BAKE </gloss>\n<nmm> neutral </nmm>\n{tok.codes_to_text(codes)}"
    bad_completion = "Sure! Here is how you sign it in English."

    r_good, d_good = score_grpo_completion(good_completion, ref_xy=ref_xy, ref_nmm_hint="neutral", tokenizer=tok)
    r_bad, _ = score_grpo_completion(bad_completion, ref_xy=ref_xy, ref_nmm_hint="neutral", tokenizer=tok)
    assert r_good > r_bad + 0.15
    assert "wrist_score" in d_good and "path_score" in d_good and d_good["has_semantic_judge"] == 0.0

    # Semantic judge boost and strict require_semantic_judge guard
    r_sem, d_sem = score_grpo_completion(
        good_completion,
        ref_xy=ref_xy,
        ref_nmm_hint="neutral",
        tokenizer=tok,
        r_precision_cosine=0.95,
        asl_citizen_spot_recall=0.9,
        require_semantic_judge=True,
    )
    assert d_sem["has_semantic_judge"] == 1.0 and r_sem > r_bad + 0.20


def test_halo_ft_mistral_yaml_configs_parse_cleanly():
    root = Path(__file__).resolve().parents[1] / "configs"
    sft = yaml.safe_load((root / "sft_ministral3_8b_asl.yaml").read_text(encoding="utf-8"))
    grpo = yaml.safe_load((root / "offline_grpo_ministral3_8b_asl.yaml").read_text(encoding="utf-8"))

    assert sft["model_name_or_path"] == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert sft["assistant_message_template"] == "[/INST]"
    assert sft["use_liger_kernel"] is False
    assert "warmup_ratio" not in sft

    assert grpo["loss_type"] == "dapo"
    assert grpo["advantage_method"] == "quantile_norm"
    assert grpo["kl_beta"] > 0
