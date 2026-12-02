"""Build Halo SFT and Offline GRPO datasets for English -> Gloss + NMM + Motion Codes.

Enforces three competition invariants:
  1. Fixed pinned ``ASL_SYSTEM_PROMPT`` (prevents Ministral-3 Hub template from injecting today's date).
  2. Strict normalized-English deduplication across train/val/test (passes Competition Step 3 Contamination check).
  3. Mixes ~20% general-capability text replay into Stage-1 SFT (passes Competition Step 4 General check).
  4. Deterministic multi-term Offline GRPO reward combining syntax, per-part DTW (weighted on local
     handshape), palm-facing accuracy, facial NMM match, and optional R-precision / ASL-Citizen spotting.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from asl_puppet.eval.metrics import compute_clip_pose_metrics
from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
from asl_puppet.tokenizer.train_fsq import load_parquet_clips

# Pinned fixed system prompt — MUST match identically across SFT, Offline GRPO, eval, and D3 serving
ASL_SYSTEM_PROMPT = (
    "You are an American Sign Language (ASL) translation and motion production assistant. "
    "Given an English sentence, translate it into three structured blocks:\n"
    "1. <gloss> ... </gloss> (uppercase ASL gloss in ASL topic-comment grammar)\n"
    "2. <nmm> ... </nmm> (facial/head non-manual markers: neutral, yn-q:brow-raise, wh-q:brow-furrow, neg:headshake)\n"
    "3. <motion> B### L### R### F### | ... </motion> (5 Hz factored pose codes for body, left hand, right hand, and face)."
)

_GLOSS_TAG_RE = re.compile(r"<gloss>(.*?)</gloss>", re.DOTALL | re.IGNORECASE)
_NMM_TAG_RE = re.compile(r"<nmm>(.*?)</nmm>", re.DOTALL | re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def normalize_english(text: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9\s\?']", "", (text or "").lower())).strip()


def format_asl_conversation(
    english: str,
    gloss: str,
    nmm: str,
    motion_text: str,
    *,
    include_assistant: bool = True,
) -> list[dict[str, str]]:
    msgs = [
        {"role": "system", "content": ASL_SYSTEM_PROMPT},
        {"role": "user", "content": f"Translate into ASL gloss, non-manual markers, and puppet motion codes:\n{english}"},
    ]
    if include_assistant:
        assistant = f"<gloss> {gloss.strip()} </gloss>\n<nmm> {nmm.strip()} </nmm>\n{motion_text.strip()}"
        msgs.append({"role": "assistant", "content": assistant})
    return msgs


def parse_structured_output(completion: str) -> dict[str, Any]:
    gm = _GLOSS_TAG_RE.search(completion or "")
    nm = _NMM_TAG_RE.search(completion or "")
    return {
        "has_gloss": gm is not None and bool(gm.group(1).strip()),
        "has_nmm": nm is not None and bool(nm.group(1).strip()),
        "gloss": gm.group(1).strip().upper() if gm else "",
        "nmm": nm.group(1).strip().lower() if nm else "",
    }


def score_grpo_completion(
    completion: str,
    *,
    ref_xy: np.ndarray,
    ref_nmm_hint: str,
    tokenizer: FactoredASLTokenizer,
    fps: float = 15.0,
    r_precision_cosine: float | None = None,
    asl_citizen_spot_recall: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Deterministic multi-term reward in [0, 1] for Halo Offline GRPO (``scripts/training/grpo/offline.py``).

    Heavily weights wrist-local handshape fidelity, palm orientation, and facial NMM consistency so
    RL cannot reward-hack by producing smooth, averaged waving arms.
    """
    parsed_meta = parse_structured_output(completion)
    codes, syn = tokenizer.text_to_codes(completion)

    # 1. Syntax & duration calibration
    fmt_score = 0.25 * (
        float(parsed_meta["has_gloss"])
        + float(parsed_meta["has_nmm"])
        + syn["has_tags"]
        + syn["valid_tuple_frac"] * syn["in_range_frac"]
    )
    if syn["num_steps"] < 2:
        return round(0.10 * fmt_score, 5), {"format_score": fmt_score, "pose_score": 0.0, "hand_score": 0.0, "nmm_score": 0.0}

    pred_xy = tokenizer.decode_clip(codes)
    m = compute_clip_pose_metrics(pred_xy, ref_xy, fps=fps, nmm_hint=ref_nmm_hint)

    # Duration penalty: target ratio near 1.0 (tolerates 0.7x..1.4x)
    dur_err = abs(math.log(max(m["duration_ratio"], 0.1)))
    dur_score = float(np.exp(-1.5 * dur_err))

    # 2. Per-part DTW pose fidelity (handshape separated & up-weighted!)
    body_score = float(np.exp(-3.5 * m["body_dtw_mpjpe"]))
    hand_err = 0.5 * (m["lhand_local_dtw_mpjpe"] + m["rhand_local_dtw_mpjpe"])
    hand_score = float(np.exp(-7.0 * hand_err))
    face_score = float(np.exp(-6.0 * m["face_local_dtw_mpjpe"]))
    palm_score = float(m["palm_facing_dtw_acc"])

    # Penalize both extreme teleporting (jerk_ratio >> 2) and overly averaged mush (jerk_ratio << 0.35)
    jerk_log = abs(math.log(max(m["jerk_ratio"], 0.05)))
    smooth_score = float(np.exp(-0.75 * jerk_log))

    # 3. Facial NMM consistency (tag + measured facial kinematics)
    nmm_score = float(m["nmm_match"])

    # Combine deterministic terms
    reward = (
        0.12 * fmt_score * dur_score
        + 0.18 * body_score
        + 0.28 * hand_score
        + 0.12 * palm_score
        + 0.10 * face_score
        + 0.10 * nmm_score
        + 0.10 * smooth_score
    )

    # Blend in independent neural evaluators when provided (keeps range cleanly in [0, 1])
    if r_precision_cosine is not None:
        r_norm = float(np.clip(0.5 * (r_precision_cosine + 1.0), 0.0, 1.0))
        reward = 0.80 * reward + 0.20 * r_norm
    if asl_citizen_spot_recall is not None:
        reward = 0.85 * reward + 0.15 * float(np.clip(asl_citizen_spot_recall, 0.0, 1.0))

    details = {
        "format_score": fmt_score,
        "dur_score": dur_score,
        "body_score": body_score,
        "hand_score": hand_score,
        "palm_score": palm_score,
        "face_score": face_score,
        "nmm_score": nmm_score,
        "smooth_score": smooth_score,
        "total_reward": float(np.clip(reward, 0.0, 1.0)),
    }
    return round(details["total_reward"], 5), details


import math  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build deduplicated Halo SFT JSONL from pose Parquet + FSQ tokenizer.")
    p.add_argument("--train-parquet", nargs="+", required=True)
    p.add_argument("--eval-parquet", nargs="*", default=None, help="Held-out val/test parquets whose sentences are strictly excluded from train.")
    p.add_argument("--tokenizer-ckpt", type=Path, required=True, help="Path to fsq_tokenizer.pt")
    p.add_argument("--gloss-jsonl", type=Path, default=None, help="Optional Nebius gloss/NMM cache JSONL.")
    p.add_argument("--replay-jsonl", type=Path, default=None, help="Optional general-capability replay JSONL (messages column).")
    p.add_argument("--replay-ratio", type=float, default=0.20, help="Target fraction of general replay rows in SFT train.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.tokenizer_ckpt, map_location=device, weights_only=False)
    tok = FactoredASLTokenizer(FSQConfig.from_dict(ckpt["config"])).to(device).eval()
    tok.load_state_dict(ckpt["state_dict"])

    gloss_map: dict[str, dict[str, str]] = {}
    if args.gloss_jsonl and args.gloss_jsonl.exists():
        for line in args.gloss_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                gloss_map[rec["clip_id"]] = rec

    # Collect held-out normalized sentences to guarantee 0% train/eval contamination (Competition Step 3)
    forbidden: set[str] = set()
    eval_clips = load_parquet_clips(args.eval_parquet) if args.eval_parquet else []
    for c in eval_clips:
        ns = normalize_english(c["english"])
        if ns:
            forbidden.add(ns)

    train_clips = load_parquet_clips(args.train_parquet)
    sft_rows: list[dict[str, Any]] = []
    skipped_overlap = 0
    for c in train_clips:
        ns = normalize_english(c["english"])
        if not ns or ns in forbidden:
            skipped_overlap += 1
            continue
        codes = tok.encode_clip(c["xy"])
        motion_text = tok.codes_to_text(codes)
        g_info = gloss_map.get(c["clip_id"], {})
        gloss = g_info.get("gloss") or c.get("gloss") or c["english"].upper()
        nmm = g_info.get("nmm") or c.get("nmm_tag") or "neutral"
        sft_rows.append(
            {
                "clip_id": c["clip_id"],
                "source": "asl",
                "messages": format_asl_conversation(c["english"], gloss, nmm, motion_text),
            }
        )

    # Mix ~20% general-capability text replay (Competition Step 4 General check)
    replay_added = 0
    if args.replay_jsonl and args.replay_jsonl.exists() and args.replay_ratio > 0:
        replay_pool = [json.loads(l) for l in args.replay_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        target_replay = int(round(len(sft_rows) * args.replay_ratio / max(1.0 - args.replay_ratio, 0.05)))
        rng.shuffle(replay_pool)
        for idx, r in enumerate(replay_pool[:target_replay]):
            msgs = r.get("messages") or r.get("prompt")
            if msgs:
                sft_rows.append({"clip_id": f"replay_{idx}", "source": "general_replay", "messages": msgs})
                replay_added += 1

    rng.shuffle(sft_rows)
    out_train = args.output_dir / "sft_train.jsonl"
    with out_train.open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row) + "\n")

    summary = {
        "asl_rows": len(sft_rows) - replay_added,
        "general_replay_rows": replay_added,
        "skipped_eval_overlap": skipped_overlap,
        "output_train": str(out_train),
    }
    (args.output_dir / "dataset_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
