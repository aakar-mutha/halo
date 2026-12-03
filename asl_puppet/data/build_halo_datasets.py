"""Build Halo SFT and Offline GRPO datasets for English -> Silver Gloss + NMM + Motion Codes.

Enforces competition and data-hygiene invariants:
  1. Fixed pinned ``ASL_SYSTEM_PROMPT`` (prevents Ministral-3 Hub template from injecting today's date).
  2. Strict normalized-English deduplication across train/val/test (passes Competition Step 3 Contamination check).
  3. Mixes ~20% general-capability text replay into Stage-1 SFT (passes Competition Step 4 General check).
  4. Never silently falls back to uppercased English when a gloss is missing (skips or fails loud).
     Note: Nebius glosses are a text-side silver ASL grammar scaffold, not ground-truth transcription of
     what the How2Sign interpreter signed.
  5. Deterministic multi-term Offline GRPO reward scoring explicit wrist position + wrist path length
     (not diluted across static torso points), wrist-local handshape, palm orientation, facial NMMs,
     and independent semantic judges (R-Precision cosine / ASL-Citizen sign spotting).
"""

from __future__ import annotations

import argparse
import json
import math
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
    "Given an English sentence, produce three structured blocks:\n"
    "1. <gloss> ... </gloss> (uppercase silver ASL gloss in topic-comment grammar)\n"
    "2. <nmm> ... </nmm> (facial/head non-manual markers: neutral, yn-q:brow-raise, wh-q:brow-furrow, neg:headshake, topic:brow-raise)\n"
    "3. <motion> ... </motion> (5 Hz compact 6-part factored pose codes for torso, left/right arm, left/right hand, and face)."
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
    require_semantic_judge: bool = False,
) -> tuple[float, dict[str, float]]:
    """Deterministic multi-term reward in [0, 1] for Halo Offline GRPO (``scripts/training/grpo/offline.py``).

    Explicitly separates wrist trajectory (location + movement path) from static torso points,
    heavily weights wrist-local handshape, palm orientation, and facial NMMs, and blends in
    independent semantic judges (R-Precision + ASL-Citizen spotting) so RL optimizes meaning,
    not just single-interpreter mimicry.
    """
    has_semantic = (r_precision_cosine is not None) or (asl_citizen_spot_recall is not None)
    if require_semantic_judge and not has_semantic:
        raise ValueError(
            "require_semantic_judge=True, but neither r_precision_cosine nor asl_citizen_spot_recall was provided."
        )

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
        return round(0.10 * fmt_score, 5), {
            "format_score": fmt_score,
            "wrist_score": 0.0,
            "path_score": 0.0,
            "hand_score": 0.0,
            "nmm_score": 0.0,
            "has_semantic_judge": float(has_semantic),
        }

    pred_xy = tokenizer.decode_clip(codes)
    m = compute_clip_pose_metrics(pred_xy, ref_xy, fps=fps, nmm_hint=ref_nmm_hint)

    # Duration penalty: target ratio near 1.0 (tolerates 0.7x..1.4x)
    dur_err = abs(math.log(max(m["duration_ratio"], 0.1)))
    dur_score = float(np.exp(-1.5 * dur_err))

    # 2. Explicit wrist position + wrist path length (cannot hide behind static torso/head joints!)
    wrist_score = float(np.exp(-3.5 * m["wrist_dtw_mpjpe"]))
    path_err = abs(math.log(max(m["wrist_path_ratio"], 0.05)))
    path_score = float(np.exp(-1.5 * path_err))

    # 3. Local handshape, palm orientation, face & smoothness
    hand_err = 0.5 * (m["lhand_local_dtw_mpjpe"] + m["rhand_local_dtw_mpjpe"])
    hand_score = float(np.exp(-7.0 * hand_err))
    face_score = float(np.exp(-6.0 * m["face_local_dtw_mpjpe"]))
    palm_score = float(m["palm_facing_dtw_acc"])

    jerk_log = abs(math.log(max(m["jerk_ratio"], 0.05)))
    smooth_score = float(np.exp(-0.75 * jerk_log))

    # 4. Facial NMM consistency
    nmm_score = float(m["nmm_match"])

    # Combine kinematic/fidelity terms (sums to 1.0)
    kinematic_reward = (
        0.10 * fmt_score * dur_score
        + 0.18 * wrist_score
        + 0.10 * path_score
        + 0.26 * hand_score
        + 0.12 * palm_score
        + 0.08 * face_score
        + 0.08 * nmm_score
        + 0.08 * smooth_score
    )

    # Blend in independent semantic evaluators (up to 35% total weight when both are active)
    reward = kinematic_reward
    if r_precision_cosine is not None and asl_citizen_spot_recall is not None:
        r_norm = float(np.clip(0.5 * (r_precision_cosine + 1.0), 0.0, 1.0))
        s_norm = float(np.clip(asl_citizen_spot_recall, 0.0, 1.0))
        reward = 0.65 * kinematic_reward + 0.20 * r_norm + 0.15 * s_norm
    elif r_precision_cosine is not None:
        r_norm = float(np.clip(0.5 * (r_precision_cosine + 1.0), 0.0, 1.0))
        reward = 0.75 * kinematic_reward + 0.25 * r_norm
    elif asl_citizen_spot_recall is not None:
        s_norm = float(np.clip(asl_citizen_spot_recall, 0.0, 1.0))
        reward = 0.80 * kinematic_reward + 0.20 * s_norm

    details = {
        "format_score": fmt_score,
        "dur_score": dur_score,
        "wrist_score": wrist_score,
        "path_score": path_score,
        "hand_score": hand_score,
        "palm_score": palm_score,
        "face_score": face_score,
        "nmm_score": nmm_score,
        "smooth_score": smooth_score,
        "has_semantic_judge": float(has_semantic),
        "total_reward": float(np.clip(reward, 0.0, 1.0)),
    }
    return round(details["total_reward"], 5), details


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build deduplicated Halo SFT JSONL from pose Parquet + FSQ tokenizer.")
    p.add_argument("--train-parquet", nargs="+", required=True)
    p.add_argument("--eval-parquet", nargs="*", default=None, help="Held-out val/test parquets whose sentences are strictly excluded from train.")
    p.add_argument("--tokenizer-ckpt", type=Path, required=True, help="Path to fsq_tokenizer.pt")
    p.add_argument("--gloss-jsonl", type=Path, default=None, help="Nebius silver gloss/NMM cache JSONL.")
    p.add_argument(
        "--allow-missing-gloss",
        action="store_true",
        help="If set, emit '<gloss> UNANNOTATED </gloss>' instead of skipping clips without a real/silver gloss.",
    )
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
    skipped_missing_gloss = 0
    for c in train_clips:
        ns = normalize_english(c["english"])
        if not ns or ns in forbidden:
            skipped_overlap += 1
            continue
        g_info = gloss_map.get(c["clip_id"], {})
        gloss = (g_info.get("gloss") or c.get("gloss") or "").strip()
        if not gloss:
            if args.allow_missing_gloss:
                gloss = "UNANNOTATED"
            else:
                skipped_missing_gloss += 1
                continue
        codes = tok.encode_clip(c["xy"])
        motion_text = tok.codes_to_text(codes)
        nmm = g_info.get("nmm") or c.get("nmm_tag") or "neutral"
        sft_rows.append(
            {
                "clip_id": c["clip_id"],
                "source": "asl",
                "messages": format_asl_conversation(c["english"], gloss, nmm, motion_text),
            }
        )

    if not sft_rows:
        raise RuntimeError(
            f"Zero ASL rows built! (skipped_overlap={skipped_overlap}, skipped_missing_gloss={skipped_missing_gloss}). "
            "Provide --gloss-jsonl with Nebius silver glosses or pass --allow-missing-gloss explicitly."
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
        "skipped_missing_gloss": skipped_missing_gloss,
        "output_train": str(out_train),
    }
    (args.output_dir / "dataset_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
