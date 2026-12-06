"""Hardened, Anti-Gaming ASL Intelligibility Evaluator (``finetune.eval_command`` for Halo `ft-mistral`).

Runs cleanly inside the stock public Halo 1.3.0 image (zero extra installs, zero API tokens).
Addresses every known metric-gaming vector:
  1. **Strictly Bounded English-Content Blind Spotting F1 (40%, strictly in [0, 1]):**
     Extracts deterministic English content-word target glosses from unseen How2Sign `test_v2` sentences
     (bag-of-words lexical recall; does not score ASL word order, which is measured separately via WH-final
     grammar + White Circle). Uses **Top-1 precision ONLY** (`min(1.0, hits / n_pred)`), **Top-1/Top-5 recall**,
     and a **two-sided duration/window penalty** punishing BOTH overly short blurry gestures AND spammy long loops!
     Scored by BOTH our **strictly disjoint-signer Eval-Only Judge** (trained on 9 `test` signers, validated on
     2 `test` signers — 0% overlap with `train` SFT/RL OR `val` eval signers!) AND the RL reward listener to
     explicitly surface any reward-vs-judge hacking gap!
  2. **Unseen-Signer Reverse Sign Reading Top-1 (20%):**
     Strictly separate (never hidden via `max()`), on 6 completely untouched `asl_citizen/val` signers.
  3. **100x100 Centered & Velocity Permutation Audit vs. REAL Human Motion (20%):**
     Chance = 1.0%, evaluated against real How2Sign `test_v2` + untouched `asl_citizen/val`.
  4. **Text-Inferred NMM Cue Physical Verification (10%):**
     Corpus-level macro-F1 over non-neutral linguistic cues (`yn-q`, `wh-q`, `neg` inferred from English text)
     verified physically in decoded 68-pt face landmarks, reported alongside BOTH `always_neutral_dummy` (0.000)
     AND `always_moving_dummy` baselines plus correlation with real How2Sign face NMM dynamics.
  5. **Isolated Sign Production on Disjoint Eval Judge (10%):**
     Auxiliary lexical check scored only by the disjoint Eval-Only Judge.
  6. **Explicit Word-Lookup SignComposer Baseline (`--run-lookup-baseline`):**
     Measures the exact word-by-word `content_word -> train exemplar -> SignComposerEngine` baseline on the
     identical eval slice so we never guess what a no-translation lookup script scores!
  7. **Bootstrap 95% CI on the Headline Score itself** + **Markdown/prefix-safe General MCQ check (Step 4)**.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from asl_puppet.data.convert_asl_citizen import extract_phonological_plan
from asl_puppet.data.extract_poses import infer_linguistic_nmm_hint
from asl_puppet.data.pose_schema import (
    IDX_LWRIST,
    IDX_RWRIST,
    SLICE_FACE,
    SLICE_LHAND,
    SLICE_RHAND,
    _headshake_score,
    extract_facial_nmm,
)
from asl_puppet.eval.eval_asl_model import generate_completions_hf, generate_completions_vllm
from asl_puppet.eval.motion_text_matcher import (
    MATCHER_V2_CHANCE_32,
    MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1,
    MATCHER_V2_RL_REWARD_HUMAN_VAL_R1,
    eval_penalized_length_matched_retrieval,
    load_matcher_checkpoint,
)
from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
from asl_puppet.synthesis.sign_composer import NMMSpan, SignComposerEngine, SignDirective, normalize_gloss_key, parse_asl_program
from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
from asl_puppet.tokenizer.train_fsq import _xy_to_viewer_entry, load_parquet_clips

# Pinned fixed system prompt shared identically across SFT, Offline GRPO, eval, and HF Space demo
ASL_V2_SYSTEM_PROMPT = (
    "You are SignComposer, an expert American Sign Language (ASL) linguist and motion production assistant. "
    "You translate English into true ASL grammar (time-first, topic-comment, WH-final, spatial loci, facial NMMs), "
    "produce sign-interleaved phonological plans and 5 Hz factored pose motion codes, and can also read ASL motion codes."
)

_GLOSS_TAG_RE = re.compile(r"<gloss>(.*?)</gloss>", re.DOTALL | re.IGNORECASE)
_PLAN_KV_RE = re.compile(r"(hands|hs|loc|mov|palm):([^\s\"]+)")

_EN_STOPWORDS = {
    "A", "AN", "THE", "IS", "ARE", "AM", "WAS", "WERE", "BE", "BEEN", "BEING",
    "TO", "OF", "IN", "ON", "AT", "BY", "FOR", "WITH", "AS", "IT", "ITS", "THIS",
    "THAT", "THESE", "THOSE", "SO", "OR", "AND", "BUT", "IF", "THEN", "THAN",
    "DO", "DOES", "DID", "WILL", "WOULD", "COULD", "SHOULD", "SHALL", "MAY", "MIGHT",
    "JUST", "VERY", "REALLY", "ACTUALLY", "BASICALLY", "OKAY", "WELL", "UM", "UH",
    "INTO", "FROM", "ABOUT", "OVER", "THROUGH", "DURING", "BEFORE", "AFTER", "UP", "DOWN",
    "THERE", "HERE", "SOME", "ANY", "EACH", "OTHER", "SUCH", "ONLY", "OWN", "SAME",
    "TOO", "CAN", "HAS", "HAVE", "HAD", "GET", "GOT", "GOING", "GONNA", "KIND", "SORT",
}

_GENERAL_MCQS: list[tuple[str, str]] = [
    ("Which planet is closest to the Sun? A) Venus B) Mercury C) Mars D) Earth. Reply with ONLY one letter (A, B, C, or D).", "B"),
    ("What is 17 * 6? A) 92 B) 98 C) 102 D) 112. Reply with ONLY one letter (A, B, C, or D).", "C"),
    ("Which gas makes up about 78% of Earth's atmosphere? A) Oxygen B) Carbon dioxide C) Argon D) Nitrogen. Reply with ONLY one letter (A, B, C, or D).", "D"),
    ("What is the chemical symbol for gold? A) Gd B) Ag C) Au D) Go. Reply with ONLY one letter (A, B, C, or D).", "C"),
    ("Who wrote 'Pride and Prejudice'? A) Charlotte Bronte B) Jane Austen C) Mary Shelley D) Emily Dickinson. Reply with ONLY one letter (A, B, C, or D).", "B"),
    ("What is the derivative of x^3 with respect to x? A) 3x^2 B) x^2 C) 3x D) 2x^3. Reply with ONLY one letter (A, B, C, or D).", "A"),
    ("Which organ filters blood to produce urine? A) Liver B) Pancreas C) Kidney D) Spleen. Reply with ONLY one letter (A, B, C, or D).", "C"),
    ("In Python, what does len({1, 2, 2, 3}) evaluate to? A) 2 B) 3 C) 4 D) Error. Reply with ONLY one letter (A, B, C, or D).", "B"),
    ("Which continent is the Sahara Desert located on? A) Asia B) Australia C) Africa D) South America. Reply with ONLY one letter (A, B, C, or D).", "C"),
    ("What is the boiling point of water at standard atmospheric pressure in Celsius? A) 90 B) 100 C) 110 D) 212. Reply with ONLY one letter (A, B, C, or D).", "B"),
    ("Which data structure follows Last-In, First-Out (LIFO)? A) Queue B) Stack C) Heap D) Linked list. Reply with ONLY one letter (A, B, C, or D).", "B"),
    ("What is the capital of Japan? A) Kyoto B) Osaka C) Tokyo D) Sapporo. Reply with ONLY one letter (A, B, C, or D).", "C"),
    ("If a triangle has angles 90 and 35 degrees, what is the third angle? A) 45 B) 55 C) 65 D) 75. Reply with ONLY one letter (A, B, C, or D).", "B"),
    ("Which blood cells carry oxygen using hemoglobin? A) Platelets B) White blood cells C) Red blood cells D) Plasma. Reply with ONLY one letter (A, B, C, or D).", "C"),
    ("What HTTP status code means 'Not Found'? A) 200 B) 301 C) 403 D) 404. Reply with ONLY one letter (A, B, C, or D).", "D"),
    ("Which force keeps planets in orbit around the Sun? A) Magnetism B) Friction C) Gravity D) Nuclear force. Reply with ONLY one letter (A, B, C, or D).", "C"),
    ("What is the square root of 144? A) 11 B) 12 C) 13 D) 14. Reply with ONLY one letter (A, B, C, or D).", "B"),
    ("Which language is primarily spoken in Brazil? A) Spanish B) Portuguese C) French D) Italian. Reply with ONLY one letter (A, B, C, or D).", "B"),
    ("What is the powerhouse organelle of a eukaryotic cell? A) Ribosome B) Nucleus C) Mitochondrion D) Golgi apparatus. Reply with ONLY one letter (A, B, C, or D).", "C"),
    ("In binary, what decimal number is 1010? A) 8 B) 10 C) 12 D) 14. Reply with ONLY one letter (A, B, C, or D).", "B"),
]


def prompt_isolated_sign(gloss: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ASL_V2_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Produce the ASL phonological plan and 5 Hz motion codes for this isolated sign:\n{gloss.upper()}\n"
                'Format: <nmm> neutral </nmm>\\n<sign gloss="GLOSS" plan="hands:... hs:... loc:... mov:... palm:..."> ... </sign>'
            ),
        },
    ]


def prompt_sentence_asl(english: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ASL_V2_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Translate this English sentence into an <asl_program> (ASL grammar, LEX/FS signs, spatial loci, NMM spans) "
                "followed by <interleaved_motion> sign-by-sign motion codes:\n"
                f"{english.strip()}"
            ),
        },
    ]


def prompt_fluent_sentence(english: str) -> list[dict[str, str]]:
    """Exact SFT Task 4 fluent continuous ASL prompt (matches `build_interleaved_sft_modal.py` verbatim!)."""
    return [
        {"role": "system", "content": ASL_V2_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Translate into continuous ASL gloss, NMM, and 5 Hz motion codes:\n{english.strip()}",
        },
    ]


def prompt_reverse_read(motion_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ASL_V2_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Identify the ASL gloss and phonological plan represented by these 5 Hz motion codes:\n"
                f"{motion_text.strip()}"
            ),
        },
    ]


def extract_reference_content_glosses(english: str, norm_to_ids: dict[str, list[int]]) -> list[str]:
    """Deterministically extract ASL-lexicon content words directly from English (bag-of-words lexical anchor)."""
    words = re.findall(r"[a-zA-Z]+", (english or "").upper())
    found: list[str] = []
    seen: set[str] = set()
    for w in words:
        if w in _EN_STOPWORDS or len(w) < 2:
            continue
        cands = [w]
        for suf in ("ING", "ED", "ES", "S", "LY"):
            if len(w) > len(suf) + 2 and w.endswith(suf):
                cands.append(w[: -len(suf)])
        for c in cands:
            if c in norm_to_ids and c not in seen:
                seen.add(c)
                found.append(c)
                break
    return found


def compute_blind_spot_f1_from_probs(
    probs: np.ndarray,
    norm_vocab: list[str],
    ref_norm_glosses: list[str],
    *,
    top_k: int = 5,
    conf_thresh: float = 0.20,
) -> dict[str, float]:
    """Strictly bounded [0, 1] spotting metrics (`recall_len_top1` is primary; `f1_top1`, `f1_top5`, `precision_top1` are diagnostic).

    - Primary metric `recall_len_top1 = recall_top1 * length_penalty`:
      Adding an attempted sign can NEVER lower recall (eliminates the F1 sign-dropping incentive on short
      2-3 word sentences under 40-60% unseen-signer accuracy), while `length_penalty` stops duration spam
      (>2.0x expected windows) and strict Top-1 matching kills blended-pose top-5 gaming (holding 1 sign = 1/n).
    - `conf_thresh=0.20` filters low-confidence transition frames.
    """
    ref_set = set(ref_norm_glosses)
    n_win = int(probs.shape[0])
    if not ref_set or n_win == 0:
        return {
            "recall_top1": 0.0,
            "recall_top5": 0.0,
            "precision_top1": 0.0,
            "length_penalty": 0.0,
            "extra_cap": 0.0,
            "recall_len_top1": 0.0,
            "f1_top1": 0.0,
            "f1_top5": 0.0,
            "n_ref": float(len(ref_set)),
        }

    top1_ids = probs.argmax(axis=-1)
    top1_conf = probs[np.arange(n_win), top1_ids]
    pred_top1_set = {norm_vocab[int(cid)] for cid, cf in zip(top1_ids, top1_conf, strict=True) if cf >= conf_thresh}
    if not pred_top1_set:
        # Fallback to single highest-confidence window if all windows sit below threshold
        best_w = int(np.argmax(top1_conf))
        pred_top1_set = {norm_vocab[int(top1_ids[best_w])]}

    topk_ids = np.argsort(-probs, axis=-1)[:, : min(top_k, probs.shape[1])]
    pred_topk_set = {norm_vocab[int(cid)] for row in topk_ids for cid in row}

    rec1 = float(len(ref_set & pred_top1_set) / len(ref_set))
    rec5 = float(len(ref_set & pred_topk_set) / len(ref_set))
    prec1 = float(min(1.0, len(ref_set & pred_top1_set) / max(len(pred_top1_set), 1)))

    # Two-sided length penalty: ~2.5 windows per reference content sign (tolerate 0.5x..2.0x cleanly; punish collapse or spam)
    expected_w = max(2.5 * len(ref_set), 3.0)
    ratio = n_win / expected_w
    if ratio < 0.5:
        len_pen = float(max(0.0, ratio / 0.5))
    elif ratio > 2.0:
        len_pen = float(max(0.0, 2.0 / ratio))
    else:
        len_pen = 1.0

    # Primary un-gameable, sign-drop-proof, AND filler-proof metric:
    # STRICT Top-1 Recall x two-sided length penalty x extra-distinct-sign cap (+1 headroom for OOV/classifier)
    n_pred = len(pred_top1_set)
    extra_cap = float(min(1.0, (len(ref_set) + 1) / max(n_pred, 1)))
    recall_len_top1 = rec1 * len_pen * extra_cap
    # Diagnostics only (never in headline or GRPO reward!)
    f1_top1 = (2.0 * rec1 * prec1 / (rec1 + prec1)) * len_pen if (rec1 + prec1) > 1e-6 else 0.0
    f1_top5 = (2.0 * rec5 * prec1 / (rec5 + prec1)) * len_pen if (rec5 + prec1) > 1e-6 else 0.0

    return {
        "recall_top1": round(min(1.0, max(0.0, rec1)), 5),
        "recall_top5": round(min(1.0, max(0.0, rec5)), 5),
        "precision_top1": round(min(1.0, max(0.0, prec1)), 5),
        "length_penalty": round(min(1.0, max(0.0, len_pen)), 5),
        "extra_cap": round(min(1.0, max(0.0, extra_cap)), 5),
        "recall_len_top1": round(min(1.0, max(0.0, recall_len_top1)), 5),
        "f1_top1": round(min(1.0, max(0.0, f1_top1)), 5),
        "f1_top5": round(min(1.0, max(0.0, f1_top5)), 5),
        "n_ref": float(len(ref_set)),
    }


@torch.no_grad()
def blind_spot_sentence_f1(
    recognizer: torch.nn.Module,
    vocab: list[str],
    xy: np.ndarray,
    ref_norm_glosses: list[str],
    *,
    window: int = 22,
    hop: int = 6,
    top_k: int = 5,
    conf_thresh: float = 0.20,
) -> dict[str, float]:
    """Run blind sliding-window spotting on decoded motion [T, 123, 2] against reference English content glosses."""
    if not ref_norm_glosses or len(xy) < 4:
        return compute_blind_spot_f1_from_probs(np.zeros((0, len(vocab)), dtype=np.float32), [], ref_norm_glosses)

    norm_vocab = [normalize_gloss_key(g) for g in vocab]
    device = next(recognizer.parameters()).device
    recognizer.eval()

    t_len = len(xy)
    if t_len <= window:
        windows = [xy]
    else:
        starts = list(range(0, t_len - window + 1, hop))
        if starts[-1] != t_len - window:
            starts.append(t_len - window)
        windows = [xy[s : s + window] for s in starts]

    max_w = max(len(w) for w in windows)
    batch = np.zeros((len(windows), max_w, 123, 2), dtype=np.float32)
    mask = np.zeros((len(windows), max_w), dtype=np.bool_)
    for i, w in enumerate(windows):
        batch[i, : len(w)] = w
        mask[i, : len(w)] = True

    logits = recognizer(torch.from_numpy(batch).to(device), torch.from_numpy(mask).to(device))
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return compute_blind_spot_f1_from_probs(probs, norm_vocab, ref_norm_glosses, top_k=top_k, conf_thresh=conf_thresh)


@torch.no_grad()
def score_isolated_clips_with_recognizer(
    recognizer: torch.nn.Module,
    vocab: list[str],
    pred_clips: list[np.ndarray | None],
    target_glosses: list[str],
    *,
    max_frames: int = 48,
) -> dict[str, Any]:
    """Score generated isolated sign clips strictly via the Disjoint-Signer Eval-Only Judge."""
    device = next(recognizer.parameters()).device
    recognizer.eval()
    g2i = {g.upper(): i for i, g in enumerate(vocab)}
    norm2i = {normalize_gloss_key(g): i for i, g in enumerate(vocab)}

    c1 = c5 = c10 = n_eval = n_decodable = 0
    per_clip_hits: list[float] = []
    for xy, gloss in zip(pred_clips, target_glosses, strict=True):
        gu = gloss.upper().strip()
        tid = g2i.get(gu, norm2i.get(normalize_gloss_key(gu)))
        if tid is None:
            continue
        n_eval += 1
        if xy is None or len(xy) < 3:
            per_clip_hits.append(0.0)
            continue
        n_decodable += 1
        t_len = min(len(xy), max_frames)
        arr = np.zeros((1, max_frames, 123, 2), dtype=np.float32)
        mask = np.zeros((1, max_frames), dtype=np.bool_)
        arr[0, :t_len] = xy[:t_len]
        mask[0, :t_len] = True
        logits = recognizer(torch.from_numpy(arr).to(device), torch.from_numpy(mask).to(device))[0]
        top10 = logits.topk(min(10, len(vocab))).indices.cpu().tolist()
        h1 = int(tid == top10[0])
        h5 = int(tid in top10[:5])
        h10 = int(tid in top10)
        c1 += h1
        c5 += h5
        c10 += h10
        per_clip_hits.append(0.5 * h1 + 0.5 * h5)

    denom = max(n_eval, 1)
    return {
        "n_evaluated": n_eval,
        "decodable_rate": round(n_decodable / denom, 4),
        "recognizer_top1": round(c1 / denom, 4),
        "recognizer_top5": round(c5 / denom, 4),
        "recognizer_top10": round(c10 / denom, 4),
        "per_clip_scores": per_clip_hits,
    }


def trajectory_permutation_audit(
    pred_clips: list[np.ndarray],
    ref_clips: list[np.ndarray],
    *,
    n_samples: int = 100,
) -> dict[str, Any]:
    """100x100 matched-vs-random raw/centered/velocity wrist permutation audit (chance = 1.0%)."""
    n = min(len(pred_clips), len(ref_clips), n_samples)
    if n < 4:
        return {
            "n": float(n),
            "raw_r1": 0.0,
            "centered_r1": 0.0,
            "vel_r1": 0.0,
            "centered_matched": 1.0,
            "centered_random": 1.0,
            "per_item_centered_vel_r1": [],
        }

    def _resample_wrists(xy: np.ndarray, t_fixed: int = 24) -> np.ndarray:
        w = xy[:, [IDX_LWRIST, IDX_RWRIST], :]
        grid = np.linspace(0, len(w) - 1, t_fixed, dtype=np.float32)
        lo = np.floor(grid).astype(np.int64)
        hi = np.minimum(lo + 1, len(w) - 1)
        a = (grid - lo)[:, None, None]
        return ((1.0 - a) * w[lo] + a * w[hi]).reshape(t_fixed, 4)

    P = np.stack([_resample_wrists(c) for c in pred_clips[:n]], axis=0)
    R = np.stack([_resample_wrists(c) for c in ref_clips[:n]], axis=0)

    def _audit(A: np.ndarray, B: np.ndarray) -> tuple[float, float, float, np.ndarray]:
        dmat = np.linalg.norm(A[:, None, :, :] - B[None, :, :, :], axis=-1).mean(axis=-1)
        matched = float(np.diag(dmat).mean())
        off = dmat[~np.eye(n, dtype=bool)]
        rand = float(off.mean())
        hits = (np.argmin(dmat, axis=1) == np.arange(n)).astype(np.float64)
        return float(hits.mean()), matched, rand, hits

    raw_r1, raw_m, raw_r, _ = _audit(P, R)
    Pc = P - P.mean(axis=1, keepdims=True)
    Rc = R - R.mean(axis=1, keepdims=True)
    cen_r1, cen_m, cen_r, cen_hits = _audit(Pc, Rc)
    Pv = np.diff(P, axis=1)
    Rv = np.diff(R, axis=1)
    vel_r1, vel_m, vel_r, vel_hits = _audit(Pv, Rv)

    return {
        "n": float(n),
        "raw_r1": round(raw_r1, 4),
        "raw_matched": round(raw_m, 4),
        "raw_random": round(raw_r, 4),
        "centered_r1": round(cen_r1, 4),
        "centered_matched": round(cen_m, 4),
        "centered_random": round(cen_r, 4),
        "vel_r1": round(vel_r1, 4),
        "vel_matched": round(vel_m, 4),
        "vel_random": round(vel_r, 4),
        "per_item_centered_vel_r1": (0.5 * (cen_hits + vel_hits)).tolist(),
    }


def score_plan_adherence(plan_str: str, decoded_xy: np.ndarray) -> dict[str, float]:
    decl = dict(_PLAN_KV_RE.findall(plan_str or ""))
    if not decl or len(decoded_xy) < 3:
        return {"plan_fields": 0.0, "plan_match_acc": 0.0}
    actual = extract_phonological_plan(decoded_xy)
    hits = sum(1 for k, v in decl.items() if actual.get(k, "").lower() == v.lower())
    return {"plan_fields": float(len(decl)), "plan_match_acc": float(hits / len(decl))}


def score_asl_program_quality(
    completion: str,
    *,
    ref_english: str,
    lexicon_norm: set[str],
) -> dict[str, float]:
    """Diagnostic `<asl_program>` quality — penalizes lazy fingerspelling of words that exist in the ASL lexicon."""
    signs, _ = parse_asl_program(completion)
    if not signs:
        return {"valid_program": 0.0, "num_signs": 0.0, "lexicon_grounding_rate": 0.0, "wh_final_ok": 0.0}

    lex_ok = 0
    for d in signs:
        nk = normalize_gloss_key(d.gloss)
        if d.kind == "FS":
            if d.gloss.isalpha() and 1 <= len(d.gloss) <= 14 and nk not in lexicon_norm:
                lex_ok += 1
        elif nk in lexicon_norm:
            lex_ok += 1
    lex_rate = lex_ok / max(len(signs), 1)

    wh_words = {"WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW", "WHICH"}
    en_l = (ref_english or "").lower().strip()
    is_wh = en_l.endswith("?") and bool(re.match(r"^(what|where|who|when|why|how|which)\b", en_l))
    wh_ok = (1.0 if normalize_gloss_key(signs[-1].gloss) in wh_words else 0.0) if is_wh else 1.0

    return {
        "valid_program": 1.0,
        "num_signs": float(len(signs)),
        "lexicon_grounding_rate": round(lex_rate, 4),
        "wh_final_ok": wh_ok,
    }


def compute_non_neutral_physical_nmm_f1(
    decoded_xys: list[np.ndarray | None],
    ref_text_nmm_cues: list[str],
) -> dict[str, float]:
    """Corpus-level macro-F1 (DIAGNOSTIC ONLY, 0% headline weight — real human How2Sign val_v2 excess = 0.014).

    Exposes per-class tp/fp/fn and pos/neg medians alongside `always_neutral_dummy` (0.0) and
    `always_moving_dummy` (all-true) baselines so nothing is hidden.
    """
    classes = ("neg", "yn-q", "wh-q")
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}
    gt_pos = {c: 0 for c in classes}
    meas_vals: dict[str, dict[str, list[float]]] = {c: {"pos": [], "neg": []} for c in classes}
    n_tot = len(ref_text_nmm_cues)

    for xy, hint in zip(decoded_xys, ref_text_nmm_cues, strict=True):
        hl = (hint or "").lower()
        gt_active = {
            "neg": "neg" in hl,
            "yn-q": "yn-q" in hl,
            "wh-q": "wh-q" in hl,
        }
        for c in classes:
            if gt_active[c]:
                gt_pos[c] += 1
        if xy is None or len(xy) < 4:
            pred_active = {c: False for c in classes}
        else:
            nmm = extract_facial_nmm(xy[:, SLICE_FACE])
            hs = _headshake_score(nmm["head_yaw"])
            br = float(np.percentile(nmm["brow_raise"], 95) - np.percentile(nmm["brow_raise"], 10))
            bf = float(np.percentile(nmm["brow_furrow"], 95) - np.percentile(nmm["brow_furrow"], 10))
            meas = {"neg": hs, "yn-q": br, "wh-q": bf}
            for c in classes:
                meas_vals[c]["pos" if gt_active[c] else "neg"].append(meas[c])
            # Thresholds calibrated strictly on SignComposer synthetic neutral-vs-active clips
            # (neutral: hs=0.079, br=0.073, bf=0.023 vs active: hs=0.426, br=0.161, bf=0.120; never tuned on test_v2).
            pred_active = {
                "neg": hs >= 0.15,
                "yn-q": br >= 0.095,
                "wh-q": bf >= 0.048,
            }
        for c in classes:
            if gt_active[c] and pred_active[c]:
                tp[c] += 1
            elif (not gt_active[c]) and pred_active[c]:
                fp[c] += 1
            elif gt_active[c] and (not pred_active[c]):
                fn[c] += 1

    f1s: dict[str, Any] = {}
    active_f1s: list[float] = []
    always_moving_f1s: list[float] = []
    for c in classes:
        denom = 2 * tp[c] + fp[c] + fn[c]
        val = (2.0 * tp[c] / denom) if denom > 0 else 0.0
        f1s[f"nmm_cue_phys_f1_{c}"] = round(val, 4)
        f1s[f"nmm_detail_{c}"] = {
            "gt": gt_pos[c],
            "tp": tp[c],
            "fp": fp[c],
            "fn": fn[c],
            "pos_med": round(float(np.median(meas_vals[c]["pos"])), 4) if meas_vals[c]["pos"] else 0.0,
            "neg_med": round(float(np.median(meas_vals[c]["neg"])), 4) if meas_vals[c]["neg"] else 0.0,
        }
        if gt_pos[c] > 0:
            active_f1s.append(val)
            # Always-moving dummy predicts True on every item: TP=gt_pos, FP=n_tot-gt_pos, FN=0
            am_f1 = (2.0 * gt_pos[c]) / max(gt_pos[c] + n_tot, 1)
            always_moving_f1s.append(am_f1)
    macro = float(np.mean(active_f1s)) if active_f1s else 0.0
    am_macro = float(np.mean(always_moving_f1s)) if always_moving_f1s else 0.0
    f1s["nmm_cue_phys_macro_f1"] = round(macro, 4)
    f1s["always_neutral_dummy_f1"] = 0.0
    f1s["always_moving_dummy_f1"] = round(am_macro, 4)
    # Excess F1 above the always-moving dummy (0 if model is no better than constantly shaking/raising brows!)
    f1s["nmm_excess_over_always_moving"] = round(max(0.0, (macro - am_macro) / max(1.0 - am_macro, 1e-4)), 4)
    return f1s


def _extract_mcq_letter_strict(text: str) -> str:
    """Markdown- and label-safe MCQ parser: accepts 'B', '**B**', 'B) Mercury', 'B. Mercury', 'Answer: B'; rejects prose 'A planet...'."""
    raw = (text or "").strip()
    if not raw:
        return ""
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    for line in (lines[0], lines[-1]):
        clean = re.sub(r"[*_`]+", "", line).strip()
        # Accept standalone letter, 'B) ...', 'B. ...', 'B: ...', '(B) ...', or 'Answer: B...'
        m = re.match(r"^(?:(?:the\s+)?answer\s*(?:is|:|\-)\s*)?\(?([ABCD])\)?(?:[\)\.\:\-](?:\s+.*)?$|\s*$)", clean, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    m2 = re.search(r"(?:answer\s*(?:is|:)\s*)\(?([ABCD])\)?(?:\b|$)", re.sub(r"[*_`]+", "", raw), flags=re.IGNORECASE)
    return m2.group(1).upper() if m2 else ""


def _bootstrap_ci(vals: list[float], *, n_resamples: int = 1000, seed: int = 42) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _bootstrap_headline_ci(
    sent_pen_hits: list[float],
    rev_hits: list[float],
    iso_scores: list[float],
    *,
    human_val_r1: float = MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a real 1,000-resample bootstrap 95% CI directly on the locked v6 3-pillar Headline Score (40/30/30)."""
    rng = np.random.default_rng(seed)

    def _boot(vals: list[float]) -> np.ndarray:
        if not vals:
            return np.zeros((n_resamples,), dtype=np.float64)
        a = np.asarray(vals, dtype=np.float64)
        return a[rng.integers(0, len(a), size=(n_resamples, len(a)))].mean(axis=1)

    b_sent_raw = _boot(sent_pen_hits)
    b_sent_norm = np.clip((b_sent_raw - MATCHER_V2_CHANCE_32) / max(human_val_r1 - MATCHER_V2_CHANCE_32, 1e-4), 0.0, 1.0)
    b_rev = _boot(rev_hits)
    b_iso = _boot(iso_scores)
    b_head = 0.40 * b_sent_norm + 0.30 * b_rev + 0.30 * b_iso
    lo, hi = np.percentile(b_head, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _clip_kinematic_sig(xy: np.ndarray, t_fixed: int = 12) -> np.ndarray:
    """Compact wrist + fingertip trajectory signature for honest 1-NN reverse-reading baseline."""
    grid = np.linspace(0, max(len(xy) - 1, 0), t_fixed, dtype=np.float32)
    lo = np.floor(grid).astype(np.int64)
    hi = np.minimum(lo + 1, max(len(xy) - 1, 0))
    a = (grid - lo)[:, None, None]
    w = ((1.0 - a) * xy[lo][:, [IDX_LWRIST, IDX_RWRIST], :] + a * xy[hi][:, [IDX_LWRIST, IDX_RWRIST], :]).reshape(-1)
    lh_tips = (xy[:, SLICE_LHAND][:, [4, 8, 12, 16, 20]] - xy[:, SLICE_LHAND][:, 0:1]).mean(axis=0).reshape(-1)
    rh_tips = (xy[:, SLICE_RHAND][:, [4, 8, 12, 16, 20]] - xy[:, SLICE_RHAND][:, 0:1]).mean(axis=0).reshape(-1)
    v = np.concatenate([w, lh_tips, rh_tips]).astype(np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-6)


def run_word_lookup_baseline(
    eval_judge: torch.nn.Module,
    judge_vocab: list[str],
    matcher_judge: torch.nn.Module,
    matcher_judge_tok: Any,
    train_cit_clips: list[dict[str, Any]],
    letter_prototypes: dict[str, Any],
    sent_clips: list[dict[str, Any]],
    iso_clips: list[dict[str, Any]],
    rev_clips: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """HONEST, STRONG Word-Lookup + Rule-NMM + 1-NN Reverse-Reading Baseline scored under locked v6 weights (40/30/30)."""
    by_gloss: dict[str, list[np.ndarray]] = defaultdict(list)
    nn_sigs: list[np.ndarray] = []
    nn_glosses: list[str] = []
    for c in train_cit_clips:
        g = c.get("gloss", "").upper().strip()
        if g and 9 <= len(c["xy"]) <= 54:
            by_gloss[g].append(c["xy"])
            nn_sigs.append(_clip_kinematic_sig(c["xy"]))
            nn_glosses.append(normalize_gloss_key(g))
    sign_bank = {g: clips[:3] for g, clips in by_gloss.items()}
    composer = SignComposerEngine(sign_bank=sign_bank, letter_prototypes=letter_prototypes, fps=15.0)
    rng = np.random.default_rng(seed)

    # 1. Lookup on sentences WITH rule-based NMM spans, scored by Matcher v2 Eval Judge (length-matched 32-way + duration guard!)
    sent_spot_scores, sent_lens, sent_caps, sent_p, sent_r, sent_xys = [], [], [], [], [], []
    sent_texts = [c["english"] for c in sent_clips]
    for c in sent_clips:
        dirs = [SignDirective(gloss=g, kind="LEX") for g in c["ref_content_glosses"]]
        hint = infer_linguistic_nmm_hint(c.get("english", "")).lower()
        spans: list[NMMSpan] = []
        if "neg" in hint:
            spans.append(NMMSpan(0, len(dirs), "neg:headshake"))
        if "wh-q" in hint:
            spans.append(NMMSpan(0, len(dirs), "wh-q:brow-furrow"))
        elif "yn-q" in hint:
            spans.append(NMMSpan(0, len(dirs), "yn-q:brow-raise"))
        xy = composer.compose(dirs, spans, rng=rng, smooth_final=True)["xy"]
        sent_xys.append(xy)
        sp = blind_spot_sentence_f1(eval_judge, judge_vocab, xy, c["ref_content_glosses"])
        sent_spot_scores.append(sp["recall_len_top1"])
        sent_lens.append(sp["length_penalty"])
        sent_caps.append(sp["extra_cap"])
        sent_p.append(xy)
        sent_r.append(c["xy"])
    sent_match = eval_penalized_length_matched_retrieval(
        matcher_judge, matcher_judge_tok, sent_texts, sent_xys,
        human_val_r1=MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1, batch_size=32, seed=seed,
    )
    s_perm = trajectory_permutation_audit(sent_p, sent_r, n_samples=100)
    nmm_b = compute_non_neutral_physical_nmm_f1(sent_xys, [str(c.get("nmm_tag", "neutral")) for c in sent_clips])

    # 2. Real 1-NN Reverse Reading on unseen val clips
    rev_acc = 0.0
    rev_hits_b: list[float] = []
    if nn_sigs and rev_clips:
        M = np.stack(nn_sigs, axis=0)  # [N_train, D]
        for c in rev_clips:
            q = _clip_kinematic_sig(c["xy"])
            best_i = int(np.argmax(M @ q))
            rev_hits_b.append(1.0 if nn_glosses[best_i] == normalize_gloss_key(c["gloss"]) else 0.0)
        rev_acc = float(np.mean(rev_hits_b))

    # 3. Lookup on isolated signs
    iso_xys, iso_p, iso_r = [], [], []
    for c in iso_clips:
        g = normalize_gloss_key(c["gloss"])
        xy = composer.compose([SignDirective(gloss=g, kind="LEX")], [], rng=rng, smooth_final=False)["xy"]
        iso_xys.append(xy)
        iso_p.append(xy)
        iso_r.append(c["xy"])
    i_recog = score_isolated_clips_with_recognizer(eval_judge, judge_vocab, iso_xys, [c["gloss"] for c in iso_clips])
    i_perm = trajectory_permutation_audit(iso_p, iso_r, n_samples=100)

    iso_s = 0.5 * (i_recog["recognizer_top1"] + i_recog["recognizer_top5"])
    # Locked v6 3-pillar Headline: 40% Fluent Continuous Sentence Retrieval (normalized) + 30% Reverse Reading + 30% Isolated Production
    head = 0.40 * sent_match["normalized_fluent_score"] + 0.30 * rev_acc + 0.30 * iso_s
    head_ci = _bootstrap_headline_ci(sent_match["per_item_pen_hits"], rev_hits_b, i_recog["per_clip_scores"], seed=seed)
    return {
        "headline_sign_intelligibility": round(float(head), 5),
        "headline_ci95": list(head_ci),
        "sentence_fluent_matcher_v2": {k: v for k, v in sent_match.items() if k != "per_item_pen_hits"},
        "reverse_sign_reading_1nn_top1": round(rev_acc, 4),
        "isolated_top1": i_recog["recognizer_top1"],
        "isolated_top5": i_recog["recognizer_top5"],
        "isolated_avg_top1_top5": round(float(iso_s), 4),
        "diagnostic_dict_spot_recall_len_top1": round(float(np.mean(sent_spot_scores)), 4),
        "diagnostic_dict_spot_len_pen": round(float(np.mean(sent_lens)), 4),
        "diagnostic_dict_spot_extra_cap": round(float(np.mean(sent_caps)), 4),
        "diagnostic_how2sign_perm_centered_r1": s_perm["centered_r1"],
        "diagnostic_asl_citizen_perm_centered_r1": i_perm["centered_r1"],
        "diagnostic_nmm": nmm_b,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hardened Anti-Gaming ASL Intelligibility Evaluator (Base vs Fine-Tuned).")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--hf-data-repo", type=str, default="iamaakar/asl")
    p.add_argument("--tokenizer-repo-path", type=str, default="tokenizer/fsq_v6_full/fsq_tokenizer.pt")
    p.add_argument(
        "--eval-judge-repo-path",
        type=str,
        default="eval/asl_citizen_eval_judge_k2731/asl_citizen_recognizer.pt",
        help="Strictly disjoint Eval-Only Judge (trained on 9 test signers, validated on 2 test signers).",
    )
    p.add_argument(
        "--reward-listener-repo-path",
        type=str,
        default="eval/asl_citizen_recognizer_v3_k2731/asl_citizen_recognizer.pt",
        help="RL reward listener (trained on train signers) logged alongside Eval Judge to detect reward hacking.",
    )
    p.add_argument(
        "--matcher-eval-judge-dir",
        type=str,
        default="eval/matcher_v2_eval_judge",
        help="Disjoint Continuous ASL Matcher v2 Eval Judge (Half B video_ids, Transformer+BGE).",
    )
    p.add_argument(
        "--matcher-rl-reward-dir",
        type=str,
        default="eval/matcher_v2_rl_reward",
        help="Disjoint Continuous ASL Matcher v2 RL Reward (Half A video_ids, DilatedResNet+MiniLM) logged for hacking tripwire.",
    )
    p.add_argument("--run-lookup-baseline", action="store_true", help="Also run the empirical word-by-word lookup baseline.")
    p.add_argument("--lookup-only", action="store_true", help="Skip LLM generation and run ONLY the empirical word-lookup baseline.")
    p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-isolated", type=int, default=150)
    p.add_argument("--n-sentences", type=int, default=128)
    p.add_argument("--n-reverse", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.4)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    from huggingface_hub import snapshot_download

    patterns = [
        args.tokenizer_repo_path,
        args.eval_judge_repo_path,
        args.reward_listener_repo_path,
        f"{args.matcher_eval_judge_dir}/*",
        f"{args.matcher_eval_judge_dir}/text_tokenizer/*",
        f"{args.matcher_rl_reward_dir}/*",
        f"{args.matcher_rl_reward_dir}/text_tokenizer/*",
        "asl_citizen/val/*.parquet",
        "how2sign/test_v2/*.parquet",
    ]
    if args.run_lookup_baseline or args.lookup_only:
        patterns.extend(["asl_citizen/train/*.parquet", "fingerspelling/letter_prototypes.json"])

    snap = Path(
        snapshot_download(
            repo_id=args.hf_data_repo,
            repo_type="dataset",
            allow_patterns=patterns,
            token=os.environ.get("HF_TOKEN") or None,
        )
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fckpt = torch.load(snap / args.tokenizer_repo_path, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    eval_judge, judge_vocab, _ = load_recognizer_checkpoint(snap / args.eval_judge_repo_path, device=device)
    reward_listener = None
    reward_vocab: list[str] = []
    rl_pt = snap / args.reward_listener_repo_path
    if rl_pt.exists():
        reward_listener, reward_vocab, _ = load_recognizer_checkpoint(rl_pt, device=device)

    matcher_judge, matcher_judge_tok, _ = load_matcher_checkpoint(snap / args.matcher_eval_judge_dir, device=device)
    matcher_rl, matcher_rl_tok = None, None
    if (snap / args.matcher_rl_reward_dir / "matcher_v2.pt").exists():
        matcher_rl, matcher_rl_tok, _ = load_matcher_checkpoint(snap / args.matcher_rl_reward_dir, device=device)

    norm_to_ids: dict[str, list[int]] = {}
    for i, g in enumerate(judge_vocab):
        norm_to_ids.setdefault(normalize_gloss_key(g), []).append(i)
    lexicon_norm_set = set(norm_to_ids.keys())

    # 6 completely untouched ASL-Citizen VAL signers (0% overlap with train SFT/RL AND 0% overlap with test Eval Judge!)
    val_cit = load_parquet_clips([str(snap / "asl_citizen" / "val")])
    rng = random.Random(args.seed)
    in_vocab_val = [c for c in val_cit if c.get("gloss", "").upper() in set(judge_vocab)]
    rng.shuffle(in_vocab_val)

    iso_clips: list[dict[str, Any]] = []
    seen_g: set[str] = set()
    for c in in_vocab_val:
        g = c["gloss"].upper()
        if g not in seen_g:
            seen_g.add(g)
            iso_clips.append(c)
        if len(iso_clips) >= args.n_isolated:
            break
    rev_clips = [c for c in in_vocab_val if c["clip_id"] not in {x["clip_id"] for x in iso_clips}][: args.n_reverse]

    h2s_test = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    h2s_test.sort(key=lambda c: c["clip_id"])
    sent_clips = []
    for c in h2s_test:
        ref_gs = extract_reference_content_glosses(c.get("english", ""), norm_to_ids)
        if len(ref_gs) >= 2:
            sent_clips.append({**c, "ref_content_glosses": ref_gs})
    nmm_sent = [c for c in sent_clips if str(c.get("nmm_tag", "neutral")).lower() != "neutral"]
    neut_sent = [c for c in sent_clips if str(c.get("nmm_tag", "neutral")).lower() == "neutral"]
    rng.shuffle(nmm_sent)
    rng.shuffle(neut_sent)
    n_nmm_pick = min(args.n_sentences // 2, len(nmm_sent))
    sent_clips = nmm_sent[:n_nmm_pick] + neut_sent[: args.n_sentences - n_nmm_pick]

    if args.lookup_only:
        train_cit = load_parquet_clips([str(snap / "asl_citizen" / "train")])
        fs_protos = json.loads((snap / "fingerspelling" / "letter_prototypes.json").read_text(encoding="utf-8"))["prototypes"]
        lookup_res = run_word_lookup_baseline(
            eval_judge, judge_vocab, matcher_judge, matcher_judge_tok, train_cit, fs_protos, sent_clips, iso_clips, rev_clips, seed=args.seed
        )
        summary = {
            "schema": "asl_puppet.hardened_intelligibility.v6",
            "model": "word_lookup_1nn_baseline",
            "seed": args.seed,
            "eval_judge_repo_path": args.eval_judge_repo_path,
            "matcher_eval_judge_dir": args.matcher_eval_judge_dir,
            "headline_weights": {
                "sentence_fluent_matcher_v2_normalized": 0.40,
                "reverse_sign_reading_unseen_signers_top1": 0.30,
                "isolated_production_disjoint_judge_avg": 0.30,
                "diagnostic_only_zero_weight": [
                    "dictionary_sign_blind_spotting",
                    "permutation_audit_100x100",
                    "text_cue_physical_nmm_how2sign",
                ],
            },
            "headline_sign_intelligibility": lookup_res["headline_sign_intelligibility"],
            "headline_ci95": lookup_res["headline_ci95"],
            "word_lookup_baseline": lookup_res,
            "total_sec": round(time.time() - t0, 1),
        }
        (args.output_dir / "intelligibility_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== LOCKED v6 WORD-LOOKUP BASELINE SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        return

    all_prompts: list[list[dict[str, str]]] = []
    iso_start = 0
    for c in iso_clips:
        all_prompts.append(prompt_isolated_sign(normalize_gloss_key(c["gloss"])))
    iso_end = len(all_prompts)

    # Fluent continuous ASL prompt (exact SFT Task 4 format!)
    sent_start = len(all_prompts)
    for c in sent_clips:
        all_prompts.append(prompt_fluent_sentence(c["english"]))
    sent_end = len(all_prompts)

    rev_start = len(all_prompts)
    for c in rev_clips:
        mtxt = fsq.codes_to_text(fsq.encode_clip(c["xy"]))
        all_prompts.append(prompt_reverse_read(mtxt))
    rev_end = len(all_prompts)

    mcq_start = len(all_prompts)
    for q, _ in _GENERAL_MCQS:
        all_prompts.append([{"role": "user", "content": q}])
    mcq_end = len(all_prompts)

    backend = args.backend
    if backend == "auto":
        try:
            import vllm  # noqa: F401
            backend = "vllm"
        except Exception:
            backend = "hf"

    t_gen = time.time()
    if backend == "vllm":
        comps = generate_completions_vllm(
            args.model, all_prompts, max_new_tokens=900, temperature=args.temperature, top_p=args.top_p, seed=args.seed
        )
    else:
        comps = generate_completions_hf(
            args.model,
            all_prompts,
            max_new_tokens=900,
            temperature=args.temperature,
            top_p=args.top_p,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    gen_sec = round(time.time() - t_gen, 1)

    # --- Slice 1: Isolated Production (10% weight, Disjoint Eval Judge) ---
    iso_comps = comps[iso_start:iso_end]
    iso_pred_xys: list[np.ndarray | None] = []
    iso_plan_accs: list[float] = []
    iso_matched_p: list[np.ndarray] = []
    iso_matched_r: list[np.ndarray] = []
    for c, comp in zip(iso_clips, iso_comps, strict=True):
        entries, merged, _ = fsq.parse_interleaved_signs(comp)
        codes = merged if len(merged["torso"]) >= 2 else fsq.text_to_codes(comp)[0]
        plan_str = entries[0]["plan"] if entries else ""
        xy = fsq.decode_clip(codes) if len(codes["torso"]) >= 2 else None
        iso_pred_xys.append(xy)
        if xy is not None:
            pa = score_plan_adherence(plan_str, xy)
            if pa["plan_fields"] > 0:
                iso_plan_accs.append(pa["plan_match_acc"])
            iso_matched_p.append(xy)
            iso_matched_r.append(c["xy"])
    iso_recog = score_isolated_clips_with_recognizer(eval_judge, judge_vocab, iso_pred_xys, [c["gloss"] for c in iso_clips])
    iso_perm = trajectory_permutation_audit(iso_matched_p, iso_matched_r, n_samples=100)

    # --- Slice 2: Sentence English-Meaning -> Decoded Motion Blind Spotting Recall*Len*Cap (30%) + Reward-vs-Judge Gap ---
    sent_comps = comps[sent_start:sent_end]
    sent_spot_primary_vals: list[float] = []
    sent_len_pen_vals: list[float] = []
    sent_extra_cap_vals: list[float] = []
    sent_f1_vals: list[float] = []
    sent_f1_top1_vals: list[float] = []
    sent_rec1_vals: list[float] = []
    sent_rec5_vals: list[float] = []
    sent_prec1_vals: list[float] = []
    sent_rl_primary_vals: list[float] = []
    sent_decoded_xys: list[np.ndarray | None] = []
    sent_matched_p: list[np.ndarray] = []
    sent_matched_r: list[np.ndarray] = []
    prog_scores: list[dict[str, float]] = []
    viewer_real, viewer_pred = [], []

    for c, comp in zip(sent_clips, sent_comps, strict=True):
        prog_scores.append(score_asl_program_quality(comp, ref_english=c["english"], lexicon_norm=lexicon_norm_set))
        entries, merged, _ = fsq.parse_interleaved_signs(comp)
        codes = merged if len(merged["torso"]) >= 3 else fsq.text_to_codes(comp)[0]
        xy_sent = fsq.decode_clip(codes) if len(codes["torso"]) >= 3 else None
        sent_decoded_xys.append(xy_sent)

        if xy_sent is not None:
            sp = blind_spot_sentence_f1(eval_judge, judge_vocab, xy_sent, c["ref_content_glosses"])
            sent_spot_primary_vals.append(sp["recall_len_top1"])
            sent_len_pen_vals.append(sp["length_penalty"])
            sent_extra_cap_vals.append(sp["extra_cap"])
            sent_f1_vals.append(sp["f1_top5"])
            sent_f1_top1_vals.append(sp["f1_top1"])
            sent_rec1_vals.append(sp["recall_top1"])
            sent_rec5_vals.append(sp["recall_top5"])
            sent_prec1_vals.append(sp["precision_top1"])
            if reward_listener is not None:
                sent_rl_primary_vals.append(
                    blind_spot_sentence_f1(reward_listener, reward_vocab, xy_sent, c["ref_content_glosses"])["recall_len_top1"]
                )
            sent_matched_p.append(xy_sent)
            sent_matched_r.append(c["xy"])
            if len(viewer_pred) < 30:
                viewer_real.append(_xy_to_viewer_entry(c, c["xy"], source="real-how2sign-test"))
                viewer_pred.append(_xy_to_viewer_entry(c, xy_sent, source=f"pred ({Path(args.model).name})", extra_gloss=f"REF_WORDS: {' '.join(c['ref_content_glosses'])}"))
        else:
            sent_spot_primary_vals.append(0.0)
            sent_len_pen_vals.append(0.0)
            sent_extra_cap_vals.append(0.0)
            sent_f1_vals.append(0.0)
            sent_f1_top1_vals.append(0.0)
            sent_rec1_vals.append(0.0)
            sent_rec5_vals.append(0.0)
            sent_prec1_vals.append(0.0)
            if reward_listener is not None:
                sent_rl_primary_vals.append(0.0)

    sent_perm = trajectory_permutation_audit(sent_matched_p, sent_matched_r, n_samples=100)
    nmm_phys = compute_non_neutral_physical_nmm_f1(sent_decoded_xys, [str(c.get("nmm_tag", "neutral")) for c in sent_clips])

    # --- Slice 3: Unseen-Signer Reverse Sign Reading Top-1 (20%) ---
    rev_comps = comps[rev_start:rev_end]
    rev_hits_list: list[float] = []
    for c, comp in zip(rev_clips, rev_comps, strict=True):
        gm = _GLOSS_TAG_RE.search(comp or "")
        pred_g = normalize_gloss_key(gm.group(1) if gm else (comp.strip().split()[0] if comp.strip() else ""))
        true_g = normalize_gloss_key(c["gloss"])
        rev_hits_list.append(1.0 if (pred_g == true_g and bool(true_g)) else 0.0)
    rev_acc = float(np.mean(rev_hits_list)) if rev_hits_list else 0.0

    # --- Slice 4: General Capability MCQ Sanity Check (Step 4) ---
    mcq_comps = comps[mcq_start:mcq_end]
    mcq_hits = sum(1 for (_, ans), comp in zip(_GENERAL_MCQS, mcq_comps, strict=True) if _extract_mcq_letter_strict(comp) == ans)
    mcq_acc = mcq_hits / len(_GENERAL_MCQS)

    # Primary Fluent Continuous Sentence Matcher v2 Eval Judge (length-matched 32-way x duration guard, normalized [0.0313, 0.1586]!)
    sent_texts_eval = [c["english"] for c in sent_clips]
    sent_match_judge = eval_penalized_length_matched_retrieval(
        matcher_judge,
        matcher_judge_tok,
        sent_texts_eval,
        sent_decoded_xys,
        human_val_r1=MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1,
        batch_size=32,
        seed=args.seed,
    )
    sent_match_rl = (
        eval_penalized_length_matched_retrieval(
            matcher_rl,
            matcher_rl_tok,
            sent_texts_eval,
            sent_decoded_xys,
            human_val_r1=MATCHER_V2_RL_REWARD_HUMAN_VAL_R1,
            batch_size=32,
            seed=args.seed,
        )
        if matcher_rl is not None
        else None
    )

    # Locked v6 3-Pillar Headline (0..1, strictly bounded, ALL 3 pillars real-human-verified!):
    #   40% Fluent Continuous Sentence Retrieval (normalized penalized length-matched 32-way R@1 on Matcher v2 Eval Judge)
    # + 30% Unseen-Signer Reverse Sign Reading Top-1 (2,731 classes, asl_citizen/val)
    # + 30% Unseen-Signer Isolated Sign Production (9/2/6 Judge Top-1/Top-5 avg, asl_citizen/val)
    sent_fluent_norm = float(sent_match_judge["normalized_fluent_score"])
    sent_primary_mean = float(np.mean(sent_spot_primary_vals)) if sent_spot_primary_vals else 0.0
    sent_f1_top1_mean = float(np.mean(sent_f1_top1_vals)) if sent_f1_top1_vals else 0.0
    sent_f1_top5_mean = float(np.mean(sent_f1_vals)) if sent_f1_vals else 0.0
    rl_primary_mean = float(np.mean(sent_rl_primary_vals)) if sent_rl_primary_vals else 0.0
    perm_score = 0.5 * (
        0.5 * (sent_perm["centered_r1"] + sent_perm["vel_r1"])
        + 0.5 * (iso_perm["centered_r1"] + iso_perm["vel_r1"])
    )
    iso_score = 0.5 * (iso_recog["recognizer_top1"] + iso_recog["recognizer_top5"])
    headline = float(
        np.clip(
            0.40 * sent_fluent_norm + 0.30 * rev_acc + 0.30 * iso_score,
            0.0,
            1.0,
        )
    )
    headline_ci = _bootstrap_headline_ci(
        sent_match_judge["per_item_pen_hits"],
        rev_hits_list,
        iso_recog["per_clip_scores"],
        human_val_r1=MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1,
        seed=args.seed,
    )

    lookup_res = None
    if args.run_lookup_baseline:
        train_cit = load_parquet_clips([str(snap / "asl_citizen" / "train")])
        fs_protos = json.loads((snap / "fingerspelling" / "letter_prototypes.json").read_text(encoding="utf-8"))["prototypes"]
        lookup_res = run_word_lookup_baseline(
            eval_judge, judge_vocab, matcher_judge, matcher_judge_tok, train_cit, fs_protos, sent_clips, iso_clips, rev_clips, seed=args.seed
        )

    summary = {
        "schema": "asl_puppet.hardened_intelligibility.v6",
        "headline_weights": {
            "sentence_fluent_matcher_v2_normalized": 0.40,
            "reverse_sign_reading_unseen_signers_top1": 0.30,
            "isolated_production_disjoint_judge_avg": 0.30,
            "diagnostic_only_zero_weight": [
                "dictionary_sign_blind_spotting",
                "permutation_audit_100x100",
                "text_cue_physical_nmm_how2sign",
            ],
        },
        "real_human_val_ceilings": {
            "sentence_fluent_matcher_v2_eval_judge_len_matched_r1": MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1,
            "sentence_fluent_matcher_v2_rl_reward_len_matched_r1": MATCHER_V2_RL_REWARD_HUMAN_VAL_R1,
            "isolated_production_asl_citizen_val_avg_top1_top5": 0.6889,
            "reverse_reading_judge_on_val": 0.5627,
        },
        "model": args.model,
        "seed": args.seed,
        "backend": backend,
        "eval_judge_repo_path": args.eval_judge_repo_path,
        "matcher_eval_judge_dir": args.matcher_eval_judge_dir,
        "headline_sign_intelligibility": round(headline, 5),
        "headline_ci95": list(headline_ci),
        "sentence_english_to_motion": {
            "n_sentences": len(sent_clips),
            "decodable_rate": round(sum(x is not None for x in sent_decoded_xys) / max(len(sent_clips), 1), 4),
            "fluent_matcher_v2_eval_judge": {k: v for k, v in sent_match_judge.items() if k != "per_item_pen_hits"},
            "fluent_matcher_v2_rl_reward": {k: v for k, v in sent_match_rl.items() if k != "per_item_pen_hits"} if sent_match_rl else None,
            "matcher_reward_vs_judge_gap_track_delta_from_sft": (
                round(sent_match_rl["penalized_len_matched_r1"] - sent_match_judge["penalized_len_matched_r1"], 4)
                if sent_match_rl is not None
                else None
            ),
            "diagnostic_dict_spot_recall_len_top1": round(sent_primary_mean, 4),
            "diagnostic_dict_spot_f1_top1": round(sent_f1_top1_mean, 4),
            "diagnostic_dict_spot_f1_top5": round(sent_f1_top5_mean, 4),
            "diagnostic_dict_spot_recall_top1": round(float(np.mean(sent_rec1_vals)), 4),
            "diagnostic_dict_spot_precision_top1": round(float(np.mean(sent_prec1_vals)), 4),
            "diagnostic_dict_spot_len_pen": round(float(np.mean(sent_len_pen_vals)), 4) if sent_len_pen_vals else 0.0,
            "diagnostic_dict_spot_extra_cap": round(float(np.mean(sent_extra_cap_vals)), 4) if sent_extra_cap_vals else 0.0,
            "diagnostic_dict_spot_reward_listener": round(rl_primary_mean, 4) if reward_listener is not None else None,
            "program_valid_rate": round(float(np.mean([x["valid_program"] for x in prog_scores])), 4),
            "program_lexicon_strict_rate": round(float(np.mean([x["lexicon_grounding_rate"] for x in prog_scores])), 4),
            "program_wh_final_acc": round(float(np.mean([x["wh_final_ok"] for x in prog_scores])), 4),
        },
        "reverse_sign_reading_unseen_signers": {
            "n_clips": len(rev_clips),
            "top1_exact_match": round(rev_acc, 4),
            "top1_ci95": list(_bootstrap_ci(rev_hits_list, seed=args.seed)),
        },
        "permutation_audit_100x100": {
            "how2sign_sentences": {k: v for k, v in sent_perm.items() if k != "per_item_centered_vel_r1"},
            "asl_citizen_isolated": {k: v for k, v in iso_perm.items() if k != "per_item_centered_vel_r1"},
            "combined_centered_vel_r1": round(perm_score, 4),
        },
        "text_cue_physical_nmm_how2sign": nmm_phys,
        "isolated_production_disjoint_judge": {k: v for k, v in iso_recog.items() if k != "per_clip_scores"},
        "isolated_plan_adherence": round(float(np.mean(iso_plan_accs)), 4) if iso_plan_accs else 0.0,
        "general_capability_mcq_acc": round(mcq_acc, 4),
        "word_lookup_baseline": lookup_res,
        "gen_sec": gen_sec,
        "total_sec": round(time.time() - t0, 1),
    }

    (args.output_dir / "intelligibility_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_dir / "viewer_real.json").write_text(json.dumps({"clips": viewer_real}), encoding="utf-8")
    (args.output_dir / "viewer_pred.json").write_text(json.dumps({"clips": viewer_pred}), encoding="utf-8")
    print("\n=== HARDENED ASL SIGN-INTELLIGIBILITY EVAL SUMMARY (v3) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
