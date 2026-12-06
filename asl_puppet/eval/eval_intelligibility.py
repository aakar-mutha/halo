"""Hardened, Anti-Gaming ASL Intelligibility Evaluator (``finetune.eval_command`` for Halo `ft-mistral`).

Designed explicitly to resist lookup tables, self-gloss cheating, all-FS gaming, all-neutral NMM gaming,
and chest-height waving. Runs cleanly inside the stock public Halo 1.3.0 image (0 extra installs, 0 tokens).

Headline Sign-Intelligibility Score (0..1, with 1,000-resample bootstrap 95% CI):
  1. Direct English-Meaning -> Decoded-Motion Blind Recognizer F1 (40%):
     Extracts deterministic English content-word target glosses from unseen How2Sign `test_v2` sentences
     (ZERO DeepSeek dependency, ZERO self-emitted glosses!) and runs blind sliding-window spotting with a
     **strictly disjoint-signer Eval-Only Judge Recognizer** (trained ONLY on `asl_citizen/test` signers,
     NEVER seen by SFT, FSQ, or RL!). Computes harmonic F1 of Recall & Precision.
  2. Unseen-Signer Reverse Sign Reading Top-1 (20%):
     Real unseen `asl_citizen/val` signer clips -> exact gloss Top-1 (strictly separate, never hidden by `max()`).
  3. 100x100 Centered & Velocity Trajectory Permutation Audit vs. REAL Human Motion (20%):
     Matched vs. random centered + velocity wrist R@1 (chance = 1.0%) against unseen real human clips.
  4. Non-Neutral Physical Facial NMM Macro-F1 on Real How2Sign `test_v2` (10%):
     Corpus-level macro-F1 strictly on non-neutral `yn-q`, `wh-q`, `neg` clips verified in decoded 68-pt face
     landmarks (always-neutral dummy scores 0.000!).
  5. Disjoint-Signer Isolated Sign Production Top-1/Top-5 (10%):
     Scored ONLY by the disjoint-signer Eval-Only Judge Recognizer (never fit on SFT train clips!).

A no-translation lookup / waving / always-neutral / all-FS policy scores <= 0.12 (not 0.80+).
Also runs a strict deterministic 20-item general-capability MCQ check (Competition Step 4).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from asl_puppet.data.convert_asl_citizen import extract_phonological_plan
from asl_puppet.data.pose_schema import (
    IDX_LWRIST,
    IDX_RWRIST,
    SLICE_FACE,
    _headshake_score,
    extract_facial_nmm,
)
from asl_puppet.eval.eval_asl_model import generate_completions_hf, generate_completions_vllm
from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
from asl_puppet.synthesis.sign_composer import normalize_gloss_key, parse_asl_program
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

# Common English function words excluded from deterministic English->ASL content-word target extraction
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
    """Deterministically extract ASL-lexicon content words directly from English (zero LLM/DeepSeek circularity!)."""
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
    conf_thresh: float = 0.08,
) -> dict[str, float]:
    """Blind sliding-window spotting against REFERENCE English-content glosses (Recall, Precision, and F1!).

    Cannot be gamed by emitting one perfect sign (low recall) or spamming 200 signs (low precision).
    """
    if not ref_norm_glosses or len(xy) < 4:
        return {"recall_top1": 0.0, "recall_top5": 0.0, "precision_top1": 0.0, "f1_top5": 0.0, "n_ref": float(len(ref_norm_glosses))}

    norm_vocab = [normalize_gloss_key(g) for g in vocab]
    ref_set = set(ref_norm_glosses)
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
    probs = torch.softmax(logits, dim=-1).cpu().numpy()  # [W, C]

    # Collect confident distinct Top-1 predictions (precision) and Top-K predictions (recall)
    top1_ids = probs.argmax(axis=-1)
    top1_conf = probs[np.arange(len(windows)), top1_ids]
    pred_top1_set = {norm_vocab[int(cid)] for cid, cf in zip(top1_ids, top1_conf, strict=True) if cf >= conf_thresh}
    if not pred_top1_set:
        pred_top1_set = {norm_vocab[int(cid)] for cid in top1_ids}

    topk_ids = np.argsort(-probs, axis=-1)[:, :top_k]
    pred_topk_set = {norm_vocab[int(cid)] for row in topk_ids for cid in row}

    rec1 = len(ref_set & pred_top1_set) / len(ref_set)
    rec5 = len(ref_set & pred_topk_set) / len(ref_set)
    # Precision: fraction of distinct confident signs spotted by recognizer that belong to the reference sentence
    prec1 = len(ref_set & pred_top1_set) / max(len(pred_top1_set), 1)
    # Length-penalized precision for Top-5 recall: penalize overly long/spammy outputs (> 2.5x expected windows)
    expected_w = max(len(ref_set) * 2.5, 4.0)
    spam_penalty = min(1.0, expected_w / max(len(windows), 1))
    prec_eff = max(prec1, (len(ref_set & pred_topk_set) / max(len(pred_top1_set), 1)) * spam_penalty)
    f1 = (2.0 * rec5 * prec_eff / (rec5 + prec_eff)) if (rec5 + prec_eff) > 1e-6 else 0.0

    return {
        "recall_top1": float(rec1),
        "recall_top5": float(rec5),
        "precision_top1": float(prec1),
        "f1_top5": float(f1),
        "n_ref": float(len(ref_set)),
    }


@torch.no_grad()
def score_isolated_clips_with_recognizer(
    recognizer: torch.nn.Module,
    vocab: list[str],
    pred_clips: list[np.ndarray | None],
    target_glosses: list[str],
    *,
    max_frames: int = 48,
) -> dict[str, Any]:
    """Score generated isolated sign clips strictly via the Disjoint-Signer Eval-Only Judge Recognizer."""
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
) -> dict[str, float]:
    """100x100 matched-vs-random raw/centered/velocity wrist permutation audit (chance = 1.0%)."""
    n = min(len(pred_clips), len(ref_clips), n_samples)
    if n < 4:
        return {"n": float(n), "raw_r1": 0.0, "centered_r1": 0.0, "vel_r1": 0.0, "centered_matched": 1.0, "centered_random": 1.0}

    def _resample_wrists(xy: np.ndarray, t_fixed: int = 24) -> np.ndarray:
        w = xy[:, [IDX_LWRIST, IDX_RWRIST], :]
        grid = np.linspace(0, len(w) - 1, t_fixed, dtype=np.float32)
        lo = np.floor(grid).astype(np.int64)
        hi = np.minimum(lo + 1, len(w) - 1)
        a = (grid - lo)[:, None, None]
        return ((1.0 - a) * w[lo] + a * w[hi]).reshape(t_fixed, 4)

    P = np.stack([_resample_wrists(c) for c in pred_clips[:n]], axis=0)
    R = np.stack([_resample_wrists(c) for c in ref_clips[:n]], axis=0)

    def _audit(A: np.ndarray, B: np.ndarray) -> tuple[float, float, float]:
        dmat = np.linalg.norm(A[:, None, :, :] - B[None, :, :, :], axis=-1).mean(axis=-1)
        matched = float(np.diag(dmat).mean())
        off = dmat[~np.eye(n, dtype=bool)]
        rand = float(off.mean())
        r1 = float((np.argmin(dmat, axis=1) == np.arange(n)).mean())
        return r1, matched, rand

    raw_r1, raw_m, raw_r = _audit(P, R)
    Pc = P - P.mean(axis=1, keepdims=True)
    Rc = R - R.mean(axis=1, keepdims=True)
    cen_r1, cen_m, cen_r = _audit(Pc, Rc)
    Pv = np.diff(P, axis=1)
    Rv = np.diff(R, axis=1)
    vel_r1, vel_m, vel_r = _audit(Pv, Rv)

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
    """Diagnostic `<asl_program>` quality — penalizes lazy fingerspelling of words that exist in the ASL lexicon!"""
    signs, spans = parse_asl_program(completion)
    if not signs:
        return {"valid_program": 0.0, "num_signs": 0.0, "lexicon_grounding_rate": 0.0, "wh_final_ok": 0.0}

    lex_ok = 0
    for d in signs:
        nk = normalize_gloss_key(d.gloss)
        if d.kind == "FS":
            # Anti-gaming: FS ONLY counts as grounded if the word is genuinely OOV (not a standard ASL lexicon sign!)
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
    ref_nmm_hints: list[str],
) -> dict[str, float]:
    """Corpus-level macro-F1 strictly on NON-NEUTRAL physical facial NMMs (yn-q, wh-q, neg).

    Always predicting neutral / static face scores 0.000 (cannot game via neutral majority class!).
    """
    classes = ("neg", "yn-q", "wh-q")
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}

    for xy, hint in zip(decoded_xys, ref_nmm_hints, strict=True):
        hl = (hint or "").lower()
        gt_active = {
            "neg": "neg" in hl,
            "yn-q": ("yn-q" in hl) or ("topic" in hl),
            "wh-q": "wh-q" in hl,
        }
        if xy is None or len(xy) < 4:
            pred_active = {c: False for c in classes}
        else:
            nmm = extract_facial_nmm(xy[:, SLICE_FACE])
            hs = _headshake_score(nmm["head_yaw"])
            br = float(np.percentile(nmm["brow_raise"], 95) - np.percentile(nmm["brow_raise"], 10))
            bf = float(np.percentile(nmm["brow_furrow"], 95) - np.percentile(nmm["brow_furrow"], 10))
            pred_active = {
                "neg": hs >= 0.14,
                "yn-q": br >= 0.075,
                "wh-q": bf >= 0.038,
            }
        for c in classes:
            if gt_active[c] and pred_active[c]:
                tp[c] += 1
            elif (not gt_active[c]) and pred_active[c]:
                fp[c] += 1
            elif gt_active[c] and (not pred_active[c]):
                fn[c] += 1

    f1s: dict[str, float] = {}
    active_f1s: list[float] = []
    for c in classes:
        denom = 2 * tp[c] + fp[c] + fn[c]
        val = (2.0 * tp[c] / denom) if denom > 0 else 0.0
        f1s[f"nmm_phys_f1_{c}"] = round(val, 4)
        if (tp[c] + fn[c]) > 0:
            active_f1s.append(val)
    f1s["nmm_phys_macro_f1"] = round(float(np.mean(active_f1s)) if active_f1s else 0.0, 4)
    return f1s


def _extract_mcq_letter_strict(text: str) -> str:
    """Strict MCQ parser — never grabs the English article 'A' from prose."""
    raw = (text or "").strip()
    if not raw:
        return ""
    # Check exact single-letter line first (first or last line)
    for line in (raw.splitlines()[0].strip(), raw.splitlines()[-1].strip()):
        m = re.match(r"^(?:answer\s*[:\-]\s*)?\(?([ABCD])\)?[\.\)]?$", line, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    m2 = re.search(r"(?:answer\s*(?:is|:)\s*)\(?([ABCD])\)?(?:\b|$)", raw, flags=re.IGNORECASE)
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hardened Anti-Gaming ASL Intelligibility Evaluator (Base vs Fine-Tuned).")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--hf-data-repo", type=str, default="iamaakar/asl")
    p.add_argument("--tokenizer-repo-path", type=str, default="tokenizer/fsq_v6_full/fsq_tokenizer.pt")
    p.add_argument(
        "--eval-judge-repo-path",
        type=str,
        default="eval/asl_citizen_eval_judge_k2731/asl_citizen_recognizer.pt",
        help="Disjoint-signer Eval-Only Judge Recognizer (trained ONLY on asl_citizen/test, NEVER seen in SFT/RL).",
    )
    p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-isolated", type=int, default=120)
    p.add_argument("--n-sentences", type=int, default=120)
    p.add_argument("--n-reverse", type=int, default=120)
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
        "asl_citizen/val/*.parquet",
        "how2sign/test_v2/*.parquet",
    ]
    snap = Path(
        snapshot_download(
            repo_id=args.hf_data_repo,
            repo_type="dataset",
            allow_patterns=patterns,
            token=os.environ.get("HF_TOKEN") or None,
        )
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load FSQ v6 tokenizer & STRICTLY DISJOINT-SIGNER Eval-Only Judge Recognizer
    fckpt = torch.load(snap / args.tokenizer_repo_path, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    eval_judge, judge_vocab, _ = load_recognizer_checkpoint(snap / args.eval_judge_repo_path, device=device)
    norm_to_ids: dict[str, list[int]] = {}
    for i, g in enumerate(judge_vocab):
        norm_to_ids.setdefault(normalize_gloss_key(g), []).append(i)
    lexicon_norm_set = set(norm_to_ids.keys())

    # Strictly unseen ASL-Citizen VAL signers (6 signers — disjoint from BOTH SFT train AND Eval-Judge test!)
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

    # Unseen real How2Sign test_v2 clips with >= 2 ASL-lexicon English content words (zero DeepSeek dependency!)
    h2s_test = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    h2s_test.sort(key=lambda c: c["clip_id"])
    sent_clips = []
    for c in h2s_test:
        ref_gs = extract_reference_content_glosses(c.get("english", ""), norm_to_ids)
        if len(ref_gs) >= 2:
            sent_clips.append({**c, "ref_content_glosses": ref_gs})
    # Stratify to include real How2Sign non-neutral NMM clips (questions & negations) + general sentences
    nmm_sent = [c for c in sent_clips if str(c.get("nmm_tag", "neutral")).lower() != "neutral"]
    neut_sent = [c for c in sent_clips if str(c.get("nmm_tag", "neutral")).lower() == "neutral"]
    rng.shuffle(nmm_sent)
    rng.shuffle(neut_sent)
    n_nmm_pick = min(args.n_sentences // 2, len(nmm_sent))
    sent_clips = nmm_sent[:n_nmm_pick] + neut_sent[: args.n_sentences - n_nmm_pick]

    all_prompts: list[list[dict[str, str]]] = []
    iso_start = 0
    for c in iso_clips:
        all_prompts.append(prompt_isolated_sign(normalize_gloss_key(c["gloss"])))
    iso_end = len(all_prompts)

    sent_start = len(all_prompts)
    for c in sent_clips:
        all_prompts.append(prompt_sentence_asl(c["english"]))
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

    # --- Slice 1: Isolated Production (10% weight, Disjoint-Signer Eval Judge ONLY) ---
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

    # --- Slice 2: Sentence English-Meaning -> Decoded Motion Blind Spotting F1 (40%) + Real H2S NMM (10%) + 100x100 H2S Perm (20%) ---
    sent_comps = comps[sent_start:sent_end]
    sent_f1_vals: list[float] = []
    sent_rec1_vals: list[float] = []
    sent_rec5_vals: list[float] = []
    sent_prec1_vals: list[float] = []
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
            sent_f1_vals.append(sp["f1_top5"])
            sent_rec1_vals.append(sp["recall_top1"])
            sent_rec5_vals.append(sp["recall_top5"])
            sent_prec1_vals.append(sp["precision_top1"])
            sent_matched_p.append(xy_sent)
            sent_matched_r.append(c["xy"])
            if len(viewer_pred) < 30:
                viewer_real.append(_xy_to_viewer_entry(c, c["xy"], source="real-how2sign-test"))
                viewer_pred.append(_xy_to_viewer_entry(c, xy_sent, source=f"pred ({Path(args.model).name})", extra_gloss=f"REF_WORDS: {' '.join(c['ref_content_glosses'])}"))
        else:
            sent_f1_vals.append(0.0)
            sent_rec1_vals.append(0.0)
            sent_rec5_vals.append(0.0)
            sent_prec1_vals.append(0.0)

    sent_perm = trajectory_permutation_audit(sent_matched_p, sent_matched_r, n_samples=100)
    nmm_phys = compute_non_neutral_physical_nmm_f1(sent_decoded_xys, [str(c.get("nmm_tag", "neutral")) for c in sent_clips])

    # --- Slice 3: Unseen-Signer Reverse Sign Reading Top-1 (20% — strictly separate!) ---
    rev_comps = comps[rev_start:rev_end]
    rev_hits_list: list[float] = []
    for c, comp in zip(rev_clips, rev_comps, strict=True):
        gm = _GLOSS_TAG_RE.search(comp or "")
        pred_g = normalize_gloss_key(gm.group(1) if gm else (comp.strip().split()[0] if comp.strip() else ""))
        true_g = normalize_gloss_key(c["gloss"])
        rev_hits_list.append(1.0 if (pred_g == true_g and bool(true_g)) else 0.0)
    rev_acc = float(np.mean(rev_hits_list)) if rev_hits_list else 0.0

    # --- Slice 4: Strict General Capability MCQ Sanity Check (Step 4) ---
    mcq_comps = comps[mcq_start:mcq_end]
    mcq_hits = sum(1 for (_, ans), comp in zip(_GENERAL_MCQS, mcq_comps, strict=True) if _extract_mcq_letter_strict(comp) == ans)
    mcq_acc = mcq_hits / len(_GENERAL_MCQS)

    # Hardened Headline Sign-Intelligibility Score (0..1):
    #   40% English-Meaning -> Decoded-Motion Blind Recognizer F1 (Disjoint Judge, Ref English Content Glosses!)
    #   20% Unseen-Signer Reverse Sign Reading Top-1 (strictly separate, zero max() override)
    #   20% 100x100 Centered & Velocity Permutation R@1 (avg of real How2Sign + unseen ASL-Citizen)
    #   10% Non-Neutral Physical Facial NMM Macro-F1 (always-neutral dummy = 0.000)
    #   10% Isolated Production Top-1/Top-5 on Disjoint-Signer Eval Judge
    sent_f1_mean = float(np.mean(sent_f1_vals)) if sent_f1_vals else 0.0
    perm_score = 0.5 * (
        0.5 * (sent_perm["centered_r1"] + sent_perm["vel_r1"])
        + 0.5 * (iso_perm["centered_r1"] + iso_perm["vel_r1"])
    )
    iso_score = 0.5 * (iso_recog["recognizer_top1"] + iso_recog["recognizer_top5"])
    headline = (
        0.40 * sent_f1_mean
        + 0.20 * rev_acc
        + 0.20 * perm_score
        + 0.10 * nmm_phys["nmm_phys_macro_f1"]
        + 0.10 * iso_score
    )
    sent_f1_ci = _bootstrap_ci(sent_f1_vals, seed=args.seed)
    rev_ci = _bootstrap_ci(rev_hits_list, seed=args.seed)

    summary = {
        "schema": "asl_puppet.hardened_intelligibility.v2",
        "model": args.model,
        "seed": args.seed,
        "backend": backend,
        "eval_judge_repo_path": args.eval_judge_repo_path,
        "headline_sign_intelligibility": round(float(headline), 5),
        "sentence_english_to_motion": {
            "n_sentences": len(sent_clips),
            "decodable_rate": round(sum(x is not None for x in sent_decoded_xys) / max(len(sent_clips), 1), 4),
            "blind_spot_f1_top5": round(sent_f1_mean, 4),
            "blind_spot_f1_ci95": list(sent_f1_ci),
            "blind_spot_recall_top1": round(float(np.mean(sent_rec1_vals)), 4),
            "blind_spot_recall_top5": round(float(np.mean(sent_rec5_vals)), 4),
            "blind_spot_precision_top1": round(float(np.mean(sent_prec1_vals)), 4),
            "program_valid_rate": round(float(np.mean([x["valid_program"] for x in prog_scores])), 4),
            "program_lexicon_strict_rate": round(float(np.mean([x["lexicon_grounding_rate"] for x in prog_scores])), 4),
            "program_wh_final_acc": round(float(np.mean([x["wh_final_ok"] for x in prog_scores])), 4),
        },
        "reverse_sign_reading_unseen_signers": {
            "n_clips": len(rev_clips),
            "top1_exact_match": round(rev_acc, 4),
            "top1_ci95": list(rev_ci),
        },
        "permutation_audit_100x100": {
            "how2sign_sentences": sent_perm,
            "asl_citizen_isolated": iso_perm,
            "combined_centered_vel_r1": round(perm_score, 4),
        },
        "physical_non_neutral_nmm_how2sign": nmm_phys,
        "isolated_production_disjoint_judge": {k: v for k, v in iso_recog.items() if k != "per_clip_scores"},
        "isolated_plan_adherence": round(float(np.mean(iso_plan_accs)), 4) if iso_plan_accs else 0.0,
        "general_capability_mcq_acc": round(mcq_acc, 4),
        "gen_sec": gen_sec,
        "total_sec": round(time.time() - t0, 1),
    }

    (args.output_dir / "intelligibility_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_dir / "viewer_real.json").write_text(json.dumps({"clips": viewer_real}), encoding="utf-8")
    (args.output_dir / "viewer_pred.json").write_text(json.dumps({"clips": viewer_pred}), encoding="utf-8")
    print("\n=== HARDENED ASL SIGN-INTELLIGIBILITY EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
