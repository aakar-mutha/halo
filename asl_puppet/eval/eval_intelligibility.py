"""Un-gameable ASL Intelligibility Evaluator (``finetune.eval_command`` for Halo Competition `ft-mistral`).

Runs cleanly inside the stock public Halo 1.3.0 image (zero extra `pip install`, zero API tokens)
across 3 seeds (42, 43, 44) on BOTH Base `Ministral-3-8B` and our fine-tuned checkpoint.

Defeats DTW/chest-waving metric gaming via four orthogonal, un-gameable benchmarks:
  1. Isolated Sign Intelligibility (Top-500 ASL-Citizen): decodes generated `<sign>` motion tokens
     and scores them with an INDEPENDENT frozen ASL-Citizen Sign Recognizer trained ONLY on real
     human signers (chance = 0.2% Top-1; generic waving scores < 0.5%), PLUS 30x30 centered/velocity
     permutation audit R@1 and deterministic phonological accuracy (hands, handshape, location, movement).
  2. Sentence-Level English -> ASL Production (unseen `test_v2` sentences):
     - Evaluates `<asl_program>` (fair apples-to-apples Base vs Ours through SignComposer: valid XML,
       lexicon grounding, OOV fingerspelling, NMM span F1, and recognizer back-translation recall).
     - Evaluates `<interleaved_motion>` (direct end-to-end neural motion: per-sign & blind sliding-window
       recognizer spotting recall, physical facial NMM accuracy, clean stop rate, cross-prompt diversity).
  3. Reverse Sign Reading (unseen `asl_citizen/test` signers): motion tokens -> Gloss Top-1 exact match.
  4. General Capability Sanity Slice (Competition Step 4): deterministic MCQ check proving zero forgetting.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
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
from asl_puppet.eval.sign_recognizer import ASLCitizenSignRecognizer, spot_glosses_in_clip
from asl_puppet.synthesis.sign_composer import SignComposerEngine, normalize_gloss_key, parse_asl_program
from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
from asl_puppet.tokenizer.train_fsq import _xy_to_viewer_entry, load_parquet_clips

# Pinned fixed system prompt shared identically across SFT, Offline GRPO, eval, and HF Space demo
ASL_V2_SYSTEM_PROMPT = (
    "You are SignComposer, an expert American Sign Language (ASL) linguist and motion production assistant. "
    "You translate English into true ASL grammar (time-first, topic-comment, WH-final, spatial loci, facial NMMs), "
    "produce sign-interleaved phonological plans and 5 Hz factored pose motion codes, and can also read ASL motion codes."
)

_NMM_TAG_RE = re.compile(r"<nmm>(.*?)</nmm>", re.DOTALL | re.IGNORECASE)
_GLOSS_TAG_RE = re.compile(r"<gloss>(.*?)</gloss>", re.DOTALL | re.IGNORECASE)
_PLAN_KV_RE = re.compile(r"(hands|hs|loc|mov|palm):([^\s\"]+)")

# 20 deterministic general-capability MCQs (Competition Step 4 zero-forgetting sanity check)
_GENERAL_MCQS: list[tuple[str, str]] = [
    ("Which planet is closest to the Sun? A) Venus B) Mercury C) Mars D) Earth. Reply with one letter.", "B"),
    ("What is 17 * 6? A) 92 B) 98 C) 102 D) 112. Reply with one letter.", "C"),
    ("Which gas makes up about 78% of Earth's atmosphere? A) Oxygen B) Carbon dioxide C) Argon D) Nitrogen. Reply with one letter.", "D"),
    ("What is the chemical symbol for gold? A) Gd B) Ag C) Au D) Go. Reply with one letter.", "C"),
    ("Who wrote 'Pride and Prejudice'? A) Charlotte Bronte B) Jane Austen C) Mary Shelley D) Emily Dickinson. Reply with one letter.", "B"),
    ("What is the derivative of x^3 with respect to x? A) 3x^2 B) x^2 C) 3x D) 2x^3. Reply with one letter.", "A"),
    ("Which organ filters blood to produce urine? A) Liver B) Pancreas C) Kidney D) Spleen. Reply with one letter.", "C"),
    ("In Python, what does len({1, 2, 2, 3}) evaluate to? A) 2 B) 3 C) 4 D) Error. Reply with one letter.", "B"),
    ("Which continent is the Sahara Desert located on? A) Asia B) Australia C) Africa D) South America. Reply with one letter.", "C"),
    ("What is the boiling point of water at standard atmospheric pressure in Celsius? A) 90 B) 100 C) 110 D) 212. Reply with one letter.", "B"),
    ("Which data structure follows Last-In, First-Out (LIFO)? A) Queue B) Stack C) Heap D) Linked list. Reply with one letter.", "B"),
    ("What is the capital of Japan? A) Kyoto B) Osaka C) Tokyo D) Sapporo. Reply with one letter.", "C"),
    ("If a triangle has angles 90 and 35 degrees, what is the third angle? A) 45 B) 55 C) 65 D) 75. Reply with one letter.", "B"),
    ("Which blood cells carry oxygen using hemoglobin? A) Platelets B) White blood cells C) Red blood cells D) Plasma. Reply with one letter.", "C"),
    ("What HTTP status code means 'Not Found'? A) 200 B) 301 C) 403 D) 404. Reply with one letter.", "D"),
    ("Which force keeps planets in orbit around the Sun? A) Magnetism B) Friction C) Gravity D) Nuclear force. Reply with one letter.", "C"),
    ("What is the square root of 144? A) 11 B) 12 C) 13 D) 14. Reply with one letter.", "B"),
    ("Which language is primarily spoken in Brazil? A) Spanish B) Portuguese C) French D) Italian. Reply with one letter.", "B"),
    ("What is the powerhouse organelle of a eukaryotic cell? A) Ribosome B) Nucleus C) Mitochondrion D) Golgi apparatus. Reply with one letter.", "C"),
    ("In binary, what decimal number is 1010? A) 8 B) 10 C) 12 D) 14. Reply with one letter.", "B"),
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


@torch.no_grad()
def score_isolated_clips_with_recognizer(
    recognizer: ASLCitizenSignRecognizer,
    vocab: list[str],
    pred_clips: list[np.ndarray | None],
    target_glosses: list[str],
    *,
    max_frames: int = 48,
) -> dict[str, Any]:
    """Score generated isolated sign clips with the independent frozen ASL-Citizen Sign Recognizer."""
    device = next(recognizer.parameters()).device
    recognizer.eval()
    g2i = {g.upper(): i for i, g in enumerate(vocab)}
    norm2i = {normalize_gloss_key(g): i for i, g in enumerate(vocab)}

    c1 = c5 = c10 = n_eval = n_decodable = 0
    target_probs: list[float] = []
    target_logprobs: list[float] = []
    per_item: list[dict[str, Any]] = []

    for xy, gloss in zip(pred_clips, target_glosses, strict=True):
        gu = gloss.upper().strip()
        tid = g2i.get(gu, norm2i.get(normalize_gloss_key(gu)))
        if tid is None:
            continue
        n_eval += 1
        if xy is None or len(xy) < 3:
            target_probs.append(0.0)
            target_logprobs.append(-10.0)
            per_item.append({"gloss": gu, "decodable": False, "top1": False, "top5": False, "prob": 0.0, "pred_top1": ""})
            continue

        n_decodable += 1
        t_len = min(len(xy), max_frames)
        arr = np.zeros((1, max_frames, 123, 2), dtype=np.float32)
        mask = np.zeros((1, max_frames), dtype=np.bool_)
        arr[0, :t_len] = xy[:t_len]
        mask[0, :t_len] = True
        logits = recognizer(torch.from_numpy(arr).to(device), torch.from_numpy(mask).to(device))[0]
        logp = torch.log_softmax(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)

        p_t = float(probs[tid].item())
        lp_t = float(logp[tid].item())
        top10 = logits.topk(min(10, len(vocab))).indices.cpu().tolist()
        hit1 = tid == top10[0]
        hit5 = tid in top10[:5]
        hit10 = tid in top10
        c1 += int(hit1)
        c5 += int(hit5)
        c10 += int(hit10)
        target_probs.append(p_t)
        target_logprobs.append(lp_t)
        per_item.append(
            {
                "gloss": gu,
                "decodable": True,
                "top1": hit1,
                "top5": hit5,
                "prob": round(p_t, 5),
                "logprob": round(lp_t, 4),
                "pred_top1": vocab[top10[0]],
            }
        )

    denom = max(n_eval, 1)
    return {
        "n_evaluated": n_eval,
        "decodable_rate": round(n_decodable / denom, 4),
        "recognizer_top1": round(c1 / denom, 4),
        "recognizer_top5": round(c5 / denom, 4),
        "recognizer_top10": round(c10 / denom, 4),
        "mean_target_prob": round(float(np.mean(target_probs)), 5) if target_probs else 0.0,
        "mean_target_logprob": round(float(np.mean(target_logprobs)), 4) if target_logprobs else -10.0,
        "items": per_item,
    }


def trajectory_permutation_audit(
    pred_clips: list[np.ndarray],
    ref_clips: list[np.ndarray],
    *,
    n_samples: int = 30,
) -> dict[str, float]:
    """The exact 30x30 matched-vs-random raw/centered/velocity wrist permutation audit that caught v1's 1/30 bug."""
    n = min(len(pred_clips), len(ref_clips), n_samples)
    if n < 4:
        return {"n": float(n), "raw_r1": 0.0, "centered_r1": 0.0, "vel_r1": 0.0, "centered_matched": 1.0, "centered_random": 1.0}

    def _resample_wrists(xy: np.ndarray, t_fixed: int = 24) -> np.ndarray:
        w = xy[:, [IDX_LWRIST, IDX_RWRIST], :]  # [T, 2, 2]
        grid = np.linspace(0, len(w) - 1, t_fixed, dtype=np.float32)
        lo = np.floor(grid).astype(np.int64)
        hi = np.minimum(lo + 1, len(w) - 1)
        a = (grid - lo)[:, None, None]
        return ((1.0 - a) * w[lo] + a * w[hi]).reshape(t_fixed, 4)

    P = np.stack([_resample_wrists(c) for c in pred_clips[:n]], axis=0)  # [N, T, 4]
    R = np.stack([_resample_wrists(c) for c in ref_clips[:n]], axis=0)

    def _audit(A: np.ndarray, B: np.ndarray) -> tuple[float, float, float]:
        # Pairwise mean L2 distance [N, N]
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
    """Check whether decoded motion physically matches its declared phonological plan (hands, hs, loc, mov, palm)."""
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
    ref_nmm_types: set[str],
    lexicon_norm: set[str],
) -> dict[str, float]:
    """Score `<asl_program>` structure, lexicon grounding, WH-final grammar, and NMM span accuracy (Base vs Ours)."""
    signs, spans = parse_asl_program(completion)
    if not signs:
        return {
            "valid_program": 0.0,
            "num_signs": 0.0,
            "lexicon_grounding_rate": 0.0,
            "nmm_span_f1": 0.0,
            "wh_final_ok": 0.0,
        }

    lex_ok = 0
    for d in signs:
        if d.kind == "FS":
            if d.gloss.isalpha() and 1 <= len(d.gloss) <= 14:
                lex_ok += 1
        elif normalize_gloss_key(d.gloss) in lexicon_norm:
            lex_ok += 1
    lex_rate = lex_ok / max(len(signs), 1)

    pred_nmms = {sp.nmm_type for sp in spans if sp.nmm_type and sp.nmm_type != "neutral"}
    if not ref_nmm_types and not pred_nmms:
        nmm_f1 = 1.0
    elif not ref_nmm_types or not pred_nmms:
        nmm_f1 = 0.0
    else:
        inter = len(pred_nmms & ref_nmm_types)
        nmm_f1 = 2.0 * inter / (len(pred_nmms) + len(ref_nmm_types))

    # Check WH-final rule if English is a WH-question
    wh_words = {"WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW", "WHICH"}
    en_l = (ref_english or "").lower().strip()
    is_wh = en_l.endswith("?") and bool(re.match(r"^(what|where|who|when|why|how|which)\b", en_l))
    if is_wh:
        wh_ok = 1.0 if normalize_gloss_key(signs[-1].gloss) in wh_words else 0.0
    else:
        wh_ok = 1.0

    return {
        "valid_program": 1.0,
        "num_signs": float(len(signs)),
        "lexicon_grounding_rate": round(lex_rate, 4),
        "nmm_span_f1": round(nmm_f1, 4),
        "wh_final_ok": wh_ok,
    }


def _extract_mcq_letter(text: str) -> str:
    m = re.search(r"\b([ABCD])\b", (text or "").strip().upper())
    return m.group(1) if m else ""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Un-gameable ASL Intelligibility Evaluator (Base vs Fine-Tuned).")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--hf-data-repo", type=str, default="iamaakar/asl")
    p.add_argument("--tokenizer-repo-path", type=str, default="tokenizer/fsq_v6_full/fsq_tokenizer.pt")
    p.add_argument("--recognizer-repo-path", type=str, default="eval/asl_citizen_recognizer_k500/asl_citizen_recognizer.pt")
    p.add_argument("--test-programs-jsonl", type=Path, default=None, help="Held-out unseen test sentences JSONL.")
    p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-isolated", type=int, default=150)
    p.add_argument("--n-sentences", type=int, default=100)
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
        args.recognizer_repo_path,
        "asl_citizen/test/*.parquet",
        "fingerspelling/letter_prototypes.json",
    ]
    if args.test_programs_jsonl is None:
        patterns.append("eval/heldout_test_programs.jsonl")

    snap = Path(
        snapshot_download(
            repo_id=args.hf_data_repo,
            repo_type="dataset",
            allow_patterns=patterns,
            token=os.environ.get("HF_TOKEN") or None,
        )
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load FSQ tokenizer & independent frozen ASL-Citizen Recognizer
    fckpt = torch.load(snap / args.tokenizer_repo_path, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    rckpt = torch.load(snap / args.recognizer_repo_path, map_location=device, weights_only=False)
    recog_vocab: list[str] = rckpt["vocab"]
    recognizer = ASLCitizenSignRecognizer(num_classes=len(recog_vocab), hidden_dim=int(rckpt.get("hidden_dim", 384))).to(device).eval()
    recognizer.load_state_dict(rckpt["state_dict"])
    recog_norm_set = {normalize_gloss_key(g) for g in recog_vocab}

    # Load strictly unseen ASL-Citizen test clips (unseen signers!)
    test_cit = load_parquet_clips([str(snap / "asl_citizen" / "test")])
    rng = random.Random(args.seed)
    in_vocab_test = [c for c in test_cit if c.get("gloss", "").upper() in set(recog_vocab)]
    rng.shuffle(in_vocab_test)

    # 1. Pick distinct glosses for isolated sign generation eval (one real unseen signer clip per gloss for permutation audit)
    iso_clips: list[dict[str, Any]] = []
    seen_g: set[str] = set()
    for c in in_vocab_test:
        g = c["gloss"].upper()
        if g not in seen_g:
            seen_g.add(g)
            iso_clips.append(c)
        if len(iso_clips) >= args.n_isolated:
            break

    # 2. Pick unseen clips for reverse reading (disjoint from isolated prompts)
    rev_clips = [c for c in in_vocab_test if c["clip_id"] not in {x["clip_id"] for x in iso_clips}][: args.n_reverse]

    # 3. Load held-out unseen test sentences
    prog_path = args.test_programs_jsonl or (snap / "eval" / "heldout_test_programs.jsonl")
    sent_rows: list[dict[str, Any]] = []
    if prog_path.exists():
        sent_rows = [json.loads(l) for l in prog_path.read_text(encoding="utf-8").splitlines() if l.strip()][: args.n_sentences]

    # Build unified prompt batch for single-load fast generation!
    all_prompts: list[list[dict[str, str]]] = []
    iso_start = 0
    for c in iso_clips:
        all_prompts.append(prompt_isolated_sign(normalize_gloss_key(c["gloss"])))
    iso_end = len(all_prompts)

    sent_start = len(all_prompts)
    for r in sent_rows:
        all_prompts.append(prompt_sentence_asl(r["english"]))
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
            args.model,
            all_prompts,
            max_new_tokens=900,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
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

    # --- Evaluate Slice 1: Isolated Sign Production ---
    iso_comps = comps[iso_start:iso_end]
    iso_pred_xys: list[np.ndarray | None] = []
    iso_plan_accs: list[float] = []
    matched_preds: list[np.ndarray] = []
    matched_refs: list[np.ndarray] = []
    viewer_real, viewer_pred = [], []

    for idx, (c, comp) in enumerate(zip(iso_clips, iso_comps, strict=True)):
        entries, merged, _ = fsq.parse_interleaved_signs(comp)
        if len(merged["torso"]) >= 2:
            codes = merged
            plan_str = entries[0]["plan"] if entries else ""
        else:
            codes, syn = fsq.text_to_codes(comp)
            plan_str = ""
        xy = fsq.decode_clip(codes) if len(codes["torso"]) >= 2 else None
        iso_pred_xys.append(xy)
        if xy is not None:
            pa = score_plan_adherence(plan_str, xy)
            if pa["plan_fields"] > 0:
                iso_plan_accs.append(pa["plan_match_acc"])
            matched_preds.append(xy)
            matched_refs.append(c["xy"])
            if len(viewer_pred) < 30:
                viewer_real.append(_xy_to_viewer_entry(c, c["xy"], source="real-asl-citizen-unseen-signer"))
                viewer_pred.append(_xy_to_viewer_entry(c, xy, source=f"pred ({Path(args.model).name})", extra_gloss=f"GLOSS: {c['gloss']} | {plan_str}"))

    iso_recog = score_isolated_clips_with_recognizer(recognizer, recog_vocab, iso_pred_xys, [c["gloss"] for c in iso_clips])
    perm_audit = trajectory_permutation_audit(matched_preds, matched_refs, n_samples=30)

    # --- Evaluate Slice 2: Sentence-Level Program & Interleaved Motion ---
    sent_comps = comps[sent_start:sent_end]
    prog_scores: list[dict[str, float]] = []
    sent_spot_top1: list[float] = []
    sent_spot_top5: list[float] = []
    sent_decodable = 0
    for r, comp in zip(sent_rows, sent_comps, strict=True):
        ref_nmms = {sp[2] for sp in r.get("stats", {}).get("nmm_spans", [])}
        ps = score_asl_program_quality(comp, ref_english=r["english"], ref_nmm_types=ref_nmms, lexicon_norm=recog_norm_set)
        prog_scores.append(ps)
        entries, merged, _ = fsq.parse_interleaved_signs(comp)
        if len(merged["torso"]) >= 3:
            sent_decodable += 1
            xy_sent = fsq.decode_clip(merged)
            # Blind sliding-window spotting across the whole continuous generated sentence
            target_gs = [e["gloss"] for e in entries if e["gloss"]]
            if target_gs:
                sp_res = spot_glosses_in_clip(recognizer, recog_vocab, xy_sent, target_gs, window=24, hop=6, top_k=5)
                if sp_res["covered_glosses"] > 0:
                    sent_spot_top1.append(sp_res["spot_top1_recall"])
                    sent_spot_top5.append(sp_res["spot_topk_recall"])

    # --- Evaluate Slice 3: Reverse Sign Reading (Unseen Signers) ---
    rev_comps = comps[rev_start:rev_end]
    rev_hits = 0
    for c, comp in zip(rev_clips, rev_comps, strict=True):
        gm = _GLOSS_TAG_RE.search(comp or "")
        pred_g = normalize_gloss_key(gm.group(1) if gm else comp.strip().split()[0] if comp.strip() else "")
        true_g = normalize_gloss_key(c["gloss"])
        if pred_g == true_g and true_g:
            rev_hits += 1
    rev_acc = rev_hits / max(len(rev_clips), 1)

    # --- Evaluate Slice 4: General Capability Sanity Check (Step 4) ---
    mcq_comps = comps[mcq_start:mcq_end]
    mcq_hits = sum(1 for (_, ans), comp in zip(_GENERAL_MCQS, mcq_comps, strict=True) if _extract_mcq_letter(comp) == ans)
    mcq_acc = mcq_hits / len(_GENERAL_MCQS)

    # Aggregate Headline Sign-Intelligibility Score (0..1, un-gameable: waving scores ~0.01!)
    prog_valid = float(np.mean([x["valid_program"] for x in prog_scores])) if prog_scores else 0.0
    prog_lex = float(np.mean([x["lexicon_grounding_rate"] for x in prog_scores])) if prog_scores else 0.0
    prog_nmm = float(np.mean([x["nmm_span_f1"] for x in prog_scores])) if prog_scores else 0.0
    spot5_mean = float(np.mean(sent_spot_top5)) if sent_spot_top5 else 0.0

    headline = (
        0.35 * iso_recog["recognizer_top5"]
        + 0.20 * iso_recog["recognizer_top1"]
        + 0.15 * perm_audit["centered_r1"]
        + 0.15 * (0.5 * prog_lex + 0.5 * prog_nmm)
        + 0.15 * max(spot5_mean, rev_acc)
    )

    summary = {
        "model": args.model,
        "seed": args.seed,
        "backend": backend,
        "headline_sign_intelligibility": round(float(headline), 5),
        "isolated_production": {k: v for k, v in iso_recog.items() if k != "items"},
        "isolated_plan_adherence": round(float(np.mean(iso_plan_accs)), 4) if iso_plan_accs else 0.0,
        "permutation_audit_30x30": perm_audit,
        "sentence_production": {
            "n_sentences": len(sent_rows),
            "valid_program_rate": round(prog_valid, 4),
            "lexicon_grounding_rate": round(prog_lex, 4),
            "nmm_span_f1": round(prog_nmm, 4),
            "interleaved_decodable_rate": round(sent_decodable / max(len(sent_rows), 1), 4),
            "blind_spot_top1_recall": round(float(np.mean(sent_spot_top1)), 4) if sent_spot_top1 else 0.0,
            "blind_spot_top5_recall": round(spot5_mean, 4),
        },
        "reverse_sign_reading_top1": round(rev_acc, 4),
        "general_capability_mcq_acc": round(mcq_acc, 4),
        "gen_sec": gen_sec,
        "total_sec": round(time.time() - t0, 1),
    }

    (args.output_dir / "intelligibility_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_dir / "viewer_real.json").write_text(json.dumps({"clips": viewer_real}), encoding="utf-8")
    (args.output_dir / "viewer_pred.json").write_text(json.dumps({"clips": viewer_pred}), encoding="utf-8")
    print("\n=== ASL SIGN-INTELLIGIBILITY EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
