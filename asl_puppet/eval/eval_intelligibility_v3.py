"""Multi-Corpus v3 Cross-Corpus ASL Intelligibility Evaluator (FSQ v8 + Matcher v3 + Recognizer v4).

Reproducible evaluation harness (`finetune.eval_command` for Halo Competition `ft-mistral` track).
Runs cleanly inside the stock public Halo 1.3.0 image or on a single L40S/A100/H100 GPU with zero
extra installs and zero API keys (all models & held-out splits live on PUBLIC Hugging Face repos).

Evaluates 6 strictly leakage-free, anti-gaming pillars across 4 ASL corpora + General MCQ:
  1. Fluent Continuous Signing — How2Sign `test_v2` (n=128):
     Penalized length-matched 32-way retrieval R@1 & R@5 via BOTH disjoint Matcher v3 Eval Judge
     (Transformer + bge-small, Half-1) AND Matcher v3 RL Reward (Dilated-ResNet + MiniLM, Half-0).
  2. Cross-Corpus Unseen-Signer Generalization — OpenASL `test_unseen` (n=128, completely unseen signers):
     Same penalized length-matched 32-way retrieval on both Matcher v3 heads.
  3. Unseen-Signer Isolated Sign Production — Native-RTMPose ASL-Citizen `val` (n=150) & WLASL-2000 `val` (n=96):
     Scored by architecturally independent `eval_judge_v4_resnet` (zero-attention Dilated SE-ResNet,
     9/2 test signers) alongside `rl_reward_v4` (4-layer Conformer) to surface any reward-vs-judge gap.
  4. Unseen-Signer Reverse Isolated Sign Reading — Native-RTMPose ASL-Citizen `val` (n=120, 2,731 classes):
     Real human FSQ-v8 motion codes -> `<gloss>` exact Top-1 match + bootstrap 95% CI.
  5. Unseen-Signer Continuous Reverse Sentence Reading — How2Sign `test_v2` + OpenASL `test_unseen` (n=64 each):
     Real human FSQ-v8 motion codes -> `<english>` scored by Matcher v3 `bge-small` semantic cosine,
     32-way semantic retrieval R@1/R@5, and content-word F1.
  6. General Capability Safeguard — 20-question Step-4 MCQ (verifies zero catastrophic forgetting).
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
import torch.nn.functional as F

from asl_puppet.data.convert_asl_citizen import extract_phonological_plan
from asl_puppet.eval.eval_intelligibility import (
    _GENERAL_MCQS,
    ASL_V2_SYSTEM_PROMPT,
    _bootstrap_ci,
    _extract_mcq_letter_strict,
    prompt_fluent_sentence,
    prompt_isolated_sign,
    prompt_reverse_read,
    score_isolated_clips_with_recognizer,
    score_plan_adherence,
    trajectory_permutation_audit,
)
from asl_puppet.eval.motion_text_matcher import (
    MATCHER_V2_CHANCE_32,
    eval_penalized_length_matched_retrieval,
    load_matcher_checkpoint,
)
from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
from asl_puppet.synthesis.sign_composer import normalize_gloss_key
from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
from asl_puppet.tokenizer.train_fsq import _xy_to_viewer_entry, load_parquet_clips

# Real untouched human val ceilings on Matcher v4 (measured in train_matcher_v4_modal.py)
MATCHER_V4_H2S_EVAL_HUMAN_R1 = 0.2789
MATCHER_V4_H2S_RL_HUMAN_R1 = 0.3929
MATCHER_V4_OA_UNSEEN_EVAL_HUMAN_R1 = 0.6289
MATCHER_V4_OA_UNSEEN_RL_HUMAN_R1 = 0.7578

_GLOSS_TAG_RE = re.compile(r"<gloss>(.*?)</gloss>", re.DOTALL | re.IGNORECASE)
_ENGLISH_TAG_RE = re.compile(r"<english>(.*?)</english>", re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_STOP = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "to", "of", "in",
    "on", "at", "by", "for", "with", "as", "it", "its", "this", "that", "and", "or", "but",
}


def prompt_reverse_sentence(motion_text: str) -> list[dict[str, str]]:
    """Exact SFT v3 continuous sentence reverse-reading prompt."""
    return [
        {"role": "system", "content": ASL_V2_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Read these continuous 5 Hz ASL motion codes and translate them into ASL gloss, NMM, and fluent English:\n"
                f"{motion_text.strip()}"
            ),
        },
    ]


def _load_mogloss_or_parquet_dir(dir_path: Path) -> list[dict[str, Any]]:
    """Load either standard How2Sign parquet (`load_parquet_clips`) or MoGloss parquet (`xy_f16`/`xy_shape`)."""
    import pyarrow.parquet as pq

    if not dir_path.exists():
        return []
    files = sorted(dir_path.glob("*.parquet"))
    if not files:
        return []
    cols = set(pq.read_schema(files[0]).names)
    if "xy_f16" not in cols:
        return load_parquet_clips([str(dir_path)])
    out: list[dict[str, Any]] = []
    want = [c for c in ("clip_id", "english", "gloss", "nmm_text_hint", "phonological_plan", "xy_f16", "xy_shape") if c in cols]
    for fp in files:
        for r in pq.read_table(fp, columns=want).to_pylist():
            sh = tuple(r["xy_shape"])
            if sh[0] < 4:
                continue
            xy = np.frombuffer(r["xy_f16"], dtype=np.float16).reshape(sh).astype(np.float32)
            if not np.isfinite(xy).all():
                continue
            out.append(
                {
                    "clip_id": str(r["clip_id"]),
                    "english": str(r.get("english") or "").strip(),
                    "gloss": str(r.get("gloss") or "").strip(),
                    "nmm_tag": str(r.get("nmm_text_hint") or "neutral").strip() or "neutral",
                    "fps": 15.0,
                    "xy": xy,
                }
            )
    return out


def _generate_groups_hf(
    model_path: str,
    groups: list[tuple[str, list[list[dict[str, str]]], dict[str, Any]]],
    *,
    batch_size: int = 16,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Load model ONCE in BF16 and run multiple task groups with task-optimal decoding params."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    ).eval()

    outputs: dict[str, list[str]] = {}
    for gname, prompts, cfg in groups:
        if not prompts:
            outputs[gname] = []
            continue
        rendered = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts]
        temp = float(cfg.get("temperature", 0.0))
        do_sample = temp > 1e-5
        gkw: dict[str, Any] = {
            "max_new_tokens": int(cfg.get("max_new_tokens", 900)),
            "do_sample": do_sample,
            "pad_token_id": tok.pad_token_id,
        }
        if do_sample:
            gkw["temperature"] = temp
            gkw["top_p"] = float(cfg.get("top_p", 0.92))
        rp = float(cfg.get("repetition_penalty", 1.0))
        if rp != 1.0:
            gkw["repetition_penalty"] = rp

        res: list[str] = []
        for s in range(0, len(rendered), batch_size):
            batch = rendered[s : s + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(**enc, **gkw)
            for row in gen:
                res.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
        outputs[gname] = res
    del model
    torch.cuda.empty_cache()
    return outputs


def _generate_groups_vllm(
    model_path: str,
    groups: list[tuple[str, list[list[dict[str, str]]], dict[str, Any]]],
    *,
    seed: int = 42,
    tensor_parallel_size: int = 1,
) -> dict[str, list[str]]:
    """Load model ONCE in vLLM (5-8x faster!) and run all task groups with task-optimal SamplingParams."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=4096,
        trust_remote_code=True,
    )
    outputs: dict[str, list[str]] = {}
    for gname, prompts, cfg in groups:
        if not prompts:
            outputs[gname] = []
            continue
        rendered = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts]
        sp = SamplingParams(
            temperature=float(cfg.get("temperature", 0.0)),
            top_p=float(cfg.get("top_p", 0.92)),
            repetition_penalty=float(cfg.get("repetition_penalty", 1.0)),
            max_tokens=int(cfg.get("max_new_tokens", 900)),
            seed=seed,
        )
        outs = llm.generate(rendered, sp)
        outputs[gname] = [o.outputs[0].text.strip() for o in outs]
    del llm
    torch.cuda.empty_cache()
    return outputs


@torch.no_grad()
def _score_reverse_sentences(
    pred_comps: list[str],
    ref_english: list[str],
    matcher_judge: torch.nn.Module,
    matcher_tok: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Score continuous reverse sentence reading (`<motion> -> <english>`) via bge-small semantic cosine + content F1."""
    preds_clean: list[str] = []
    f1s: list[float] = []
    for comp, ref in zip(pred_comps, ref_english, strict=True):
        m = _ENGLISH_TAG_RE.search(comp or "")
        p_txt = m.group(1).strip() if m else (comp or "").strip().splitlines()[-1] if (comp or "").strip() else ""
        preds_clean.append(p_txt)
        p_w = {w.lower() for w in _WORD_RE.findall(p_txt) if w.lower() not in _STOP}
        r_w = {w.lower() for w in _WORD_RE.findall(ref) if w.lower() not in _STOP}
        if not r_w or not p_w:
            f1s.append(0.0)
        else:
            inter = len(p_w & r_w)
            f1s.append(2.0 * inter / (len(p_w) + len(r_w)))

    def _enc(texts: list[str]) -> np.ndarray:
        enc = matcher_tok([t if t else "empty" for t in texts], padding=True, truncation=True, max_length=48, return_tensors="pt")
        t_glob, _, _ = matcher_judge.encode_text(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        return F.normalize(t_glob.float(), dim=-1).cpu().numpy()

    if len(preds_clean) < 2:
        return {"n": len(preds_clean), "mean_sem_cosine": 0.0, "content_word_f1": 0.0, "ret32_r1": 0.0, "ret32_r5": 0.0}

    P = _enc(preds_clean)
    R = _enc(ref_english)
    diag_cos = (P * R).sum(axis=-1)
    # 32-way retrieval from predicted English to true English
    hits1 = hits5 = tot = 0
    for s in range(0, len(P) - 31, 32):
        sim = P[s : s + 32] @ R[s : s + 32].T
        ranks = np.argsort(-sim, axis=1)
        for i in range(32):
            hits1 += int(ranks[i, 0] == i)
            hits5 += int(i in ranks[i, :5])
            tot += 1
    return {
        "n": len(preds_clean),
        "non_empty_rate": round(sum(bool(x) for x in preds_clean) / max(len(preds_clean), 1), 4),
        "mean_sem_cosine": round(float(diag_cos.mean()), 4),
        "content_word_f1": round(float(np.mean(f1s)), 4),
        "ret32_r1": round(hits1 / max(tot, 1), 4),
        "ret32_r5": round(hits5 / max(tot, 1), 4),
    }


def _decode_and_eval_fluent(
    fsq: FactoredASLTokenizer,
    clips: list[dict[str, Any]],
    comps: list[str],
    matcher_judge: torch.nn.Module,
    matcher_judge_tok: Any,
    matcher_rl: torch.nn.Module | None,
    matcher_rl_tok: Any,
    *,
    human_eval_r1: float,
    human_rl_r1: float,
    seed: int,
) -> tuple[dict[str, Any], list[np.ndarray | None]]:
    xys: list[np.ndarray | None] = []
    matched_p, matched_r = [], []
    step_lens: list[int] = []
    for c, comp in zip(clips, comps, strict=True):
        _, merged, _ = fsq.parse_interleaved_signs(comp)
        codes = merged if len(merged["torso"]) >= 3 else fsq.text_to_codes(comp)[0]
        if len(codes["torso"]) >= 3:
            xy = fsq.decode_clip(codes)
            xys.append(xy)
            matched_p.append(xy)
            matched_r.append(c["xy"])
            step_lens.append(len(codes["torso"]))
        else:
            xys.append(None)

    texts = [c["english"] for c in clips]
    m_judge = eval_penalized_length_matched_retrieval(
        matcher_judge, matcher_judge_tok, texts, xys, human_val_r1=human_eval_r1, batch_size=32, seed=seed
    )
    m_rl = (
        eval_penalized_length_matched_retrieval(
            matcher_rl, matcher_rl_tok, texts, xys, human_val_r1=human_rl_r1, batch_size=32, seed=seed
        )
        if matcher_rl is not None
        else None
    )
    perm = trajectory_permutation_audit(matched_p, matched_r, n_samples=min(100, len(matched_p)))
    res = {
        "n_sentences": len(clips),
        "decodable_rate": round(sum(x is not None for x in xys) / max(len(clips), 1), 4),
        "mean_pred_steps": round(float(np.mean(step_lens)), 2) if step_lens else 0.0,
        "matcher_v4_eval_judge": {k: v for k, v in m_judge.items() if k != "per_item_pen_hits"},
        "matcher_v4_rl_reward": {k: v for k, v in m_rl.items() if k != "per_item_pen_hits"} if m_rl else None,
        "reward_vs_judge_gap": (
            round(m_rl["penalized_len_matched_r1"] - m_judge["penalized_len_matched_r1"], 4) if m_rl else None
        ),
        "permutation_audit": {k: v for k, v in perm.items() if k != "per_item_centered_vel_r1"},
        "_per_item_pen_hits": m_judge["per_item_pen_hits"],
    }
    return res, xys


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-Corpus v3 ASL Intelligibility Evaluator (FSQ v8 + Matcher v3 + Recognizer v4).")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--hf-data-repo", type=str, default="iamaakar/asl")
    p.add_argument("--mogloss-dir", type=Path, default=Path("/vol/mogloss"), help="Optional local/Modal MoGloss root; falls back to HF eval_sets/.")
    p.add_argument("--tokenizer-repo-path", type=str, default="tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt")
    p.add_argument("--eval-judge-repo-path", type=str, default="eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt")
    p.add_argument("--reward-listener-repo-path", type=str, default="eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt")
    p.add_argument("--matcher-eval-judge-dir", type=str, default="eval/matcher_v4_eval_judge")
    p.add_argument("--matcher-rl-reward-dir", type=str, default="eval/matcher_v4_rl_reward")
    p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-h2s-sentences", type=int, default=128)
    p.add_argument("--n-openasl-unseen", type=int, default=128)
    p.add_argument("--n-isolated-citizen", type=int, default=150)
    p.add_argument("--n-isolated-wlasl", type=int, default=96)
    p.add_argument("--n-reverse-iso", type=int, default=120)
    p.add_argument("--n-reverse-sent", type=int, default=64)
    p.add_argument("--fluent-temperature", type=float, default=0.80)
    p.add_argument("--fluent-rep-penalty", type=float, default=1.06)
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
        "how2sign/test_v2/*.parquet",
        "eval_sets/*",
        "eval_sets/*/*.parquet",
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

    # 1. Load FSQ v8 handsharp, Recognizer v4 (ResNet eval judge + Conformer RL reward), Matcher v3 (Eval + RL)
    fckpt = torch.load(snap / args.tokenizer_repo_path, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    eval_judge, judge_vocab, _ = load_recognizer_checkpoint(snap / args.eval_judge_repo_path, device=device)
    rl_recog, rl_vocab = None, []
    if (snap / args.reward_listener_repo_path).exists():
        rl_recog, rl_vocab, _ = load_recognizer_checkpoint(snap / args.reward_listener_repo_path, device=device)

    matcher_judge, matcher_judge_tok, _ = load_matcher_checkpoint(snap / args.matcher_eval_judge_dir, device=device)
    matcher_rl, matcher_rl_tok = None, None
    if (snap / args.matcher_rl_reward_dir / "matcher_v2.pt").exists():
        matcher_rl, matcher_rl_tok, _ = load_matcher_checkpoint(snap / args.matcher_rl_reward_dir, device=device)

    # 2. Load untouched held-out splits (prefer local /vol/mogloss if mounted, else PUBLIC HF eval_sets/)
    def _resolve_split(mogloss_rel: str, hf_eval_rel: str) -> list[dict[str, Any]]:
        p_local = args.mogloss_dir / mogloss_rel
        if p_local.exists():
            return _load_mogloss_or_parquet_dir(p_local)
        return _load_mogloss_or_parquet_dir(snap / "eval_sets" / hf_eval_rel)

    rng = random.Random(args.seed)
    h2s_test = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    h2s_test = [c for c in h2s_test if (c.get("english") or "").strip() and 9 <= len(c["xy"]) <= 240]
    h2s_test.sort(key=lambda c: c["clip_id"])
    rng.shuffle(h2s_test)
    h2s_sent_clips = h2s_test[: args.n_h2s_sentences]
    h2s_rev_clips = h2s_test[args.n_h2s_sentences : args.n_h2s_sentences + args.n_reverse_sent]

    oa_unseen = _resolve_split("openasl/test_unseen", "openasl_test_unseen")
    oa_unseen = [c for c in oa_unseen if c["english"] and 9 <= len(c["xy"]) <= 240]
    oa_unseen.sort(key=lambda c: c["clip_id"])
    rng.shuffle(oa_unseen)
    oa_sent_clips = oa_unseen[: args.n_openasl_unseen]
    oa_rev_clips = oa_unseen[args.n_openasl_unseen : args.n_openasl_unseen + args.n_reverse_sent]

    judge_set = {normalize_gloss_key(g) for g in judge_vocab}
    cit_val = _resolve_split("asl_citizen/val", "asl_citizen_rtmpose_val")
    cit_val = [c for c in cit_val if normalize_gloss_key(c["gloss"]) in judge_set and 6 <= len(c["xy"]) <= 90]
    cit_val.sort(key=lambda c: c["clip_id"])
    rng.shuffle(cit_val)
    iso_cit_clips: list[dict[str, Any]] = []
    seen_g: set[str] = set()
    for c in cit_val:
        gk = normalize_gloss_key(c["gloss"])
        if gk not in seen_g:
            seen_g.add(gk)
            iso_cit_clips.append(c)
        if len(iso_cit_clips) >= args.n_isolated_citizen:
            break
    used_cit = {c["clip_id"] for c in iso_cit_clips}
    rev_iso_clips = [c for c in cit_val if c["clip_id"] not in used_cit][: args.n_reverse_iso]

    wlasl_val = _resolve_split("wlasl2000_annotation_cut/val", "wlasl2000_val")
    wlasl_val = [c for c in wlasl_val if normalize_gloss_key(c["gloss"]) in judge_set and 6 <= len(c["xy"]) <= 90]
    wlasl_val.sort(key=lambda c: c["clip_id"])
    rng.shuffle(wlasl_val)
    iso_wlasl_clips: list[dict[str, Any]] = []
    seen_w: set[str] = set()
    for c in wlasl_val:
        gk = normalize_gloss_key(c["gloss"])
        if gk not in seen_w:
            seen_w.add(gk)
            iso_wlasl_clips.append(c)
        if len(iso_wlasl_clips) >= args.n_isolated_wlasl:
            break

    # 3. Build task prompt groups with task-optimal decoding params
    fluent_cfg = {
        "temperature": args.fluent_temperature,
        "top_p": 0.92,
        "repetition_penalty": args.fluent_rep_penalty,
        "max_new_tokens": 900,
    }
    iso_cfg = {"temperature": 0.25, "top_p": 0.92, "repetition_penalty": 1.03, "max_new_tokens": 450}
    greedy_cfg = {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.0, "max_new_tokens": 160}

    groups = [
        ("h2s_fluent", [prompt_fluent_sentence(c["english"]) for c in h2s_sent_clips], fluent_cfg),
        ("oa_unseen_fluent", [prompt_fluent_sentence(c["english"]) for c in oa_sent_clips], fluent_cfg),
        ("iso_citizen", [prompt_isolated_sign(normalize_gloss_key(c["gloss"])) for c in iso_cit_clips], iso_cfg),
        ("iso_wlasl", [prompt_isolated_sign(normalize_gloss_key(c["gloss"])) for c in iso_wlasl_clips], iso_cfg),
        (
            "rev_iso",
            [prompt_reverse_read(fsq.codes_to_text(fsq.encode_clip(c["xy"]))) for c in rev_iso_clips],
            greedy_cfg,
        ),
        (
            "rev_h2s",
            [prompt_reverse_sentence(fsq.codes_to_text(fsq.encode_clip(c["xy"]))) for c in h2s_rev_clips],
            greedy_cfg,
        ),
        (
            "rev_oa",
            [prompt_reverse_sentence(fsq.codes_to_text(fsq.encode_clip(c["xy"]))) for c in oa_rev_clips],
            greedy_cfg,
        ),
        ("mcq", [[{"role": "user", "content": q}] for q, _ in _GENERAL_MCQS], greedy_cfg),
    ]

    backend = args.backend
    if backend == "auto":
        try:
            import vllm  # noqa: F401
            backend = "vllm"
        except Exception:
            backend = "hf"

    t_gen = time.time()
    if backend == "vllm":
        outs = _generate_groups_vllm(args.model, groups, seed=args.seed)
    else:
        outs = _generate_groups_hf(args.model, groups, batch_size=args.batch_size, seed=args.seed)
    gen_sec = round(time.time() - t_gen, 1)

    # 4. Score every pillar cleanly
    h2s_res, h2s_xys = _decode_and_eval_fluent(
        fsq, h2s_sent_clips, outs["h2s_fluent"], matcher_judge, matcher_judge_tok, matcher_rl, matcher_rl_tok,
        human_eval_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, human_rl_r1=MATCHER_V4_H2S_RL_HUMAN_R1, seed=args.seed,
    )
    oa_res, oa_xys = _decode_and_eval_fluent(
        fsq, oa_sent_clips, outs["oa_unseen_fluent"], matcher_judge, matcher_judge_tok, matcher_rl, matcher_rl_tok,
        human_eval_r1=MATCHER_V4_OA_UNSEEN_EVAL_HUMAN_R1, human_rl_r1=MATCHER_V4_OA_UNSEEN_RL_HUMAN_R1, seed=args.seed,
    )

    def _score_iso(clips: list[dict[str, Any]], comps: list[str]) -> dict[str, Any]:
        xys: list[np.ndarray | None] = []
        plan_accs: list[float] = []
        closed_sign_blocks = 0
        mp, mr = [], []
        for c, comp in zip(clips, comps, strict=True):
            entries, merged, st = fsq.parse_interleaved_signs(comp)
            if st.get("has_sign_blocks", 0.0) > 0.5:
                closed_sign_blocks += 1
            codes = merged if len(merged["torso"]) >= 2 else fsq.text_to_codes(comp)[0]
            xy = fsq.decode_clip(codes) if len(codes["torso"]) >= 2 else None
            xys.append(xy)
            if xy is not None:
                pa = score_plan_adherence(entries[0]["plan"] if entries else "", xy)
                plan_accs.append(pa["plan_match_acc"] if pa["plan_fields"] > 0 else 0.0)
                mp.append(xy)
                mr.append(c["xy"])
        ev_j = score_isolated_clips_with_recognizer(eval_judge, judge_vocab, xys, [c["gloss"] for c in clips])
        ev_r = (
            score_isolated_clips_with_recognizer(rl_recog, rl_vocab, xys, [c["gloss"] for c in clips])
            if rl_recog is not None
            else None
        )
        return {
            "has_closed_sign_block_rate": round(closed_sign_blocks / max(len(clips), 1), 4),
            "eval_judge_resnet_v4": {k: v for k, v in ev_j.items() if k != "per_clip_scores"},
            "rl_reward_conformer_v4": {k: v for k, v in ev_r.items() if k != "per_clip_scores"} if ev_r else None,
            "plan_adherence_all_clips": round(float(np.mean(plan_accs)), 4) if plan_accs else 0.0,
            "perm_centered_r1": trajectory_permutation_audit(mp, mr, n_samples=min(100, len(mp)))["centered_r1"],
            "_per_clip_scores": ev_j["per_clip_scores"],
        }

    iso_cit_res = _score_iso(iso_cit_clips, outs["iso_citizen"])
    iso_wlasl_res = _score_iso(iso_wlasl_clips, outs["iso_wlasl"]) if iso_wlasl_clips else None

    # Reverse isolated Top-1
    rev_iso_hits: list[float] = []
    for c, comp in zip(rev_iso_clips, outs["rev_iso"], strict=True):
        gm = _GLOSS_TAG_RE.search(comp or "")
        pg = normalize_gloss_key(gm.group(1) if gm else (comp.split()[0] if comp.strip() else ""))
        tg = normalize_gloss_key(c["gloss"])
        rev_iso_hits.append(1.0 if (pg == tg and bool(tg)) else 0.0)
    rev_iso_acc = float(np.mean(rev_iso_hits)) if rev_iso_hits else 0.0

    # Reverse continuous sentence reading
    rev_h2s_res = _score_reverse_sentences(outs["rev_h2s"], [c["english"] for c in h2s_rev_clips], matcher_judge, matcher_judge_tok, device)
    rev_oa_res = _score_reverse_sentences(outs["rev_oa"], [c["english"] for c in oa_rev_clips], matcher_judge, matcher_judge_tok, device)

    # General MCQ
    mcq_hits = sum(1 for (_, ans), comp in zip(_GENERAL_MCQS, outs["mcq"], strict=True) if _extract_mcq_letter_strict(comp) == ans)
    mcq_acc = mcq_hits / len(_GENERAL_MCQS)

    # Multi-Corpus v3 Headline Score (strictly bounded [0, 1], 4 balanced pillars):
    #   25% Fluent How2Sign (normalized Matcher v3 Eval Judge)
    # + 25% Fluent OpenASL Unseen-Signer (normalized Matcher v3 Eval Judge)
    # + 25% Isolated Sign Production (Disjoint ResNet v4 Judge avg Top-1/Top-5 on ASL-Citizen val)
    # + 25% Reverse Sign Reading (ASL-Citizen val isolated Top-1)
    h2s_norm = float(h2s_res["matcher_v4_eval_judge"]["normalized_fluent_score"])
    oa_norm = float(oa_res["matcher_v4_eval_judge"]["normalized_fluent_score"])
    iso_avg = 0.5 * (iso_cit_res["eval_judge_resnet_v4"]["recognizer_top1"] + iso_cit_res["eval_judge_resnet_v4"]["recognizer_top5"])
    headline_v3 = float(np.clip(0.25 * h2s_norm + 0.25 * oa_norm + 0.25 * iso_avg + 0.25 * rev_iso_acc, 0.0, 1.0))

    # Strip private per-item lists before dumping JSON
    h2s_clean = {k: v for k, v in h2s_res.items() if not k.startswith("_")}
    oa_clean = {k: v for k, v in oa_res.items() if not k.startswith("_")}
    iso_cit_clean = {k: v for k, v in iso_cit_res.items() if not k.startswith("_")}
    iso_wlasl_clean = {k: v for k, v in iso_wlasl_res.items() if not k.startswith("_")} if iso_wlasl_res else None

    # Save 20 side-by-side viewer clips (10 How2Sign + 10 OpenASL unseen)
    viewer_real, viewer_pred = [], []
    for tag, clips, xys in (("how2sign-test", h2s_sent_clips, h2s_xys), ("openasl-unseen", oa_sent_clips, oa_xys)):
        added = 0
        for c, xy in zip(clips, xys, strict=True):
            if xy is not None and added < 10:
                viewer_real.append(_xy_to_viewer_entry(c, c["xy"], source=f"real-{tag}"))
                viewer_pred.append(_xy_to_viewer_entry(c, xy, source=f"pred-{tag} ({Path(args.model).name})"))
                added += 1

    summary = {
        "schema": "asl_puppet.multicorpus_intelligibility.v3",
        "model": args.model,
        "seed": args.seed,
        "backend": backend,
        "tokenizer": args.tokenizer_repo_path,
        "decoding": {
            "fluent_temp": args.fluent_temperature,
            "fluent_rep_penalty": args.fluent_rep_penalty,
            "iso_temp": 0.25,
            "reverse_mcq_temp": 0.0,
        },
        "headline_multicorpus_v3": round(headline_v3, 5),
        "fluent_how2sign_test_v2": h2s_clean,
        "fluent_openasl_test_unseen": oa_clean,
        "isolated_asl_citizen_val_rtmpose": iso_cit_clean,
        "isolated_wlasl2000_val": iso_wlasl_clean,
        "reverse_isolated_citizen_val": {
            "n_clips": len(rev_iso_clips),
            "top1_exact_match": round(rev_iso_acc, 4),
            "top1_ci95": list(_bootstrap_ci(rev_iso_hits, seed=args.seed)),
        },
        "reverse_continuous_sentences": {
            "how2sign_test_v2": rev_h2s_res,
            "openasl_test_unseen": rev_oa_res,
        },
        "general_capability_mcq_acc": round(mcq_acc, 4),
        "gen_sec": gen_sec,
        "total_sec": round(time.time() - t0, 1),
    }

    (args.output_dir / "intelligibility_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_dir / "viewer_real.json").write_text(json.dumps({"clips": viewer_real}), encoding="utf-8")
    (args.output_dir / "viewer_pred.json").write_text(json.dumps({"clips": viewer_pred}), encoding="utf-8")
    print("\n=== MULTI-CORPUS v3 ASL INTELLIGIBILITY EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
