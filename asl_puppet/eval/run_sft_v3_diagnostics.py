"""Step 3 Cheap SFT v3 Diagnostics (`3a`, `3b`, `3c`) in ONE `1x L40S` pass (~4-5 min, ~$0.18).

Runs ALL vLLM generations inside a single clean `asl_puppet.eval.run_vllm_batch` subprocess (zero prior CUDA
initialization in the parent process), then scores 3a, 3b, and 3c on GPU with exact bootstrap 95% CIs:
  - 3a: Isolated signs at temp=0.80, rep_pen=1.08 on 150 ASL-Citizen val + 96 WLASL-2000 val:
        </sign> close rate + Recognizer v4 (Eval Judge ResNet & RL Reward Conformer) Top-1/Top-5 on
        (i) full decoded clip, (ii) clip cut to 1.0x reference length, (iii) real FSQ-v8 round-trip ceiling,
        and (iv) raw human ceiling — reported both raw and % of FSQ-v8 ceiling with n and 95% CI.
  - 3b: Fluent re-scoring on 128 How2Sign test_v2 + 128 OpenASL test_unseen (seed=42, temp=0.80, rep_pen=1.06):
        Matcher v4 (Eval Judge & RL Reward) Len-32 R@1/R@5 on (i) full decoded, (ii) cut to 1.0x expected length,
        (iii) cut to 1.0x oracle human length, and (iv) real human ceiling — with n and 95% CI.
  - 3c: Fluent K=8 rollouts on 120 non-leaking training prompts (50 H2S + 50 OpenASL + 20 YouTube-ASL):
        Scored with exact fixed GRPO reward (Matcher v4 rl_reward + tightened dur_pen [0.75, 1.30] + clean_stop +
        anti-freeze). Reports fraction of groups with std > 0.05, mean clean_stop_rate, and full duration ratio
        distribution (p10/p25/median/p75/p90/mean/% in [0.75, 1.30]) with n and 95% CI.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from asl_puppet.eval.eval_intelligibility import (
    prompt_fluent_sentence,
    prompt_isolated_sign,
    score_plan_adherence,
)
from asl_puppet.eval.eval_intelligibility_v3 import _load_mogloss_or_parquet_dir
from asl_puppet.eval.motion_text_matcher import (
    duration_penalty,
    encode_corpus,
    expected_frames_for_english,
    load_matcher_checkpoint,
)
from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
from asl_puppet.synthesis.sign_composer import normalize_gloss_key
from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
from asl_puppet.tokenizer.train_fsq import load_parquet_clips


def _norm_en(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\?']", "", (s or "").lower())).strip()


def _tight_dur_pen(actual_frames: int, expected_frames: float, *, min_exp: float = 9.0) -> float:
    if actual_frames < 3:
        return 0.0
    ratio = actual_frames / max(float(expected_frames), min_exp)
    if 0.75 <= ratio <= 1.30:
        return 1.0
    if ratio < 0.75:
        return float(np.exp(-3.0 * (0.75 - ratio)))
    return float(np.exp(-2.2 * (ratio - 1.30)))


def _boot_mean_ci(vals: list[float], *, n_resamples: int = 2000, seed: int = 42) -> dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "n": 0, "ci95": [0.0, 0.0]}
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 4),
        "n": int(n),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def _ratio_dist(ratios: list[float], *, seed: int = 42) -> dict[str, Any]:
    n = len(ratios)
    if n == 0:
        return {"n": 0}
    arr = np.asarray(ratios, dtype=np.float64)
    in_band = [1.0 if (0.75 <= r <= 1.30) else 0.0 for r in ratios]
    lt_band = [1.0 if r < 0.75 else 0.0 for r in ratios]
    gt_band = [1.0 if r > 1.30 else 0.0 for r in ratios]
    p10, p25, p50, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "n": int(n),
        "mean": _boot_mean_ci(ratios, seed=seed),
        "p10": round(float(p10), 4),
        "p25": round(float(p25), 4),
        "median": round(float(p50), 4),
        "p75": round(float(p75), 4),
        "p90": round(float(p90), 4),
        "pct_in_0.75_1.30": _boot_mean_ci(in_band, seed=seed + 1),
        "pct_lt_0.75": _boot_mean_ci(lt_band, seed=seed + 2),
        "pct_gt_1.30": _boot_mean_ci(gt_band, seed=seed + 3),
    }


def _anti_freeze(codes: dict[str, np.ndarray]) -> float:
    n = len(codes["torso"])
    if n < 3:
        return 0.0
    uniq = len(
        {
            (int(codes["larm"][i]), int(codes["rarm"][i]), int(codes["lhand"][i]), int(codes["rhand"][i]))
            for i in range(n)
        }
    )
    return float(np.clip(uniq / max(min(n, 24) * 0.45, 1.0), 0.0, 1.0))


def _score_recognizer_detailed(
    recognizer: Any,
    vocab: list[str],
    xys: list[np.ndarray | None],
    target_glosses: list[str],
    *,
    max_frames: int = 48,
    seed: int = 42,
    fsq_ceil: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch

    device = next(recognizer.parameters()).device
    recognizer.eval()
    g2i = {g.upper(): i for i, g in enumerate(vocab)}
    norm2i = {normalize_gloss_key(g): i for i, g in enumerate(vocab)}

    h1_list: list[float] = []
    h5_list: list[float] = []
    h10_list: list[float] = []
    dec_list: list[float] = []
    with torch.no_grad():
        for xy, gloss in zip(xys, target_glosses, strict=True):
            gu = gloss.upper().strip()
            tid = g2i.get(gu, norm2i.get(normalize_gloss_key(gu)))
            if tid is None:
                continue
            if xy is None or len(xy) < 3:
                dec_list.append(0.0)
                h1_list.append(0.0)
                h5_list.append(0.0)
                h10_list.append(0.0)
                continue
            dec_list.append(1.0)
            t_len = min(len(xy), max_frames)
            arr = np.zeros((1, max_frames, 123, 2), dtype=np.float32)
            mask = np.zeros((1, max_frames), dtype=np.bool_)
            arr[0, :t_len] = xy[:t_len]
            mask[0, :t_len] = True
            logits = recognizer(torch.from_numpy(arr).to(device), torch.from_numpy(mask).to(device))[0]
            top10 = logits.topk(min(10, len(vocab))).indices.cpu().tolist()
            h1_list.append(1.0 if tid == top10[0] else 0.0)
            h5_list.append(1.0 if tid in top10[:5] else 0.0)
            h10_list.append(1.0 if tid in top10 else 0.0)

    t1 = _boot_mean_ci(h1_list, seed=seed)
    t5 = _boot_mean_ci(h5_list, seed=seed + 1)
    t10 = _boot_mean_ci(h10_list, seed=seed + 2)
    out: dict[str, Any] = {
        "n": len(h1_list),
        "decodable_rate": round(float(np.mean(dec_list)), 4) if dec_list else 0.0,
        "top1_hits": int(sum(h1_list)),
        "top5_hits": int(sum(h5_list)),
        "top1": t1,
        "top5": t5,
        "top10": t10,
    }
    if fsq_ceil is not None:
        c1 = max(float(fsq_ceil["top1"]["mean"]), 1e-6)
        c5 = max(float(fsq_ceil["top5"]["mean"]), 1e-6)
        out["top1_pct_of_fsq_ceiling"] = round(100.0 * t1["mean"] / c1, 2)
        out["top5_pct_of_fsq_ceiling"] = round(100.0 * t5["mean"] / c5, 2)
    return out


def _score_matcher_len32_detailed(
    matcher: Any,
    tok: Any,
    texts: list[str],
    xys: list[np.ndarray | None],
    *,
    batch_size: int = 32,
    max_frames: int = 360,
    seed: int = 42,
) -> dict[str, Any]:
    import torch

    n = min(len(texts), len(xys))
    device = next(matcher.parameters()).device
    valid_flags = [xy is not None and len(xy) >= 3 for xy in xys[:n]]
    safe_xys = [xy if (xy is not None and len(xy) >= 3) else np.zeros((4, 123, 2), dtype=np.float32) for xy in xys[:n]]
    embs = encode_corpus(matcher, tok, texts[:n], safe_xys, max_frames=max_frames)

    exp_lens = [expected_frames_for_english(t) for t in texts[:n]]
    len_order = list(np.argsort(exp_lens).astype(int))

    raw_r1: list[float] = []
    raw_r5: list[float] = []
    pen_old_r1: list[float] = []
    pen_tight_r1: list[float] = []
    d_ratios: list[float] = []
    d_pens_old: list[float] = []
    d_pens_tight: list[float] = []
    sims: list[float] = []

    with torch.no_grad():
        for s in range(0, len(len_order) - batch_size + 1, batch_size):
            idx = len_order[s : s + batch_size]
            sim = matcher.similarity_matrix(
                embs["m_glob"][idx].to(device),
                embs["m_seg"][idx].to(device),
                embs["seg_mask"][idx].to(device),
                embs["t_glob"][idx].to(device),
                embs["t_tok"][idx].to(device),
                embs["tok_mask"][idx].to(device),
            ).cpu()
            for k, orig_i in enumerate(idx):
                if not valid_flags[orig_i]:
                    sim[k, :] = -1e4
            top5 = sim.topk(5, dim=-1).indices
            for k, orig_i in enumerate(idx):
                if not valid_flags[orig_i]:
                    raw_r1.append(0.0)
                    raw_r5.append(0.0)
                    pen_old_r1.append(0.0)
                    pen_tight_r1.append(0.0)
                    d_pens_old.append(0.0)
                    d_pens_tight.append(0.0)
                    sims.append(0.0)
                else:
                    act_f = len(xys[orig_i])
                    ef = exp_lens[orig_i]
                    dp_old = duration_penalty(act_f, ef)
                    dp_tight = _tight_dur_pen(act_f, ef, min_exp=9.0)
                    h1 = 1.0 if int(top5[k, 0]) == k else 0.0
                    h5 = 1.0 if k in top5[k].tolist() else 0.0
                    raw_r1.append(h1)
                    raw_r5.append(h5)
                    pen_old_r1.append(h1 * dp_old)
                    pen_tight_r1.append(h1 * dp_tight)
                    d_ratios.append(act_f / max(ef, 12.0))
                    d_pens_old.append(dp_old)
                    d_pens_tight.append(dp_tight)
                    sims.append(float(sim[k, k].item()))

    return {
        "n_evaluated": len(raw_r1),
        "raw_len32_r1": _boot_mean_ci(raw_r1, seed=seed),
        "raw_len32_r5": _boot_mean_ci(raw_r5, seed=seed + 1),
        "pen_len32_r1_old_0.5_2.0": _boot_mean_ci(pen_old_r1, seed=seed + 2),
        "pen_len32_r1_tight_0.75_1.30": _boot_mean_ci(pen_tight_r1, seed=seed + 3),
        "mean_dur_pen_old": round(float(np.mean(d_pens_old)), 4) if d_pens_old else 0.0,
        "mean_dur_pen_tight": round(float(np.mean(d_pens_tight)), 4) if d_pens_tight else 0.0,
        "duration_ratio": _ratio_dist(d_ratios, seed=seed + 4),
        "mean_sim": round(float(np.mean(sims)), 4) if sims else 0.0,
    }


def _load_mg_subset(
    d: Path,
    cap: int,
    *,
    rng: random.Random,
    forb: set[str] | None = None,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    if not d.exists():
        return []
    files = sorted(d.glob("*.parquet"))
    rng.shuffle(files)
    out: list[dict[str, Any]] = []
    for fp in files:
        avail = set(pq.read_schema(fp).names)
        cols = [c for c in ("clip_id", "english", "gloss", "xy_f16", "xy_shape") if c in avail]
        rows = pq.read_table(fp, columns=cols).to_pylist()
        rng.shuffle(rows)
        for r in rows:
            en = str(r.get("english") or "").strip()
            if forb is not None and (not en or _norm_en(en) in forb):
                continue
            sh = tuple(r["xy_shape"])
            if not (9 <= sh[0] <= 180):
                continue
            xy = np.frombuffer(r["xy_f16"], dtype=np.float16).reshape(sh).astype(np.float32)
            if not np.isfinite(xy).all():
                continue
            out.append({"clip_id": str(r["clip_id"]), "english": en, "gloss": str(r.get("gloss") or ""), "xy": xy})
            if len(out) >= cap:
                return out
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Step 3 cheap diagnostics (3a, 3b, 3c) on SFT v3.")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--hf-data-repo", type=str, default="iamaakar/asl")
    p.add_argument("--mogloss-dir", type=Path, default=Path("/vol/mogloss"))
    p.add_argument("--vol-root", type=Path, default=Path("/vol"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)

    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None

    # 1. Fetch How2Sign splits (train_v2 / val_v2 / test_v2) + check local /vol paths (ZERO CUDA init yet!)
    snap = Path(
        snapshot_download(
            repo_id=args.hf_data_repo,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/train_v2/*.parquet",
                "how2sign/val_v2/*.parquet",
                "how2sign/test_v2/*.parquet",
                "tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt",
                "eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt",
                "eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt",
                "eval/matcher_v4_eval_judge/*",
                "eval/matcher_v4_eval_judge/text_tokenizer/*",
                "eval/matcher_v4_rl_reward/*",
                "eval/matcher_v4_rl_reward/text_tokenizer/*",
            ],
            token=tok_hf,
        )
    )

    def _vol_or_snap(rel: str) -> Path:
        vp = args.vol_root / rel
        return vp if vp.exists() else (snap / rel)

    # Read Recognizer judge vocab on CPU (lightweight) so 3a selects the EXACT same 150 Citizen + 96 WLASL clips as eval_v3!
    import torch

    judge_ckpt_cpu = torch.load(
        _vol_or_snap("eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt"),
        map_location="cpu",
        weights_only=False,
    )
    judge_vocab_cpu = judge_ckpt_cpu["vocab"]
    judge_set = {normalize_gloss_key(g) for g in judge_vocab_cpu}
    del judge_ckpt_cpu

    # --- Exact eval_v3 clip selection (seed=42) ---
    rng = random.Random(args.seed)
    h2s_test = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    h2s_test = [c for c in h2s_test if (c.get("english") or "").strip() and 9 <= len(c["xy"]) <= 240]
    h2s_test.sort(key=lambda c: c["clip_id"])
    rng.shuffle(h2s_test)
    h2s_128 = h2s_test[:128]

    oa_unseen = _load_mogloss_or_parquet_dir(args.mogloss_dir / "openasl" / "test_unseen")
    oa_unseen = [c for c in oa_unseen if c["english"] and 9 <= len(c["xy"]) <= 240]
    oa_unseen.sort(key=lambda c: c["clip_id"])
    rng.shuffle(oa_unseen)
    oa_128 = oa_unseen[:128]

    cit_val = _load_mogloss_or_parquet_dir(args.mogloss_dir / "asl_citizen" / "val")
    cit_val = [c for c in cit_val if normalize_gloss_key(c["gloss"]) in judge_set and 6 <= len(c["xy"]) <= 90]
    cit_val.sort(key=lambda c: c["clip_id"])
    rng.shuffle(cit_val)
    iso_cit_150: list[dict[str, Any]] = []
    seen_g: set[str] = set()
    for c in cit_val:
        gk = normalize_gloss_key(c["gloss"])
        if gk not in seen_g:
            seen_g.add(gk)
            iso_cit_150.append(c)
        if len(iso_cit_150) >= 150:
            break

    wlasl_val = _load_mogloss_or_parquet_dir(args.mogloss_dir / "wlasl2000_annotation_cut" / "val")
    wlasl_val = [c for c in wlasl_val if normalize_gloss_key(c["gloss"]) in judge_set and 6 <= len(c["xy"]) <= 90]
    wlasl_val.sort(key=lambda c: c["clip_id"])
    rng.shuffle(wlasl_val)
    iso_wlasl_96: list[dict[str, Any]] = []
    seen_w: set[str] = set()
    for c in wlasl_val:
        gk = normalize_gloss_key(c["gloss"])
        if gk not in seen_w:
            seen_w.add(gk)
            iso_wlasl_96.append(c)
        if len(iso_wlasl_96) >= 96:
            break

    # --- Step 3c: 120 strictly non-leaking training prompts (50 H2S + 50 OpenASL + 20 YT-ASL) ---
    forb: set[str] = set()
    for d in (
        snap / "how2sign" / "val_v2",
        snap / "how2sign" / "test_v2",
        args.mogloss_dir / "openasl" / "val",
        args.mogloss_dir / "openasl" / "test",
        args.mogloss_dir / "openasl" / "test_unseen",
        args.mogloss_dir / "youtube_asl" / "val",
        args.mogloss_dir / "youtube_asl" / "test",
    ):
        if d.exists():
            for fp in sorted(d.glob("*.parquet")):
                for en in pq.read_table(fp, columns=["english"])["english"].to_pylist():
                    ns = _norm_en(str(en or ""))
                    if ns:
                        forb.add(ns)

    rng3c = random.Random(args.seed)
    h2s_tr = [
        c
        for c in load_parquet_clips([str(snap / "how2sign" / "train_v2")])
        if (c.get("english") or "").strip() and _norm_en(c["english"]) not in forb and 9 <= len(c["xy"]) <= 180
    ]
    h2s_tr.sort(key=lambda c: c["clip_id"])
    rng3c.shuffle(h2s_tr)
    oa_tr = _load_mg_subset(args.mogloss_dir / "openasl" / "train", 50, rng=rng3c, forb=forb)
    yt_tr = _load_mg_subset(args.mogloss_dir / "youtube_asl" / "train", 20, rng=rng3c, forb=forb)

    prompts_3c_meta: list[dict[str, Any]] = []
    for corpus, pool, cnt in (("how2sign", h2s_tr, 50), ("openasl", oa_tr, 50), ("youtube_asl", yt_tr, 20)):
        for c in pool[:cnt]:
            prompts_3c_meta.append(
                {
                    "corpus": corpus,
                    "clip_id": c["clip_id"],
                    "english": c["english"],
                    "ref_frames": int(len(c["xy"])),
                    "expected_frames": float(expected_frames_for_english(c["english"])),
                }
            )

    print(
        f"[step3_diag] Prepared prompts: 3a_cit={len(iso_cit_150)}, 3a_wlasl={len(iso_wlasl_96)}, "
        f"3b_h2s={len(h2s_128)}, 3b_oa={len(oa_128)}, 3c_k8={len(prompts_3c_meta)}x8",
        flush=True,
    )

    # 2. Run ALL vLLM generations in ONE clean subprocess (ZERO CUDA initialized in parent!)
    groups_payload = [
        {
            "name": "3a_iso_cit",
            "prompts": [prompt_isolated_sign(normalize_gloss_key(c["gloss"])) for c in iso_cit_150],
            "k": 1,
            "sampling": {"temperature": 0.80, "top_p": 0.94, "repetition_penalty": 1.08, "max_tokens": 360},
        },
        {
            "name": "3a_iso_wlasl",
            "prompts": [prompt_isolated_sign(normalize_gloss_key(c["gloss"])) for c in iso_wlasl_96],
            "k": 1,
            "sampling": {"temperature": 0.80, "top_p": 0.94, "repetition_penalty": 1.08, "max_tokens": 360},
        },
        {
            "name": "3b_h2s",
            "prompts": [prompt_fluent_sentence(c["english"]) for c in h2s_128],
            "k": 1,
            "sampling": {"temperature": 0.80, "top_p": 0.92, "repetition_penalty": 1.06, "max_tokens": 900},
        },
        {
            "name": "3b_oa",
            "prompts": [prompt_fluent_sentence(c["english"]) for c in oa_128],
            "k": 1,
            "sampling": {"temperature": 0.80, "top_p": 0.92, "repetition_penalty": 1.06, "max_tokens": 900},
        },
        {
            "name": "3c_fluent_k8",
            "prompts": [prompt_fluent_sentence(m["english"]) for m in prompts_3c_meta],
            "k": 8,
            "sampling": {"temperature": 0.88, "top_p": 0.94, "repetition_penalty": 1.06, "max_tokens": 650},
        },
    ]

    groups_json = Path("/tmp/step3_vllm_groups.json")
    outs_json = Path("/tmp/step3_vllm_outs.json")
    groups_json.write_text(json.dumps(groups_payload), encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "asl_puppet.eval.run_vllm_batch",
        "--model",
        args.model,
        "--groups-json",
        str(groups_json),
        "--out-json",
        str(outs_json),
        "--seed",
        str(args.seed),
    ]
    print(f"[step3_diag] Running clean vLLM subprocess: {' '.join(cmd)}", flush=True)
    t_gen = time.time()
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"run_vllm_batch failed with exit code {proc.returncode}")
    gen_sec = round(time.time() - t_gen, 1)
    vllm_outs = json.loads(outs_json.read_text(encoding="utf-8"))
    print(f"[step3_diag] vLLM subprocess finished in {gen_sec}s; loading GPU scorers...", flush=True)

    # 3. NOW load FSQ v8, Recognizer v4 (ResNet + Conformer), and Matcher v4 (Eval Judge + RL Reward) on GPU!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fckpt = torch.load(_vol_or_snap("tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt"), map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    rec_ev, vocab_ev, _ = load_recognizer_checkpoint(
        _vol_or_snap("eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt"), device=device
    )
    rec_rl, vocab_rl, _ = load_recognizer_checkpoint(
        _vol_or_snap("eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt"), device=device
    )
    matcher_ev, tok_ev, _ = load_matcher_checkpoint(_vol_or_snap("eval/matcher_v4_eval_judge"), device=device)
    matcher_rl, tok_rl, _ = load_matcher_checkpoint(_vol_or_snap("eval/matcher_v4_rl_reward"), device=device)

    # =========================================================================
    # STEP 3a: Isolated @ temp=0.80, rep_pen=1.08 (full vs 1.0x cut vs FSQ-v8 ceiling)
    # =========================================================================
    def _eval_3a_split(clips: list[dict[str, Any]], comps_k1: list[list[str]], split_seed: int) -> dict[str, Any]:
        comps = [x[0] for x in comps_k1]
        glosses = [c["gloss"] for c in clips]
        closed_flags: list[float] = []
        full_xys: list[np.ndarray | None] = []
        cut_xys: list[np.ndarray | None] = []
        rt_xys: list[np.ndarray | None] = []
        raw_xys: list[np.ndarray | None] = []
        dur_ratios: list[float] = []
        pred_frames_list: list[float] = []
        plan_all: list[float] = []
        plan_closed: list[float] = []

        for c, comp in zip(clips, comps, strict=True):
            is_closed = "</sign>" in (comp or "").lower()
            closed_flags.append(1.0 if is_closed else 0.0)
            entries, merged, _ = fsq.parse_interleaved_signs(comp)
            codes = merged if len(merged["torso"]) >= 2 else fsq.text_to_codes(comp)[0]
            xy = fsq.decode_clip(codes) if len(codes["torso"]) >= 2 else None
            ref_len = len(c["xy"])
            full_xys.append(xy)
            if xy is not None and len(xy) >= 3:
                cut_len = max(3, min(len(xy), ref_len))
                cut_xys.append(xy[:cut_len])
                dur_ratios.append(len(xy) / max(float(ref_len), 6.0))
                pred_frames_list.append(float(len(xy)))
                pa = score_plan_adherence(entries[0]["plan"] if entries else "", xy)
                pa_v = pa["plan_match_acc"] if pa["plan_fields"] > 0 else 0.0
                plan_all.append(pa_v)
                if is_closed:
                    plan_closed.append(pa_v)
            else:
                cut_xys.append(None)

            # Real FSQ-v8 round-trip on the EXACT same clip
            rt_xys.append(fsq.decode_clip(fsq.encode_clip(c["xy"])))
            raw_xys.append(c["xy"])

        ev_fsq = _score_recognizer_detailed(rec_ev, vocab_ev, rt_xys, glosses, seed=split_seed + 10)
        rl_fsq = _score_recognizer_detailed(rec_rl, vocab_rl, rt_xys, glosses, seed=split_seed + 20)

        return {
            "n_clips": len(clips),
            "sign_close_rate": _boot_mean_ci(closed_flags, seed=split_seed),
            "pred_frames_mean": round(float(np.mean(pred_frames_list)), 2) if pred_frames_list else 0.0,
            "pred_frames_median": round(float(np.median(pred_frames_list)), 2) if pred_frames_list else 0.0,
            "duration_ratio_vs_ref": _ratio_dist(dur_ratios, seed=split_seed + 5),
            "plan_adherence_all": _boot_mean_ci(plan_all, seed=split_seed + 6),
            "plan_adherence_closed_only": _boot_mean_ci(plan_closed, seed=split_seed + 7),
            "eval_judge_resnet_v4": {
                "full_decoded": _score_recognizer_detailed(
                    rec_ev, vocab_ev, full_xys, glosses, seed=split_seed + 30, fsq_ceil=ev_fsq
                ),
                "cut_1x_ref_len": _score_recognizer_detailed(
                    rec_ev, vocab_ev, cut_xys, glosses, seed=split_seed + 40, fsq_ceil=ev_fsq
                ),
                "fsq_v8_roundtrip_ceiling": ev_fsq,
                "raw_human_ceiling": _score_recognizer_detailed(
                    rec_ev, vocab_ev, raw_xys, glosses, seed=split_seed + 50
                ),
            },
            "rl_reward_conformer_v4": {
                "full_decoded": _score_recognizer_detailed(
                    rec_rl, vocab_rl, full_xys, glosses, seed=split_seed + 60, fsq_ceil=rl_fsq
                ),
                "cut_1x_ref_len": _score_recognizer_detailed(
                    rec_rl, vocab_rl, cut_xys, glosses, seed=split_seed + 70, fsq_ceil=rl_fsq
                ),
                "fsq_v8_roundtrip_ceiling": rl_fsq,
                "raw_human_ceiling": _score_recognizer_detailed(
                    rec_rl, vocab_rl, raw_xys, glosses, seed=split_seed + 80
                ),
            },
        }

    res_3a = {
        "decoding": {"temperature": 0.80, "top_p": 0.94, "repetition_penalty": 1.08, "max_tokens": 360},
        "asl_citizen_val": _eval_3a_split(iso_cit_150, vllm_outs["3a_iso_cit"], split_seed=args.seed + 100),
        "wlasl2000_val": _eval_3a_split(iso_wlasl_96, vllm_outs["3a_iso_wlasl"], split_seed=args.seed + 200),
    }

    # =========================================================================
    # STEP 3b: Fluent re-scoring @ 1.0x expected length vs full decoded
    # =========================================================================
    def _eval_3b_split(clips: list[dict[str, Any]], comps_k1: list[list[str]], split_seed: int) -> dict[str, Any]:
        comps = [x[0] for x in comps_k1]
        texts = [c["english"] for c in clips]
        closed_flags: list[float] = []
        full_xys: list[np.ndarray | None] = []
        cut_exp_xys: list[np.ndarray | None] = []
        cut_ref_xys: list[np.ndarray | None] = []
        human_xys: list[np.ndarray | None] = []

        for c, comp in zip(clips, comps, strict=True):
            cl = (comp or "").lower()
            closed_flags.append(1.0 if ("</motion>" in cl or "</sign>" in cl) else 0.0)
            _, merged, _ = fsq.parse_interleaved_signs(comp)
            codes = merged if len(merged["torso"]) >= 3 else fsq.text_to_codes(comp)[0]
            xy = fsq.decode_clip(codes) if len(codes["torso"]) >= 3 else None
            full_xys.append(xy)
            human_xys.append(c["xy"])
            if xy is not None and len(xy) >= 3:
                exp_len = int(round(expected_frames_for_english(c["english"])))
                cut_exp_xys.append(xy[: max(3, min(len(xy), exp_len))])
                cut_ref_xys.append(xy[: max(3, min(len(xy), len(c["xy"])))])
            else:
                cut_exp_xys.append(None)
                cut_ref_xys.append(None)

        out: dict[str, Any] = {
            "n_sentences": len(clips),
            "clean_stop_rate": _boot_mean_ci(closed_flags, seed=split_seed),
            "decodable_rate": round(sum(x is not None for x in full_xys) / max(len(clips), 1), 4),
        }
        for head_name, m_mod, m_tok, h_off in (
            ("matcher_v4_eval_judge", matcher_ev, tok_ev, 10),
            ("matcher_v4_rl_reward", matcher_rl, tok_rl, 50),
        ):
            out[head_name] = {
                "full_decoded": _score_matcher_len32_detailed(
                    m_mod, m_tok, texts, full_xys, seed=split_seed + h_off
                ),
                "cut_1x_expected_len": _score_matcher_len32_detailed(
                    m_mod, m_tok, texts, cut_exp_xys, seed=split_seed + h_off + 10
                ),
                "cut_1x_oracle_human_len": _score_matcher_len32_detailed(
                    m_mod, m_tok, texts, cut_ref_xys, seed=split_seed + h_off + 20
                ),
                "real_human_ceiling": _score_matcher_len32_detailed(
                    m_mod, m_tok, texts, human_xys, seed=split_seed + h_off + 30
                ),
            }
        return out

    res_3b = {
        "decoding": {"temperature": 0.80, "top_p": 0.92, "repetition_penalty": 1.06, "max_tokens": 900},
        "how2sign_test_v2": _eval_3b_split(h2s_128, vllm_outs["3b_h2s"], split_seed=args.seed + 300),
        "openasl_test_unseen": _eval_3b_split(oa_128, vllm_outs["3b_oa"], split_seed=args.seed + 400),
    }

    # =========================================================================
    # STEP 3c: Fluent K=8 rollouts on 120 non-leaking training prompts
    # =========================================================================
    f_texts = [m["english"] for m in prompts_3c_meta]
    f_exp_lens = np.array([m["expected_frames"] for m in prompts_3c_meta], dtype=np.float32)

    tg_l, tt_l, tm_l = [], [], []
    with torch.no_grad():
        for s in range(0, len(f_texts), 64):
            enc = tok_rl(f_texts[s : s + 64], padding="max_length", truncation=True, max_length=40, return_tensors="pt")
            tg, tt, tm = matcher_rl.encode_text(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            tg_l.append(tg.cpu())
            tt_l.append(tt.cpu())
            tm_l.append(tm.cpu())
    pool_tg = torch.cat(tg_l, dim=0)
    pool_tt = torch.cat(tt_l, dim=0)
    pool_tm = torch.cat(tm_l, dim=0)

    k8_comps = vllm_outs["3c_fluent_k8"]
    per_group_records: list[dict[str, Any]] = []
    all_rollout_ratios: list[float] = []
    all_rollout_tight_dp: list[float] = []
    all_rollout_closed: list[float] = []
    all_rollout_decodable: list[float] = []
    best_rollout_ratios: list[float] = []
    best_rollout_closed: list[float] = []

    with torch.no_grad():
        for f_idx, (meta, comps) in enumerate(zip(prompts_3c_meta, k8_comps, strict=True)):
            dists = np.abs(f_exp_lens - f_exp_lens[f_idx])
            dists[f_idx] = 1e9
            neg_idx = np.argsort(dists)[:31].tolist()
            cand_idx = [f_idx] + neg_idx
            c_tg = pool_tg[cand_idx].to(device)
            c_tt = pool_tt[cand_idx].to(device)
            c_tm = pool_tm[cand_idx].to(device)
            exp_f = float(f_exp_lens[f_idx])

            rews_std: list[float] = []
            rews_strict_stop: list[float] = []
            g_ratios: list[float] = []
            g_ratio_by_slot: list[float | None] = []
            g_closed: list[float] = []
            g_dec: list[float] = []

            for comp in comps:
                cl = (comp or "").lower()
                is_closed = "</motion>" in cl or "</sign>" in cl
                g_closed.append(1.0 if is_closed else 0.0)
                all_rollout_closed.append(1.0 if is_closed else 0.0)

                _, merged, _ = fsq.parse_interleaved_signs(comp)
                codes = merged if len(merged["torso"]) >= 3 else fsq.text_to_codes(comp)[0]
                if len(codes["torso"]) < 3:
                    g_dec.append(0.0)
                    g_ratio_by_slot.append(None)
                    all_rollout_decodable.append(0.0)
                    rews_std.append(0.0)
                    rews_strict_stop.append(0.0)
                    continue

                g_dec.append(1.0)
                all_rollout_decodable.append(1.0)
                xy = fsq.decode_clip(codes)
                t_len = min(len(xy), 180)
                arr = torch.zeros((1, 180, 123, 2), device=device)
                msk = torch.zeros((1, 180), dtype=torch.bool, device=device)
                arr[0, :t_len] = torch.from_numpy(xy[:t_len]).to(device)
                msk[0, :t_len] = True
                mg, ms, sm = matcher_rl.encode_motion(arr, msk)
                sims = matcher_rl.similarity_matrix(mg, ms, sm, c_tg, c_tt, c_tm)[0].float()
                pos_s = float(sims[0].item())
                neg_top3 = float(sims[1:].topk(3).values.mean().item())
                rank = int((sims[1:] >= sims[0]).sum().item())
                rank_r = 1.0 if rank == 0 else (0.65 if rank < 5 else (0.30 if rank < 10 else 0.0))
                margin_r = float(np.clip((pos_s - neg_top3 + 0.10) / 0.30, 0.0, 1.0))

                ratio = len(xy) / max(exp_f, 9.0)
                dur_pen = _tight_dur_pen(len(xy), exp_f, min_exp=9.0)
                g_ratios.append(ratio)
                g_ratio_by_slot.append(ratio)
                all_rollout_ratios.append(ratio)
                all_rollout_tight_dp.append(dur_pen)

                clean_stop = 1.0 if is_closed else 0.25
                clean_stop_strict = 1.0 if is_closed else 0.0
                af = _anti_freeze(codes)
                core = 0.50 * margin_r + 0.35 * rank_r + 0.15 * float(np.clip((pos_s + 0.2) / 0.8, 0.0, 1.0))
                r_std = float(np.clip(core * dur_pen * clean_stop * (0.3 + 0.7 * af), 0.0, 1.0))
                r_str = float(np.clip(core * dur_pen * clean_stop_strict * (0.3 + 0.7 * af), 0.0, 1.0))
                rews_std.append(r_std)
                rews_strict_stop.append(r_str)

            best_i = int(np.argmax(rews_std))
            best_rollout_closed.append(g_closed[best_i])
            if g_ratio_by_slot[best_i] is not None:
                best_rollout_ratios.append(float(g_ratio_by_slot[best_i]))

            r_arr = np.asarray(rews_std, dtype=np.float64)
            rs_arr = np.asarray(rews_strict_stop, dtype=np.float64)
            per_group_records.append(
                {
                    "corpus": meta["corpus"],
                    "std": float(r_arr.std()),
                    "spread": float(r_arr.max() - r_arr.min()),
                    "best": float(r_arr.max()),
                    "worst": float(r_arr.min()),
                    "mean": float(r_arr.mean()),
                    "strict_std": float(rs_arr.std()),
                    "strict_spread": float(rs_arr.max() - rs_arr.min()),
                    "clean_stop_rate": float(np.mean(g_closed)),
                    "ratios": g_ratios,
                }
            )

    def _summarize_3c(recs: list[dict[str, Any]], s_seed: int) -> dict[str, Any]:
        rats = [r for rec in recs for r in rec["ratios"]]
        return {
            "n_groups": len(recs),
            "frac_std_gt_0.05": _boot_mean_ci([1.0 if r["std"] > 0.05 else 0.0 for r in recs], seed=s_seed),
            "frac_strict_stop_std_gt_0.05": _boot_mean_ci(
                [1.0 if r["strict_std"] > 0.05 else 0.0 for r in recs], seed=s_seed + 1
            ),
            "frac_spread_ge_0.04": _boot_mean_ci([1.0 if r["spread"] >= 0.04 else 0.0 for r in recs], seed=s_seed + 2),
            "frac_spread_ge_0.10": _boot_mean_ci([1.0 if r["spread"] >= 0.10 else 0.0 for r in recs], seed=s_seed + 3),
            "mean_group_std": _boot_mean_ci([r["std"] for r in recs], seed=s_seed + 4),
            "mean_group_spread": _boot_mean_ci([r["spread"] for r in recs], seed=s_seed + 5),
            "mean_best_reward": _boot_mean_ci([r["best"] for r in recs], seed=s_seed + 6),
            "mean_worst_reward": _boot_mean_ci([r["worst"] for r in recs], seed=s_seed + 7),
            "mean_reward": _boot_mean_ci([r["mean"] for r in recs], seed=s_seed + 8),
            "clean_stop_rate": _boot_mean_ci([r["clean_stop_rate"] for r in recs], seed=s_seed + 9),
            "duration_ratio_dist": _ratio_dist(rats, seed=s_seed + 10),
        }

    res_3c = {
        "decoding": {"temperature": 0.88, "top_p": 0.94, "repetition_penalty": 1.06, "max_tokens": 650, "k": 8},
        "overall": _summarize_3c(per_group_records, args.seed + 500),
        "all_rollouts_clean_stop_rate": _boot_mean_ci(all_rollout_closed, seed=args.seed + 550),
        "all_rollouts_decodable_rate": _boot_mean_ci(all_rollout_decodable, seed=args.seed + 551),
        "all_rollouts_mean_tight_dur_pen": _boot_mean_ci(all_rollout_tight_dp, seed=args.seed + 552),
        "best_rollout_per_group_clean_stop_rate": _boot_mean_ci(best_rollout_closed, seed=args.seed + 553),
        "best_rollout_per_group_duration_ratio": _ratio_dist(best_rollout_ratios, seed=args.seed + 554),
        "by_corpus": {
            corp: _summarize_3c([r for r in per_group_records if r["corpus"] == corp], args.seed + 600 + ci * 20)
            for ci, corp in enumerate(("how2sign", "openasl", "youtube_asl"))
        },
    }

    report = {
        "schema": "asl_puppet.step3_diagnostics.v1",
        "model": args.model,
        "seed": args.seed,
        "vllm_gen_sec": gen_sec,
        "total_sec": round(time.time() - t0, 1),
        "step_3a_isolated": res_3a,
        "step_3b_fluent_length_cut": res_3b,
        "step_3c_fluent_k8_rollouts": res_3c,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[step3_diag] DONE in {report['total_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
