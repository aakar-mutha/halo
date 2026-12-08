"""Diagnostics A (Best-of-8 Transfer Test) & B (3c Spread Decomposition) on `1x L40S`.

Runs ONE clean subprocess vLLM batch (`run_vllm_batch.py`, spawn + eager) for:
  - Diag A: K=8 rollouts on 256 How2Sign test_v2 + 256 OpenASL test_unseen prompts
  - Diag B: K=8 rollouts on the exact 120 non-leaking Step-3c training prompts (50 H2S + 50 OpenASL + 20 YT-ASL)

Caches raw completions to `/vol/eval/diag_ab_rollouts_cache.json` so future re-scoring needs zero GPU.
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

from asl_puppet.eval.eval_intelligibility import prompt_fluent_sentence
from asl_puppet.eval.eval_intelligibility_v3 import _load_mogloss_or_parquet_dir
from asl_puppet.eval.motion_text_matcher import (
    duration_penalty,
    expected_frames_for_english,
    load_matcher_checkpoint,
)
from asl_puppet.eval.run_sft_v3_diagnostics import (
    _anti_freeze,
    _boot_mean_ci,
    _load_mg_subset,
    _norm_en,
    _ratio_dist,
    _tight_dur_pen,
)
from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
from asl_puppet.tokenizer.train_fsq import load_parquet_clips


def _paired_boot_diff(a: list[float], b: list[float], *, n_resamples: int = 2000, seed: int = 42) -> dict[str, Any]:
    n = min(len(a), len(b))
    if n == 0:
        return {"delta": 0.0, "n": 0, "ci95": [0.0, 0.0], "p_one_sided": 1.0}
    diff = np.asarray(a[:n], dtype=np.float64) - np.asarray(b[:n], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # One-sided bootstrap p-value for H0: delta <= 0
    p_one = float((means <= 0.0).mean())
    return {
        "delta": round(float(diff.mean()), 4),
        "n": int(n),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_one_sided": round(p_one, 4),
    }


def _encode_texts(matcher: Any, tok: Any, texts: list[str], device: Any, batch_size: int = 64) -> dict[str, Any]:
    import torch

    tg_l, tt_l, tm_l = [], [], []
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            enc = tok(texts[s : s + batch_size], padding="max_length", truncation=True, max_length=40, return_tensors="pt")
            tg, tt, tm = matcher.encode_text(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            tg_l.append(tg.cpu())
            tt_l.append(tt.cpu())
            tm_l.append(tm.cpu())
    return {
        "t_glob": torch.cat(tg_l, dim=0),
        "t_tok": torch.cat(tt_l, dim=0),
        "tok_mask": torch.cat(tm_l, dim=0),
    }


def _encode_motions(matcher: Any, xys: list[np.ndarray | None], device: Any, max_frames: int = 180, batch_size: int = 64) -> dict[str, Any]:
    import torch

    mg_l, ms_l, sm_l = [], [], []
    n = len(xys)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            chunk = xys[s : s + batch_size]
            bs = len(chunk)
            arr = torch.zeros((bs, max_frames, 123, 2), dtype=torch.float32, device=device)
            msk = torch.zeros((bs, max_frames), dtype=torch.bool, device=device)
            for j, xy in enumerate(chunk):
                if xy is not None and len(xy) >= 3:
                    tl = min(len(xy), max_frames)
                    arr[j, :tl] = torch.from_numpy(xy[:tl]).to(device)
                    msk[j, :tl] = True
                else:
                    msk[j, :4] = True
            mg, ms, sm = matcher.encode_motion(arr, msk)
            mg_l.append(mg.cpu())
            ms_l.append(ms.cpu())
            sm_l.append(sm.cpu())
    return {
        "m_glob": torch.cat(mg_l, dim=0),
        "m_seg": torch.cat(ms_l, dim=0),
        "seg_mask": torch.cat(sm_l, dim=0),
    }


def _compute_contrastive_terms(
    matcher: Any,
    m_embs: dict[str, Any],
    m_indices: list[int],
    pos_t_embs: dict[str, Any],
    pos_t_idx: int,
    foil_t_embs: dict[str, Any],
    foil_indices: list[int],
    device: Any,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Compute (content_r, margin_r, rank_r, pos_s_norm) for a group of K motion indices vs [pos] + 31 foils."""
    import torch

    c_tg = torch.cat([pos_t_embs["t_glob"][pos_t_idx : pos_t_idx + 1], foil_t_embs["t_glob"][foil_indices]], dim=0).to(device)
    c_tt = torch.cat([pos_t_embs["t_tok"][pos_t_idx : pos_t_idx + 1], foil_t_embs["t_tok"][foil_indices]], dim=0).to(device)
    c_tm = torch.cat([pos_t_embs["tok_mask"][pos_t_idx : pos_t_idx + 1], foil_t_embs["tok_mask"][foil_indices]], dim=0).to(device)

    mg = m_embs["m_glob"][m_indices].to(device)
    ms = m_embs["m_seg"][m_indices].to(device)
    sm = m_embs["seg_mask"][m_indices].to(device)
    with torch.no_grad():
        sims = matcher.similarity_matrix(mg, ms, sm, c_tg, c_tt, c_tm).float().cpu()  # [K, 32]

    content_l, margin_l, rank_l, poss_l = [], [], [], []
    for r in range(sims.shape[0]):
        row = sims[r]
        pos_s = float(row[0].item())
        neg_top3 = float(row[1:].topk(3).values.mean().item())
        rank = int((row[1:] >= row[0]).sum().item())
        rank_r = 1.0 if rank == 0 else (0.65 if rank < 5 else (0.30 if rank < 10 else 0.0))
        margin_r = float(np.clip((pos_s - neg_top3 + 0.10) / 0.30, 0.0, 1.0))
        pos_s_norm = float(np.clip((pos_s + 0.2) / 0.8, 0.0, 1.0))
        content_r = 0.50 * margin_r + 0.35 * rank_r + 0.15 * pos_s_norm
        content_l.append(content_r)
        margin_l.append(margin_r)
        rank_l.append(rank_r)
        poss_l.append(pos_s_norm)
    return content_l, margin_l, rank_l, poss_l


def _eval_selected_len32(
    matcher: Any,
    t_embs: dict[str, Any],
    m_embs_all: dict[str, Any],
    sel_flat_indices: list[int],
    valid_all: list[bool],
    frames_all: list[int],
    closed_all: list[bool],
    exp_lens: list[float],
    device: Any,
    *,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Evaluate a selected flat-index per prompt on length-matched 32-way retrieval; return summary + per-prompt hit arrays."""
    import torch

    n = len(sel_flat_indices)
    len_order = list(np.argsort(exp_lens[:n]).astype(int))
    n_eval = (len(len_order) // batch_size) * batch_size
    len_order = len_order[:n_eval]

    # Store per-prompt arrays aligned to original prompt index [0..n-1] so paired bootstrap works cleanly!
    r1_by_p = [0.0] * n
    r5_by_p = [0.0] * n
    pen_old_by_p = [0.0] * n
    pen_tight_by_p = [0.0] * n
    ratios: list[float] = []
    closed_flags: list[float] = []
    sims: list[float] = []
    eval_mask = [False] * n

    with torch.no_grad():
        for s in range(0, n_eval, batch_size):
            p_idx = len_order[s : s + batch_size]
            m_idx = [sel_flat_indices[i] for i in p_idx]
            sim = matcher.similarity_matrix(
                m_embs_all["m_glob"][m_idx].to(device),
                m_embs_all["m_seg"][m_idx].to(device),
                m_embs_all["seg_mask"][m_idx].to(device),
                t_embs["t_glob"][p_idx].to(device),
                t_embs["t_tok"][p_idx].to(device),
                t_embs["tok_mask"][p_idx].to(device),
            ).cpu()
            for k, orig_i in enumerate(p_idx):
                if not valid_all[m_idx[k]]:
                    sim[k, :] = -1e4
            top5 = sim.topk(5, dim=-1).indices
            for k, orig_i in enumerate(p_idx):
                eval_mask[orig_i] = True
                mi = m_idx[k]
                closed_flags.append(1.0 if closed_all[mi] else 0.0)
                if not valid_all[mi]:
                    continue
                act_f = frames_all[mi]
                ef = exp_lens[orig_i]
                dp_old = duration_penalty(act_f, ef)
                dp_tight = _tight_dur_pen(act_f, ef, min_exp=9.0)
                h1 = 1.0 if int(top5[k, 0]) == k else 0.0
                h5 = 1.0 if k in top5[k].tolist() else 0.0
                r1_by_p[orig_i] = h1
                r5_by_p[orig_i] = h5
                pen_old_by_p[orig_i] = h1 * dp_old
                pen_tight_by_p[orig_i] = h1 * dp_tight
                ratios.append(act_f / max(ef, 12.0))
                sims.append(float(sim[k, k].item()))

    kept = [i for i in range(n) if eval_mask[i]]
    r1_v = [r1_by_p[i] for i in kept]
    r5_v = [r5_by_p[i] for i in kept]
    po_v = [pen_old_by_p[i] for i in kept]
    pt_v = [pen_tight_by_p[i] for i in kept]

    summary = {
        "n_evaluated": len(kept),
        "raw_len32_r1": _boot_mean_ci(r1_v, seed=seed),
        "raw_len32_r5": _boot_mean_ci(r5_v, seed=seed + 1),
        "pen_len32_r1_old_0.5_2.0": _boot_mean_ci(po_v, seed=seed + 2),
        "pen_len32_r1_tight_0.75_1.30": _boot_mean_ci(pt_v, seed=seed + 3),
        "clean_stop_rate": _boot_mean_ci(closed_flags, seed=seed + 4),
        "duration_ratio": _ratio_dist(ratios, seed=seed + 5),
        "mean_sim": round(float(np.mean(sims)), 4) if sims else 0.0,
    }
    per_item = {"r1": r1_v, "r5": r5_v, "pen_old": po_v, "pen_tight": pt_v}
    return summary, per_item


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Diagnostics A (Best-of-8 transfer) and B (3c spread decomposition).")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--hf-data-repo", type=str, default="iamaakar/asl")
    p.add_argument("--mogloss-dir", type=Path, default=Path("/vol/mogloss"))
    p.add_argument("--vol-root", type=Path, default=Path("/vol"))
    p.add_argument("--n-test-per-corpus", type=int, default=256)
    p.add_argument("--k-rollouts", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-json", type=Path, default=Path("/vol/eval/diag_ab_rollouts_cache.json"))
    p.add_argument("--reuse-cache", action="store_true")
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
    snap = Path(
        snapshot_download(
            repo_id=args.hf_data_repo,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/train_v2/*.parquet",
                "how2sign/val_v2/*.parquet",
                "how2sign/test_v2/*.parquet",
                "tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt",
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

    # 1. Select exact Diag A test clips (256 H2S test_v2 + 256 OpenASL test_unseen, seed=42)
    rng = random.Random(args.seed)
    h2s_test = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    h2s_test = [c for c in h2s_test if (c.get("english") or "").strip() and 9 <= len(c["xy"]) <= 240]
    h2s_test.sort(key=lambda c: c["clip_id"])
    rng.shuffle(h2s_test)
    n_h2s = (min(args.n_test_per_corpus, len(h2s_test)) // 32) * 32
    h2s_clips = h2s_test[:n_h2s]

    oa_unseen = _load_mogloss_or_parquet_dir(args.mogloss_dir / "openasl" / "test_unseen")
    oa_unseen = [c for c in oa_unseen if c["english"] and 9 <= len(c["xy"]) <= 240]
    oa_unseen.sort(key=lambda c: c["clip_id"])
    rng.shuffle(oa_unseen)
    n_oa = (min(args.n_test_per_corpus, len(oa_unseen)) // 32) * 32
    oa_clips = oa_unseen[:n_oa]

    # 2. Select exact Step 3c non-leaking training prompts (50 H2S + 50 OpenASL + 20 YT-ASL, seed=42)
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

    train_3c_meta: list[dict[str, Any]] = []
    for corpus, pool, cnt in (("how2sign", h2s_tr, 50), ("openasl", oa_tr, 50), ("youtube_asl", yt_tr, 20)):
        for c in pool[:cnt]:
            train_3c_meta.append(
                {
                    "corpus": corpus,
                    "clip_id": c["clip_id"],
                    "english": c["english"],
                    "ref_frames": int(len(c["xy"])),
                    "expected_frames": float(expected_frames_for_english(c["english"])),
                }
            )

    print(
        f"[diag_ab] Prompt counts: diagA_h2s={len(h2s_clips)}x{args.k_rollouts}, "
        f"diagA_oa={len(oa_clips)}x{args.k_rollouts}, diagB_3c={len(train_3c_meta)}x{args.k_rollouts}",
        flush=True,
    )

    # 3. Generate ALL K=8 rollouts in ONE clean subprocess vLLM call (or reuse cached JSON)
    gen_sec = 0.0
    if args.reuse_cache and args.cache_json.exists():
        vllm_outs = json.loads(args.cache_json.read_text(encoding="utf-8"))
        print(f"[diag_ab] Reused cached rollouts from {args.cache_json}", flush=True)
    else:
        sp_grpo = {"temperature": 0.88, "top_p": 0.94, "repetition_penalty": 1.06, "max_tokens": 650}
        groups_payload = [
            {
                "name": "diagA_h2s",
                "prompts": [prompt_fluent_sentence(c["english"]) for c in h2s_clips],
                "k": args.k_rollouts,
                "sampling": sp_grpo,
            },
            {
                "name": "diagA_oa",
                "prompts": [prompt_fluent_sentence(c["english"]) for c in oa_clips],
                "k": args.k_rollouts,
                "sampling": sp_grpo,
            },
            {
                "name": "diagB_3c",
                "prompts": [prompt_fluent_sentence(m["english"]) for m in train_3c_meta],
                "k": args.k_rollouts,
                "sampling": sp_grpo,
            },
        ]
        groups_json = Path("/tmp/diag_ab_vllm_groups.json")
        outs_json = Path("/tmp/diag_ab_vllm_outs.json")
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
        print(f"[diag_ab] Launching clean subprocess vLLM: {' '.join(cmd)}", flush=True)
        t_gen = time.time()
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"run_vllm_batch failed with exit code {proc.returncode}")
        gen_sec = round(time.time() - t_gen, 1)
        vllm_outs = json.loads(outs_json.read_text(encoding="utf-8"))
        args.cache_json.parent.mkdir(parents=True, exist_ok=True)
        args.cache_json.write_text(json.dumps(vllm_outs), encoding="utf-8")
        print(f"[diag_ab] Cached raw rollouts -> {args.cache_json} (gen_sec={gen_sec}s)", flush=True)

    # 4. Load FSQ v8 + Matcher v4 (Eval Judge & RL Reward) on GPU
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fckpt = torch.load(_vol_or_snap("tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt"), map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    matcher_ev, tok_ev, _ = load_matcher_checkpoint(_vol_or_snap("eval/matcher_v4_eval_judge"), device=device)
    matcher_rl, tok_rl, _ = load_matcher_checkpoint(_vol_or_snap("eval/matcher_v4_rl_reward"), device=device)

    # Pre-encode the 120 training prompt texts as strictly out-of-pool foil bank for Diag A AND for Diag B!
    tr_texts = [m["english"] for m in train_3c_meta]
    tr_exp_lens = np.array([m["expected_frames"] for m in train_3c_meta], dtype=np.float32)
    tr_t_rl = _encode_texts(matcher_rl, tok_rl, tr_texts, device)
    tr_t_ev = _encode_texts(matcher_ev, tok_ev, tr_texts, device)

    def _decode_k8_flat(comps_nested: list[list[str]], exp_lens: list[float]) -> dict[str, Any]:
        xys: list[np.ndarray | None] = []
        valid: list[bool] = []
        frames: list[int] = []
        closed: list[bool] = []
        ratios: list[float] = []
        dur_pens: list[float] = []
        afs: list[float] = []
        for pi, comps in enumerate(comps_nested):
            ef = float(exp_lens[pi])
            for comp in comps:
                cl = (comp or "").lower()
                is_cl = ("</motion>" in cl) or ("</sign>" in cl)
                closed.append(is_cl)
                _, merged, _ = fsq.parse_interleaved_signs(comp)
                codes = merged if len(merged["torso"]) >= 3 else fsq.text_to_codes(comp)[0]
                if len(codes["torso"]) < 3:
                    xys.append(None)
                    valid.append(False)
                    frames.append(0)
                    ratios.append(0.0)
                    dur_pens.append(0.0)
                    afs.append(0.0)
                else:
                    xy = fsq.decode_clip(codes)
                    xys.append(xy)
                    valid.append(True)
                    frames.append(int(len(xy)))
                    ratios.append(len(xy) / max(ef, 9.0))
                    dur_pens.append(_tight_dur_pen(len(xy), ef, min_exp=9.0))
                    afs.append(_anti_freeze(codes))
        return {
            "xys": xys,
            "valid": valid,
            "frames": frames,
            "closed": closed,
            "ratios": ratios,
            "dur_pens": dur_pens,
            "afs": afs,
        }

    # =========================================================================
    # DIAGNOSTIC A: Best-of-8 Transfer Test (How2Sign 256 & OpenASL 256)
    # =========================================================================
    def _run_diag_a_corpus(
        name: str,
        clips: list[dict[str, Any]],
        comps_k8: list[list[str]],
        c_seed: int,
    ) -> dict[str, Any]:
        texts = [c["english"] for c in clips]
        exp_lens = [float(expected_frames_for_english(t)) for t in texts]
        exp_arr = np.array(exp_lens, dtype=np.float32)
        n = len(clips)
        K = args.k_rollouts

        dec = _decode_k8_flat(comps_k8, exp_lens)
        t_rl = _encode_texts(matcher_rl, tok_rl, texts, device)
        t_ev = _encode_texts(matcher_ev, tok_ev, texts, device)
        m_rl = _encode_motions(matcher_rl, dec["xys"], device)
        m_ev = _encode_motions(matcher_ev, dec["xys"], device)

        # Selectors:
        # 1. rl_best_train_foils (PRIMARY, zero test-foil peek): exact GRPO reward using 31 nearest-duration foils from training pool
        # 2. rl_best_inpool_foils: exact GRPO reward using 31 nearest-duration foils from the test pool
        # 3. rl_content_only_best: content_r ONLY (no dur_pen/clean_stop/af), training foils
        # 4. rl_in_window_best: restrict to clean_stop=1 & ratio in [0.75, 1.30] if any exist, else fallback to rl_best_train_foils
        # 5. eval_judge_best_train_foils (UPPER BOUND): disjoint eval_judge with same training foils & GRPO formula
        # 6. eval_judge_oracle_inpool: eval_judge with in-pool foils (strict oracle upper bound)
        sel_rl_tr: list[int] = []
        sel_rl_in: list[int] = []
        sel_rl_content: list[int] = []
        sel_rl_inwin: list[int] = []
        sel_ev_tr: list[int] = []
        sel_ev_in: list[int] = []
        inwin_avail_flags: list[float] = []

        for i in range(n):
            flat_ids = [i * K + r for r in range(K)]
            # 31 nearest-duration foils from training pool (zero test leakage!)
            tr_d = np.abs(tr_exp_lens - exp_arr[i])
            tr_foils = np.argsort(tr_d)[:31].tolist()
            # 31 nearest-duration foils from same test pool
            in_d = np.abs(exp_arr - exp_arr[i])
            in_d[i] = 1e9
            in_foils = np.argsort(in_d)[:31].tolist()

            c_rl_tr, _, _, _ = _compute_contrastive_terms(matcher_rl, m_rl, flat_ids, t_rl, i, tr_t_rl, tr_foils, device)
            c_rl_in, _, _, _ = _compute_contrastive_terms(matcher_rl, m_rl, flat_ids, t_rl, i, t_rl, in_foils, device)
            c_ev_tr, _, _, _ = _compute_contrastive_terms(matcher_ev, m_ev, flat_ids, t_ev, i, tr_t_ev, tr_foils, device)
            c_ev_in, _, _, _ = _compute_contrastive_terms(matcher_ev, m_ev, flat_ids, t_ev, i, t_ev, in_foils, device)

            def _apply_gates(content_vals: list[float]) -> list[float]:
                out = []
                for r, cv in enumerate(content_vals):
                    fi = flat_ids[r]
                    if not dec["valid"][fi]:
                        out.append(0.0)
                    else:
                        cs = 1.0 if dec["closed"][fi] else 0.25
                        out.append(float(np.clip(cv * dec["dur_pens"][fi] * cs * (0.3 + 0.7 * dec["afs"][fi]), 0.0, 1.0)))
                return out

            r_rl_tr = _apply_gates(c_rl_tr)
            r_rl_in = _apply_gates(c_rl_in)
            r_ev_tr = _apply_gates(c_ev_tr)
            r_ev_in = _apply_gates(c_ev_in)

            sel_rl_tr.append(flat_ids[int(np.argmax(r_rl_tr))])
            sel_rl_in.append(flat_ids[int(np.argmax(r_rl_in))])
            sel_rl_content.append(flat_ids[int(np.argmax([c if dec["valid"][flat_ids[r]] else -1.0 for r, c in enumerate(c_rl_tr)]))])
            sel_ev_tr.append(flat_ids[int(np.argmax(r_ev_tr))])
            sel_ev_in.append(flat_ids[int(np.argmax(r_ev_in))])

            elig_r = [
                r
                for r in range(K)
                if dec["valid"][flat_ids[r]]
                and dec["closed"][flat_ids[r]]
                and (0.75 <= dec["ratios"][flat_ids[r]] <= 1.30)
            ]
            inwin_avail_flags.append(1.0 if elig_r else 0.0)
            if elig_r:
                best_r = max(elig_r, key=lambda r: c_rl_tr[r])
                sel_rl_inwin.append(flat_ids[best_r])
            else:
                sel_rl_inwin.append(flat_ids[int(np.argmax(r_rl_tr))])

        # Evaluate ALL 8 individual single-sample slots (r=0..7) on eval_judge & rl_reward to get unbiased random_single!
        slot_ev_summaries, slot_ev_items = [], []
        slot_rl_items = []
        for r in range(K):
            slot_ids = [i * K + r for i in range(n)]
            s_ev, pi_ev = _eval_selected_len32(
                matcher_ev, t_ev, m_ev, slot_ids, dec["valid"], dec["frames"], dec["closed"], exp_lens, device, seed=c_seed + r * 10
            )
            _, pi_rl = _eval_selected_len32(
                matcher_rl, t_rl, m_rl, slot_ids, dec["valid"], dec["frames"], dec["closed"], exp_lens, device, seed=c_seed + 100 + r * 10
            )
            slot_ev_summaries.append(s_ev)
            slot_ev_items.append(pi_ev)
            slot_rl_items.append(pi_rl)

        avg8_ev_r1 = np.mean([x["r1"] for x in slot_ev_items], axis=0).tolist()
        avg8_ev_r5 = np.mean([x["r5"] for x in slot_ev_items], axis=0).tolist()
        avg8_ev_pt = np.mean([x["pen_tight"] for x in slot_ev_items], axis=0).tolist()
        avg8_rl_r1 = np.mean([x["r1"] for x in slot_rl_items], axis=0).tolist()

        random_single_avg8 = {
            "n_evaluated": len(avg8_ev_r1),
            "eval_judge": {
                "raw_len32_r1": _boot_mean_ci(avg8_ev_r1, seed=c_seed + 200),
                "raw_len32_r5": _boot_mean_ci(avg8_ev_r5, seed=c_seed + 201),
                "pen_len32_r1_tight_0.75_1.30": _boot_mean_ci(avg8_ev_pt, seed=c_seed + 202),
                "per_slot_raw_r1": [s["raw_len32_r1"]["mean"] for s in slot_ev_summaries],
            },
            "rl_reward_self": {
                "raw_len32_r1": _boot_mean_ci(avg8_rl_r1, seed=c_seed + 203),
            },
        }

        selectors = {
            "random_single_slot0": [i * K + 0 for i in range(n)],
            "rl_reward_best_of_8_train_foils": sel_rl_tr,
            "rl_reward_best_of_8_inpool_foils": sel_rl_in,
            "rl_reward_content_only_best_of_8": sel_rl_content,
            "rl_reward_in_window_best_of_8": sel_rl_inwin,
            "eval_judge_best_of_8_train_foils": sel_ev_tr,
            "eval_judge_oracle_inpool_foils": sel_ev_in,
        }

        sel_results: dict[str, Any] = {}
        sel_ev_items: dict[str, dict[str, list[float]]] = {}
        for s_idx, (sname, sids) in enumerate(selectors.items()):
            ev_sum, ev_pi = _eval_selected_len32(
                matcher_ev, t_ev, m_ev, sids, dec["valid"], dec["frames"], dec["closed"], exp_lens, device, seed=c_seed + 300 + s_idx * 20
            )
            rl_sum, _ = _eval_selected_len32(
                matcher_rl, t_rl, m_rl, sids, dec["valid"], dec["frames"], dec["closed"], exp_lens, device, seed=c_seed + 500 + s_idx * 20
            )
            sel_ev_items[sname] = ev_pi
            sel_results[sname] = {
                "eval_judge": ev_sum,
                "rl_reward_self": {
                    "raw_len32_r1": rl_sum["raw_len32_r1"],
                    "raw_len32_r5": rl_sum["raw_len32_r5"],
                    "pen_len32_r1_tight_0.75_1.30": rl_sum["pen_len32_r1_tight_0.75_1.30"],
                },
                "reward_minus_judge_raw_r1_gap": round(
                    rl_sum["raw_len32_r1"]["mean"] - ev_sum["raw_len32_r1"]["mean"], 4
                ),
            }

        # Paired bootstrap transfer tests on eval_judge!
        def _transfer_stats(cand_name: str, t_seed: int) -> dict[str, Any]:
            pi = sel_ev_items[cand_name]
            j_r1 = sel_results["eval_judge_best_of_8_train_foils"]["eval_judge"]["raw_len32_r1"]["mean"]
            s_r1 = random_single_avg8["eval_judge"]["raw_len32_r1"]["mean"]
            c_r1 = sel_results[cand_name]["eval_judge"]["raw_len32_r1"]["mean"]
            eff = round(100.0 * (c_r1 - s_r1) / max(j_r1 - s_r1, 1e-6), 2)
            return {
                "delta_raw_r1_vs_single_avg8": _paired_boot_diff(pi["r1"], avg8_ev_r1, seed=t_seed),
                "delta_raw_r5_vs_single_avg8": _paired_boot_diff(pi["r5"], avg8_ev_r5, seed=t_seed + 1),
                "delta_tight_pen_r1_vs_single_avg8": _paired_boot_diff(pi["pen_tight"], avg8_ev_pt, seed=t_seed + 2),
                "delta_raw_r1_vs_slot0": _paired_boot_diff(pi["r1"], sel_ev_items["random_single_slot0"]["r1"], seed=t_seed + 3),
                "transfer_efficiency_pct_of_judge_headroom": eff,
            }

        return {
            "corpus": name,
            "n_prompts": n,
            "k_rollouts": K,
            "frac_prompts_with_ge1_in_window_sample": _boot_mean_ci(inwin_avail_flags, seed=c_seed + 700),
            "random_single_avg8": random_single_avg8,
            "selectors": sel_results,
            "paired_transfer_tests_on_eval_judge": {
                "rl_reward_best_of_8_train_foils": _transfer_stats("rl_reward_best_of_8_train_foils", c_seed + 800),
                "rl_reward_best_of_8_inpool_foils": _transfer_stats("rl_reward_best_of_8_inpool_foils", c_seed + 820),
                "rl_reward_content_only_best_of_8": _transfer_stats("rl_reward_content_only_best_of_8", c_seed + 840),
                "rl_reward_in_window_best_of_8": _transfer_stats("rl_reward_in_window_best_of_8", c_seed + 860),
                "eval_judge_best_of_8_train_foils": _transfer_stats("eval_judge_best_of_8_train_foils", c_seed + 880),
            },
        }

    diag_a_h2s = _run_diag_a_corpus("how2sign_test_v2", h2s_clips, vllm_outs["diagA_h2s"], c_seed=args.seed + 1000)
    diag_a_oa = _run_diag_a_corpus("openasl_test_unseen", oa_clips, vllm_outs["diagA_oa"], c_seed=args.seed + 2000)

    # =========================================================================
    # DIAGNOSTIC B: 3c Spread Decomposition (clean_stop=1 & ratio in [0.75, 1.30])
    # =========================================================================
    dec_3c = _decode_k8_flat(vllm_outs["diagB_3c"], tr_exp_lens.tolist())
    m_rl_3c = _encode_motions(matcher_rl, dec_3c["xys"], device)
    m_ev_3c = _encode_motions(matcher_ev, dec_3c["xys"], device)

    n3c = len(train_3c_meta)
    K = args.k_rollouts
    b_groups: list[dict[str, Any]] = []
    all_elig_content: list[float] = []
    all_elig_ratios: list[float] = []
    all_elig_ev_content: list[float] = []

    for i in range(n3c):
        flat_ids = [i * K + r for r in range(K)]
        dists = np.abs(tr_exp_lens - tr_exp_lens[i])
        dists[i] = 1e9
        neg_idx = np.argsort(dists)[:31].tolist()

        c_rl, m_rl_v, rk_rl_v, ps_rl_v = _compute_contrastive_terms(matcher_rl, m_rl_3c, flat_ids, tr_t_rl, i, tr_t_rl, neg_idx, device)
        c_ev, _, _, _ = _compute_contrastive_terms(matcher_ev, m_ev_3c, flat_ids, tr_t_ev, i, tr_t_ev, neg_idx, device)

        full_rews = []
        elig_c, elig_m, elig_rk, elig_ps, elig_ev_c = [], [], [], [], []
        for r in range(K):
            fi = flat_ids[r]
            if not dec_3c["valid"][fi]:
                full_rews.append(0.0)
                continue
            cs = 1.0 if dec_3c["closed"][fi] else 0.25
            fr = float(np.clip(c_rl[r] * dec_3c["dur_pens"][fi] * cs * (0.3 + 0.7 * dec_3c["afs"][fi]), 0.0, 1.0))
            full_rews.append(fr)
            if dec_3c["closed"][fi] and (0.75 <= dec_3c["ratios"][fi] <= 1.30):
                elig_c.append(c_rl[r])
                elig_m.append(m_rl_v[r])
                elig_rk.append(rk_rl_v[r])
                elig_ps.append(ps_rl_v[r])
                elig_ev_c.append(c_ev[r])
                all_elig_content.append(c_rl[r])
                all_elig_ratios.append(dec_3c["ratios"][fi])
                all_elig_ev_content.append(c_ev[r])

        n_el = len(elig_c)
        ev_lift = None
        if n_el >= 2:
            best_el_i = int(np.argmax(elig_c))
            ev_lift = float(elig_ev_c[best_el_i] - float(np.mean(elig_ev_c)))

        b_groups.append(
            {
                "corpus": train_3c_meta[i]["corpus"],
                "full_std": float(np.std(full_rews)),
                "n_eligible": n_el,
                "content_std": float(np.std(elig_c)) if n_el >= 2 else None,
                "content_spread": float(max(elig_c) - min(elig_c)) if n_el >= 2 else None,
                "content_best": float(max(elig_c)) if n_el >= 1 else None,
                "content_worst": float(min(elig_c)) if n_el >= 1 else None,
                "margin_std": float(np.std(elig_m)) if n_el >= 2 else None,
                "rank_std": float(np.std(elig_rk)) if n_el >= 2 else None,
                "pos_s_std": float(np.std(elig_ps)) if n_el >= 2 else None,
                "ev_judge_best_minus_mean_within_eligible": ev_lift,
            }
        )

    def _summarize_diag_b(recs: list[dict[str, Any]], b_seed: int) -> dict[str, Any]:
        ge2 = [r for r in recs if r["n_eligible"] >= 2]
        return {
            "n_total_groups": len(recs),
            "full_reward_frac_std_gt_0.05": _boot_mean_ci([1.0 if r["full_std"] > 0.05 else 0.0 for r in recs], seed=b_seed),
            "total_eligible_rollouts": int(sum(r["n_eligible"] for r in recs)),
            "mean_eligible_per_group": _boot_mean_ci([float(r["n_eligible"]) for r in recs], seed=b_seed + 1),
            "n_groups_ge1_eligible": sum(r["n_eligible"] >= 1 for r in recs),
            "n_groups_ge2_eligible": len(ge2),
            "n_groups_ge3_eligible": sum(r["n_eligible"] >= 3 for r in recs),
            "n_groups_ge4_eligible": sum(r["n_eligible"] >= 4 for r in recs),
            "frac_groups_ge2_eligible": _boot_mean_ci([1.0 if r["n_eligible"] >= 2 else 0.0 for r in recs], seed=b_seed + 2),
            "among_ge2_eligible": {
                "n": len(ge2),
                "frac_content_std_gt_0.05": _boot_mean_ci(
                    [1.0 if float(r["content_std"]) > 0.05 else 0.0 for r in ge2], seed=b_seed + 3
                ),
                "frac_content_spread_ge_0.10": _boot_mean_ci(
                    [1.0 if float(r["content_spread"]) >= 0.10 else 0.0 for r in ge2], seed=b_seed + 4
                ),
                "mean_content_std": _boot_mean_ci([float(r["content_std"]) for r in ge2], seed=b_seed + 5),
                "mean_content_spread": _boot_mean_ci([float(r["content_spread"]) for r in ge2], seed=b_seed + 6),
                "mean_content_best": _boot_mean_ci([float(r["content_best"]) for r in ge2], seed=b_seed + 7),
                "mean_content_worst": _boot_mean_ci([float(r["content_worst"]) for r in ge2], seed=b_seed + 8),
                "subterm_mean_std": {
                    "margin_r": _boot_mean_ci([float(r["margin_std"]) for r in ge2], seed=b_seed + 9),
                    "rank_r": _boot_mean_ci([float(r["rank_std"]) for r in ge2], seed=b_seed + 10),
                    "pos_s_norm": _boot_mean_ci([float(r["pos_s_std"]) for r in ge2], seed=b_seed + 11),
                },
                "eval_judge_content_lift_for_rl_best_vs_elig_mean": _boot_mean_ci(
                    [float(r["ev_judge_best_minus_mean_within_eligible"]) for r in ge2], seed=b_seed + 12
                ),
            },
            "of_all_groups_ge2_and_content_std_gt_0.05": _boot_mean_ci(
                [1.0 if (r["n_eligible"] >= 2 and float(r["content_std"]) > 0.05) else 0.0 for r in recs], seed=b_seed + 13
            ),
        }

    corr_content_ratio = (
        round(float(np.corrcoef(all_elig_content, all_elig_ratios)[0, 1]), 4) if len(all_elig_content) >= 5 else 0.0
    )
    corr_rl_ev_content = (
        round(float(np.corrcoef(all_elig_content, all_elig_ev_content)[0, 1]), 4) if len(all_elig_content) >= 5 else 0.0
    )

    diag_b = {
        "eligibility_filter": "clean_stop == 1 AND 0.75 <= duration_ratio <= 1.30",
        "content_formula": "0.50 * margin_r + 0.35 * rank_r + 0.15 * clip((pos_s + 0.2) / 0.8, 0, 1)",
        "overall": _summarize_diag_b(b_groups, args.seed + 3000),
        "within_eligible_corr_content_vs_duration_ratio": corr_content_ratio,
        "within_eligible_corr_rl_content_vs_eval_judge_content": corr_rl_ev_content,
        "by_corpus": {
            corp: _summarize_diag_b([r for r in b_groups if r["corpus"] == corp], args.seed + 3100 + ci * 20)
            for ci, corp in enumerate(("how2sign", "openasl", "youtube_asl"))
        },
    }

    report = {
        "schema": "asl_puppet.grpo_gate_diagnostics.v1",
        "model": args.model,
        "seed": args.seed,
        "vllm_gen_sec": gen_sec,
        "total_sec": round(time.time() - t0, 1),
        "diagnostic_a_best_of_8_transfer": {
            "how2sign_test_v2": diag_a_h2s,
            "openasl_test_unseen": diag_a_oa,
        },
        "diagnostic_b_3c_spread_decomposition": diag_b,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[diag_ab] DONE in {report['total_sec']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
