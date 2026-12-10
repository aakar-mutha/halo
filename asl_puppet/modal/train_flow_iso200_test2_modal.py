"""Test 2: Clean Controlled Isolated-200 Supervised Flow-Matching Experiment (Arm A vs. Arm B).

Tests the core scientific hypothesis with zero confounding perceptual losses:
  1. Isolated signs ONLY, plain supervised Rectified Flow (`vel_weight=0.30`, `dur_weight=0.15`,
     NO recognizer loss, NO matcher loss).
  2. Top-200 glosses with the most training clips (ASL-Citizen train + WLASL-2000 train,
     strictly intersected with Recognizer v4 vocab & unseen-signer ASL-Citizen val).
  3. Two controlled arms changing ONLY the conditioning representation:
       - Arm A: Learned gloss embedding (`nn.Embedding(200, 4 * 384)` trained jointly).
       - Arm B: Frozen `BAAI/bge-small-en-v1.5` on lowercase gloss name.
  4. Train each arm until held-out unseen-signer validation flow loss plateaus (patience=6 checks,
     evaluated every 1,000 steps, up to 30,000 steps, best-EMA checkpoint saved).
  5. Score on held-out unseen signers (`asl_citizen/val`) with BOTH recognizers
     (`eval_judge_resnet_v4` + `rl_reward_conformer_v4`), reporting BOTH full 2,731-way AND
     restricted 200-way Top-1/Top-5 alongside:
       - Real raw clip ceiling
       - Real clip FSQ-v8 continuous round-trip ceiling
       - Real clip FSQ-v8 quantized round-trip ceiling
  6. Export 20 side-by-side signs (`pred` vs. `real`) for direct human inspection.

Usage:
    modal run asl_puppet/modal/train_flow_iso200_test2_modal.py
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _exact_variant_key(gloss: str) -> str:
    """Keep ASL-Citizen variant numbers intact (e.g. PINEAPPLE1 != PINEAPPLE4) while normalizing spaces."""
    return re.sub(r"[^A-Z0-9]", "", (gloss or "").strip().upper())

import modal

APP_NAME = "asl-puppet-flow-test2-iso200"
DATA_REPO = "iamaakar/asl"
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("asl-puppet-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

flow_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "scipy",
        "pyarrow",
        "transformers",
        "huggingface_hub",
    )
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)


@app.function(
    image=flow_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/vol": data_vol},
    secrets=[hf_secret],
)
def run_iso200_test2(
    num_glosses: int = 200,
    max_steps: int = 30000,
    eval_every: int = 1000,
    patience: int = 6,
    batch_size: int = 128,
    lr: float = 3e-4,
    seed: int = 42,
    run_arm_a: bool = True,
    run_arm_b: bool = True,
    keep_variants: bool = True,
) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer

    from asl_puppet.eval.eval_intelligibility_v3 import _load_mogloss_or_parquet_dir
    from asl_puppet.eval.sign_recognizer import (
        canonical_to_stokoe_v4_features,
        load_recognizer_checkpoint,
    )
    from asl_puppet.synthesis.flow_pose_generator import (
        ASLFlowPoseGenerator,
        FlowGeneratorConfig,
        decode_fsq_latents_to_xy,
        encode_clips_to_fsq_latents,
        save_flow_checkpoint,
    )
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer, PART_NAMES
    from asl_puppet.tokenizer.train_fsq import _xy_to_viewer_entry

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data_vol.reload()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    mg = Path("/vol/mogloss")

    # 1. Load frozen FSQ-v8 handsharp tokenizer
    tok_pt = Path("/vol/tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt")
    if not tok_pt.exists():
        tok_pt = Path(hf_hub_download(DATA_REPO, "tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt", repo_type="dataset", token=tok_hf))
    fckpt = torch.load(tok_pt, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    part_dims = tuple(len(fsq.config.levels_for(name)) for name in PART_NAMES)
    latent_dim = sum(part_dims)
    stride = int(fsq.config.stride)
    print(f"[test2] Loaded FSQ-v8: part_dims={part_dims} latent_dim={latent_dim} stride={stride}", flush=True)

    # 2. Load BOTH held-out recognizers (ResNet eval_judge + Conformer rl_reward)
    eval_recog, judge_vocab, _ = load_recognizer_checkpoint(
        Path("/vol/eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt"), device=device
    )
    rl_recog, rl_vocab, _ = load_recognizer_checkpoint(
        Path("/vol/eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt"), device=device
    )
    key_fn = _exact_variant_key if keep_variants else normalize_gloss_key
    judge_norm_to_idx: dict[str, int] = {}
    for idx, g in enumerate(judge_vocab):
        judge_norm_to_idx.setdefault(key_fn(g), idx)
    rl_norm_to_idx: dict[str, int] = {}
    for idx, g in enumerate(rl_vocab):
        rl_norm_to_idx.setdefault(key_fn(g), idx)
    shared_vocab = set(judge_norm_to_idx.keys()) & set(rl_norm_to_idx.keys())

    # 3. Load ASL-Citizen train + WLASL train + unseen-signer ASL-Citizen val
    cit_tr = _load_mogloss_or_parquet_dir(mg / "asl_citizen" / "train")
    wlasl_tr = _load_mogloss_or_parquet_dir(mg / "wlasl2000_annotation_cut" / "train")
    cit_val = _load_mogloss_or_parquet_dir(mg / "asl_citizen" / "val")

    train_by_gloss: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for src, pool in (("cit", cit_tr), ("wlasl", wlasl_tr)):
        for c in pool:
            g = key_fn(c.get("gloss", ""))
            if g in shared_vocab and 6 <= len(c["xy"]) <= 90:
                c_copy = dict(c)
                c_copy["norm_gloss"] = g
                c_copy["src"] = src
                train_by_gloss[g].append(c_copy)

    val_by_gloss: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cit_val:
        g = key_fn(c.get("gloss", ""))
        if g in shared_vocab and 6 <= len(c["xy"]) <= 90:
            c_copy = dict(c)
            c_copy["norm_gloss"] = g
            val_by_gloss[g].append(c_copy)

    # Pick the exact top-200 glosses by training clip count that ALSO have unseen-signer val clips
    eligible = [g for g in train_by_gloss if len(val_by_gloss[g]) >= 1]
    eligible.sort(key=lambda g: (-len(train_by_gloss[g]), g))
    top_glosses = eligible[:num_glosses]
    gloss_to_id = {g: i for i, g in enumerate(top_glosses)}

    train_clips: list[dict[str, Any]] = []
    val_clips_all: list[dict[str, Any]] = []
    val_clips_1per: list[dict[str, Any]] = []
    counts_train = [len(train_by_gloss[g]) for g in top_glosses]
    rng = random.Random(seed)
    for g in top_glosses:
        train_clips.extend(train_by_gloss[g])
        vlist = list(val_by_gloss[g])
        vlist.sort(key=lambda c: c["clip_id"])
        val_clips_all.extend(vlist)
        val_clips_1per.append(vlist[0])

    print(
        f"[test2] Selected top-{len(top_glosses)} glosses | train_clips={len(train_clips):,} "
        f"(min={min(counts_train)}, median={int(np.median(counts_train))}, max={max(counts_train)} clips/gloss) | "
        f"val_clips_all={len(val_clips_all):,} (1-per-gloss={len(val_clips_1per)})",
        flush=True,
    )
    print(f"[test2] Top 15 glosses: {[(g, len(train_by_gloss[g])) for g in top_glosses[:15]]}", flush=True)

    # Encode ALL train & val clips into continuous FSQ-v8 latents once
    t_enc = time.time()
    train_lats = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in train_clips], device=device, batch_size=128)
    val_lats_all = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in val_clips_all], device=device, batch_size=128)
    val_lats_1per = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in val_clips_1per], device=device, batch_size=128)

    train_data = [
        {"lat": lat, "gid": gloss_to_id[c["norm_gloss"]], "gloss": c["norm_gloss"]}
        for c, lat in zip(train_clips, train_lats, strict=True)
        if 2 <= len(lat) <= 40
    ]
    val_data_all = [
        {"lat": lat, "gid": gloss_to_id[c["norm_gloss"]], "gloss": c["norm_gloss"]}
        for c, lat in zip(val_clips_all, val_lats_all, strict=True)
        if 2 <= len(lat) <= 40
    ]
    print(f"[test2] Encoded train={len(train_data):,} val={len(val_data_all):,} latents in {time.time() - t_enc:.1f}s", flush=True)

    # 4. Helper to score ANY clip list with BOTH full 2,731-way AND restricted 200-way Top-1/Top-5!
    judge_200_idx = torch.tensor([judge_norm_to_idx[g] for g in top_glosses], dtype=torch.long, device=device)
    rl_200_idx = torch.tensor([rl_norm_to_idx[g] for g in top_glosses], dtype=torch.long, device=device)

    @torch.no_grad()
    def _score_recognizer(
        recog: nn.Module,
        norm_to_idx: dict[str, int],
        sub200_idx: torch.Tensor,
        xys: list[np.ndarray],
        glosses: list[str],
        bs: int = 64,
    ) -> dict[str, Any]:
        recog.eval()
        t1_full = t5_full = t1_200 = t5_200 = tot = 0
        per_item_200_hit: list[int] = []
        for s in range(0, len(xys), bs):
            bx = xys[s : s + bs]
            bg = glosses[s : s + bs]
            max_t = max(len(x) for x in bx)
            x_buf = np.zeros((len(bx), max_t, 123, 2), dtype=np.float32)
            m_buf = np.zeros((len(bx), max_t), dtype=np.bool_)
            for bi, x in enumerate(bx):
                x_buf[bi, : len(x)] = x
                m_buf[bi, : len(x)] = True
            logits = recog(torch.from_numpy(x_buf).to(device), torch.from_numpy(m_buf).to(device))
            # Full 2,731-way
            top5_f = torch.topk(logits, k=5, dim=-1).indices.cpu().tolist()
            # Restricted 200-way (exact 200 trained glosses; chance = 0.50%)
            logits_200 = logits.index_select(dim=-1, index=sub200_idx)
            top5_200 = torch.topk(logits_200, k=5, dim=-1).indices.cpu().tolist()
            for bi, g in enumerate(bg):
                tgt_full = norm_to_idx[g]
                tgt_200 = gloss_to_id[g]
                t1_full += int(top5_f[bi][0] == tgt_full)
                t5_full += int(tgt_full in top5_f[bi])
                h1 = int(top5_200[bi][0] == tgt_200)
                t1_200 += h1
                t5_200 += int(tgt_200 in top5_200[bi])
                per_item_200_hit.append(h1)
                tot += 1
        return {
            "n": tot,
            "top1_200way": round(t1_200 / max(tot, 1), 4),
            "top5_200way": round(t5_200 / max(tot, 1), 4),
            "top1_2731way": round(t1_full / max(tot, 1), 4),
            "top5_2731way": round(t5_full / max(tot, 1), 4),
            "_hits200": per_item_200_hit,
        }

    def _score_both(name: str, xys: list[np.ndarray], glosses: list[str]) -> dict[str, Any]:
        rj = _score_recognizer(eval_recog, judge_norm_to_idx, judge_200_idx, xys, glosses)
        rr = _score_recognizer(rl_recog, rl_norm_to_idx, rl_200_idx, xys, glosses)
        print(
            f"[EVAL] {name:34s} | ResNet Judge 200w={rj['top1_200way']*100:5.1f}% (T5={rj['top5_200way']*100:5.1f}%) "
            f"2731w={rj['top1_2731way']*100:5.1f}% | Conformer RL 200w={rr['top1_200way']*100:5.1f}% "
            f"(T5={rr['top5_200way']*100:5.1f}%) 2731w={rr['top1_2731way']*100:5.1f}%",
            flush=True,
        )
        return {
            "resnet_eval_judge": {k: v for k, v in rj.items() if k != "_hits200"},
            "conformer_rl": {k: v for k, v in rr.items() if k != "_hits200"},
            "_resnet_hits200": rj["_hits200"],
        }

    # 5. Compute exact held-out ceilings on the same 200 signs (1-per-gloss AND full val)!
    val_1per_glosses = [c["norm_gloss"] for c in val_clips_1per]
    val_1per_raw_xys = [c["xy"] for c in val_clips_1per]

    # FSQ-v8 continuous round-trip ceiling (exact space Flow Model 2 outputs!)
    val_1per_fsq_cont: list[np.ndarray] = []
    for c, lat in zip(val_clips_1per, val_lats_1per, strict=True):
        z_t = torch.from_numpy(lat.astype(np.float32)).unsqueeze(0).to(device)
        xy_d = decode_fsq_latents_to_xy(fsq, z_t, target_len=len(c["xy"]))[0].cpu().numpy().astype(np.float32)
        val_1per_fsq_cont.append(xy_d)

    # FSQ-v8 quantized round-trip ceiling
    val_1per_fsq_quant: list[np.ndarray] = []
    for c in val_clips_1per:
        codes = fsq.encode_clip(c["xy"])
        xy_q = fsq.decode_clip(codes, target_len=len(c["xy"]))
        val_1per_fsq_quant.append(xy_q)

    ceilings = {
        "real_raw_200": _score_both("ceiling:real_raw (200)", val_1per_raw_xys, val_1per_glosses),
        "real_fsq_v8_continuous_200": _score_both("ceiling:fsq_v8_continuous (200)", val_1per_fsq_cont, val_1per_glosses),
        "real_fsq_v8_quantized_200": _score_both("ceiling:fsq_v8_quantized (200)", val_1per_fsq_quant, val_1per_glosses),
    }

    # Precompute frozen bge-small embeddings for the 200 gloss names (Arm B)
    text_enc_name = "BAAI/bge-small-en-v1.5"
    text_tok = AutoTokenizer.from_pretrained(text_enc_name)
    text_enc = AutoModel.from_pretrained(text_enc_name, dtype=torch.bfloat16).to(device).eval()
    bge_enc = text_tok([g.lower() for g in top_glosses], padding=True, truncation=True, max_length=16, return_tensors="pt").to(device)
    with torch.no_grad():
        bge_out = text_enc(**bge_enc).last_hidden_state.float()  # [200, L_bge, 384]
        bge_mask = bge_enc["attention_mask"].bool()              # [200, L_bge]
        bge_glob = F.normalize(
            (bge_out * bge_mask.float().unsqueeze(-1)).sum(dim=1) / bge_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0),
            dim=-1,
        )  # [200, 384]
    text_dim = int(bge_out.shape[-1])
    del text_enc
    torch.cuda.empty_cache()

    # 6. Unified trainer for Arm A (learned gloss embedding) & Arm B (frozen bge-small)
    def _run_arm(arm_name: str, use_learned_emb: bool) -> dict[str, Any]:
        t_arm = time.time()
        torch.manual_seed(seed)
        np_rng = np.random.default_rng(seed)

        cfg = FlowGeneratorConfig(
            latent_dim=latent_dim,
            part_dims=part_dims,
            text_dim=text_dim,
            text_encoder_name="learned_gloss_emb" if use_learned_emb else text_enc_name,
            d_model=384,
            nhead=6,
            num_layers=8,
            ff_mult=4,
            dropout=0.10,
            max_steps=60,
            stride=stride,
        )
        model = ASLFlowPoseGenerator(cfg).to(device)

        n_tok_emb = 4
        gloss_emb: nn.Embedding | None = None
        params = list(model.parameters())
        if use_learned_emb:
            gloss_emb = nn.Embedding(num_glosses, n_tok_emb * text_dim).to(device)
            nn.init.normal_(gloss_emb.weight, std=0.02)
            params = params + list(gloss_emb.parameters())

        ema_model = copy.deepcopy(model).eval()
        ema_emb = copy.deepcopy(gloss_emb).eval() if gloss_emb is not None else None
        for p in ema_model.parameters():
            p.requires_grad_(False)
        if ema_emb is not None:
            for p in ema_emb.parameters():
                p.requires_grad_(False)

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
        warmup_steps = 500

        def _lr_mult(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

        def _cond_for_gids(gids_t: torch.Tensor, emb_mod: nn.Embedding | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            bsz = gids_t.shape[0]
            if emb_mod is not None:
                seq = emb_mod(gids_t).view(bsz, n_tok_emb, text_dim)
                mask = torch.ones((bsz, n_tok_emb), dtype=torch.bool, device=device)
                glob = seq.mean(dim=1)
                return seq, mask, glob
            return bge_out[gids_t], bge_mask[gids_t], bge_glob[gids_t]

        def _collate(items: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            max_t = max(len(x["lat"]) for x in items)
            z_buf = np.zeros((len(items), max_t, latent_dim), dtype=np.float32)
            m_buf = np.zeros((len(items), max_t), dtype=np.bool_)
            g_buf = np.zeros((len(items),), dtype=np.int64)
            for bi, x in enumerate(items):
                L = len(x["lat"])
                z_buf[bi, :L] = x["lat"].astype(np.float32)
                m_buf[bi, :L] = True
                g_buf[bi] = x["gid"]
            meta = torch.zeros((len(items), 5), dtype=torch.float32, device=device)
            meta[:, 4] = 1.0  # is_isolated
            wc = torch.ones((len(items),), dtype=torch.float32, device=device)
            return (
                torch.from_numpy(z_buf).to(device),
                torch.from_numpy(m_buf).to(device),
                torch.from_numpy(g_buf).to(device),
                meta,
                wc,
            )

        # Deterministic unseen-signer validation flow loss across fixed timesteps t in {0.2, 0.4, 0.6, 0.8}
        @torch.no_grad()
        def _eval_val_flow_loss() -> float:
            ema_model.eval()
            val_gen = torch.Generator(device=device).manual_seed(seed + 999)
            losses = []
            w_ch = ema_model.channel_weights.view(1, 1, -1)
            for s in range(0, min(len(val_data_all), 512), 128):
                sub = val_data_all[s : s + 128]
                z1, zm, gids, mv, _ = _collate(sub)
                tseq, tmask, tglob = _cond_for_gids(gids, ema_emb)
                for t_val in (0.2, 0.4, 0.6, 0.8):
                    eps = torch.randn(z1.shape, device=device, dtype=z1.dtype, generator=val_gen)
                    t_vec = torch.full((len(sub),), t_val, device=device, dtype=z1.dtype)
                    z_t = (1.0 - t_val) * eps + t_val * z1
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        v_pred = ema_model(z_t, t_vec, tseq, tmask, tglob, mv, z_mask=zm)
                    m = zm.float().unsqueeze(-1)
                    sq = (v_pred.float() - (z1 - eps)).pow(2) * w_ch
                    losses.append(float(((sq * m).sum() / (m * w_ch).sum().clamp_min(1.0)).item()))
            return float(np.mean(losses))

        # Balanced class sampling so all 200 glosses get equal representation per epoch!
        idxs_by_gid: list[np.ndarray] = [
            np.array([i for i, x in enumerate(train_data) if x["gid"] == g], dtype=np.int64)
            for g in range(num_glosses)
        ]

        best_val = 1e9
        best_step = 0
        best_ema_sd: dict[str, torch.Tensor] | None = None
        best_emb_sd: dict[str, torch.Tensor] | None = None
        bad_checks = 0
        history: list[dict[str, Any]] = []
        running = defaultdict(float)
        ema_decay = 0.995

        print(f"\n=== [{arm_name}] Training started (learned_emb={use_learned_emb}, max_steps={max_steps}, patience={patience}) ===", flush=True)
        model.train()
        if gloss_emb is not None:
            gloss_emb.train()

        final_step = 0
        for step in range(1, max_steps + 1):
            final_step = step
            # Sample balanced glosses for this batch
            chosen_g = np_rng.integers(0, num_glosses, size=batch_size)
            batch_items = [train_data[int(idxs_by_gid[g][np_rng.integers(0, len(idxs_by_gid[g]))])] for g in chosen_g]
            z1, zm, gids, mv, wc = _collate(batch_items)
            tseq, tmask, tglob = _cond_for_gids(gids, gloss_emb)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, logs = model.compute_training_loss(
                    z1, zm, tseq, tmask, tglob, mv, wc,
                    cfg_drop_prob=0.12, vel_weight=0.30, dur_weight=0.15,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

            with torch.no_grad():
                d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
                for ep, mp in zip(ema_model.parameters(), model.parameters(), strict=True):
                    ep.mul_(d_ema).add_(mp, alpha=1.0 - d_ema)
                if ema_emb is not None and gloss_emb is not None:
                    for ep, mp in zip(ema_emb.parameters(), gloss_emb.parameters(), strict=True):
                        ep.mul_(d_ema).add_(mp, alpha=1.0 - d_ema)

            for k, v in logs.items():
                running[k] += v

            if step % eval_every == 0:
                val_flow = _eval_val_flow_loss()
                tr_avg = {k: round(running[k] / eval_every, 4) for k in running}
                running.clear()
                improved = val_flow < best_val - 5e-4
                if improved:
                    best_val = val_flow
                    best_step = step
                    best_ema_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                    best_emb_sd = (
                        {k: v.detach().cpu().clone() for k, v in ema_emb.state_dict().items()}
                        if ema_emb is not None
                        else None
                    )
                    bad_checks = 0
                else:
                    bad_checks += 1
                sps = step / max(time.time() - t_arm, 1e-3)
                history.append({"step": step, "train": tr_avg, "val_flow": round(val_flow, 4), "best": improved})
                print(
                    f"[{arm_name} step {step:5d}] tr_flow={tr_avg['flow']:.4f} tr_vel={tr_avg['vel']:.4f} "
                    f"tr_dur={tr_avg['dur']:.4f} | val_flow={val_flow:.4f} (best={best_val:.4f}@{best_step}, "
                    f"stall={bad_checks}/{patience}) | {sps:.1f} step/s",
                    flush=True,
                )
                if step >= 6000 and bad_checks >= patience:
                    print(f"[{arm_name}] Plateau reached at step {step} (best val_flow={best_val:.4f} @ {best_step}).", flush=True)
                    break

        # Restore best EMA weights
        if best_ema_sd is not None:
            ema_model.load_state_dict({k: v.to(device) for k, v in best_ema_sd.items()})
        if best_emb_sd is not None and ema_emb is not None:
            ema_emb.load_state_dict({k: v.to(device) for k, v in best_emb_sd.items()})

        ckpt_out = Path(f"/vol/flow_test2/{arm_name}_best.pt")
        save_flow_checkpoint(
            ema_model,
            ema_model.state_dict(),
            ckpt_out,
            extra_meta={
                "arm": arm_name,
                "best_step": best_step,
                "best_val_flow": round(best_val, 4),
                "top_glosses": top_glosses,
                "gloss_emb_state_dict": best_emb_sd,
            },
        )

        # Sample all 200 glosses across CFG sweep and score on BOTH recognizers!
        @torch.no_grad()
        def _sample_all_200(cfg_s: float) -> tuple[list[np.ndarray], float]:
            ema_model.eval()
            gen = torch.Generator(device=device).manual_seed(seed)
            t_g = time.perf_counter()
            xys: list[np.ndarray] = []
            for s in range(0, num_glosses, 64):
                gids = torch.arange(s, min(s + 64, num_glosses), dtype=torch.long, device=device)
                mv = torch.zeros((len(gids), 5), dtype=torch.float32, device=device)
                mv[:, 4] = 1.0
                wc = torch.ones((len(gids),), dtype=torch.float32, device=device)
                tseq, tmask, tglob = _cond_for_gids(gids, ema_emb)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    log_st = ema_model.predict_steps(tglob.float(), mv, wc)
                    pred_st = torch.round(torch.exp(log_st)).long().clamp(3, 35)
                    z_lat, _ = ema_model.sample_latents(
                        tseq, tmask, tglob, mv, num_steps_per_item=pred_st, ode_steps=16, cfg_scale=cfg_s, generator=gen
                    )
                xy_b = decode_fsq_latents_to_xy(fsq, z_lat.float()).cpu().numpy()
                for bi in range(len(gids)):
                    xys.append(xy_b[bi, : int(pred_st[bi].item()) * stride].astype(np.float32))
            ms = round((time.perf_counter() - t_g) * 1000.0 / num_glosses, 2)
            return xys, ms

        cfg_results: dict[str, Any] = {}
        best_cfg = 2.0
        best_r1 = -1.0
        best_xys: list[np.ndarray] = []
        best_hits: list[int] = []
        for cfg_s in (1.0, 2.0, 3.0):
            xys, ms = _sample_all_200(cfg_s)
            sc = _score_both(f"{arm_name}:cfg={cfg_s:.1f}", xys, top_glosses)
            cfg_results[f"cfg_{cfg_s}"] = {
                "ms_per_clip": ms,
                "resnet_eval_judge": sc["resnet_eval_judge"],
                "conformer_rl": sc["conformer_rl"],
            }
            if sc["resnet_eval_judge"]["top1_200way"] > best_r1:
                best_r1 = sc["resnet_eval_judge"]["top1_200way"]
                best_cfg = cfg_s
                best_xys = xys
                best_hits = sc["_resnet_hits200"]

        return {
            "arm": arm_name,
            "use_learned_emb": use_learned_emb,
            "steps_run": final_step,
            "best_step": best_step,
            "best_val_flow": round(best_val, 4),
            "train_sec": round(time.time() - t_arm, 1),
            "best_cfg": best_cfg,
            "cfg_sweep": cfg_results,
            "history": history,
            "_best_xys": best_xys,
            "_best_hits": best_hits,
        }

    def _glitch_audit(name: str, xys: list[np.ndarray]) -> dict[str, Any]:
        bad_c = bad_f = tot_f = 0
        max_gap = max_fseg = 0.0
        for xy in xys:
            tot_f += len(xy)
            fm = np.zeros(len(xy), dtype=np.float32)
            for sl in (slice(13, 34), slice(34, 55)):
                h = xy[:, sl]
                for b in (1, 5, 9, 13, 17):
                    for k in range(3):
                        fm = np.maximum(fm, np.linalg.norm(h[:, b + k + 1] - h[:, b + k], axis=-1))
            gr = np.linalg.norm(xy[:, 34] - xy[:, 10], axis=-1)
            gl = np.linalg.norm(xy[:, 13] - xy[:, 9], axis=-1)
            max_gap = max(max_gap, float(gr.max()), float(gl.max()))
            max_fseg = max(max_fseg, float(fm.max()))
            bf = (fm > 0.25) | (gr > 0.25) | (gl > 0.25)
            if bf.any():
                bad_c += 1
                bad_f += int(bf.sum())
        res = {
            "clips_with_glitch": f"{bad_c}/{len(xys)}",
            "glitch_frame_pct": round(bad_f / max(tot_f, 1) * 100.0, 2),
            "max_wrist_gap": round(max_gap, 5),
            "max_finger_seg": round(max_fseg, 4),
        }
        print(f"[AUDIT] {name:24s} | {res}", flush=True)
        return res

    real_audit = _glitch_audit("clean_real_val_200", val_1per_raw_xys)

    arm_a = _run_arm("armA_learned_emb", use_learned_emb=True) if run_arm_a else None
    arm_b = _run_arm("armB_bge_small", use_learned_emb=False) if run_arm_b else None

    pred_audit = _glitch_audit("clean_armB_pred_200", arm_b["_best_xys"]) if arm_b is not None else None

    # Export 20 side-by-side signs for direct visual check (10 top-frequency + 10 sampled across ranks!)
    pick_indices = list(range(10)) + list(range(20, 120, 10))  # 20 signs spanning ranks 1..120
    viewer_real = [_xy_to_viewer_entry(val_clips_1per[i], val_clips_1per[i]["xy"], source="real_unseen_signer_clean") for i in pick_indices]
    viewer_a = (
        [
            _xy_to_viewer_entry(
                val_clips_1per[i],
                arm_a["_best_xys"][i],
                source=f"armA_learned_cfg{arm_a['best_cfg']}_hit{arm_a['_best_hits'][i]}",
            )
            for i in pick_indices
        ]
        if arm_a is not None
        else []
    )
    viewer_b = (
        [
            _xy_to_viewer_entry(
                val_clips_1per[i],
                arm_b["_best_xys"][i],
                source=f"armB_bge_cfg{arm_b['best_cfg']}_hit{arm_b['_best_hits'][i]}",
            )
            for i in pick_indices
        ]
        if arm_b is not None
        else []
    )

    report = {
        "schema": "asl_puppet.flow_test2_iso200.v2_clean",
        "keep_variants": keep_variants,
        "num_glosses": len(top_glosses),
        "train_clips_total": len(train_data),
        "train_clips_per_gloss": {"min": min(counts_train), "median": int(np.median(counts_train)), "max": max(counts_train)},
        "top_20_glosses": top_glosses[:20],
        "viewer_20_glosses": [top_glosses[i] for i in pick_indices],
        "glitch_audit": {"real_200": real_audit, "armB_pred_200": pred_audit},
        "ceilings": {k: {kk: vv for kk, vv in v.items() if kk != "_resnet_hits200"} for k, v in ceilings.items()},
        "armA_learned_emb": {k: v for k, v in arm_a.items() if not k.startswith("_")} if arm_a is not None else None,
        "armB_bge_small": {k: v for k, v in arm_b.items() if not k.startswith("_")} if arm_b is not None else None,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }

    Path("/vol/flow_test2/test2_clean_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    data_vol.commit()
    return {
        "report": report,
        "viewer_real": viewer_real,
        "viewer_a": viewer_a,
        "viewer_b": viewer_b,
    }


@app.function(
    image=flow_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=600,
    volumes={"/vol": data_vol},
    secrets=[hf_secret],
)
def resample_saved_arm_b(cfg_scale: float = 2.5, cfg_rescale: float = 0.70, seed: int = 42) -> dict[str, Any]:
    """30-second re-sample of saved `/vol/flow_test2/armB_bge_small_best.pt` with CFG Std-Rescaling + [-0.98, 0.98] clamp."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer

    from asl_puppet.eval.eval_intelligibility_v3 import _load_mogloss_or_parquet_dir
    from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
    from asl_puppet.synthesis.flow_pose_generator import decode_fsq_latents_to_xy, load_flow_checkpoint
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import _xy_to_viewer_entry

    t0 = time.time()
    data_vol.reload()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None

    tok_pt = Path("/vol/tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt")
    if not tok_pt.exists():
        tok_pt = Path(hf_hub_download(DATA_REPO, "tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt", repo_type="dataset", token=tok_hf))
    fckpt = torch.load(tok_pt, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    stride = int(fsq.config.stride)

    model, meta = load_flow_checkpoint("/vol/flow_test2/armB_bge_small_best.pt", device=device, use_ema=True)
    top_glosses = list(meta["top_glosses"])
    gloss_to_id = {g: i for i, g in enumerate(top_glosses)}
    num_glosses = len(top_glosses)

    eval_recog, judge_vocab, _ = load_recognizer_checkpoint(
        Path("/vol/eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt"), device=device
    )
    rl_recog, rl_vocab, _ = load_recognizer_checkpoint(
        Path("/vol/eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt"), device=device
    )
    j_map: dict[str, int] = {}
    for i, g in enumerate(judge_vocab):
        j_map.setdefault(_exact_variant_key(g), i)
    r_map: dict[str, int] = {}
    for i, g in enumerate(rl_vocab):
        r_map.setdefault(_exact_variant_key(g), i)
    j_200 = torch.tensor([j_map[g] for g in top_glosses], dtype=torch.long, device=device)
    r_200 = torch.tensor([r_map[g] for g in top_glosses], dtype=torch.long, device=device)

    text_enc_name = "BAAI/bge-small-en-v1.5"
    text_tok = AutoTokenizer.from_pretrained(text_enc_name)
    text_enc = AutoModel.from_pretrained(text_enc_name, dtype=torch.bfloat16).to(device).eval()
    bge_enc = text_tok([g.lower() for g in top_glosses], padding=True, truncation=True, max_length=16, return_tensors="pt").to(device)
    with torch.no_grad():
        bge_out = text_enc(**bge_enc).last_hidden_state.float()
        bge_mask = bge_enc["attention_mask"].bool()
        bge_glob = F.normalize(
            (bge_out * bge_mask.float().unsqueeze(-1)).sum(dim=1) / bge_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0),
            dim=-1,
        )

    cit_val = _load_mogloss_or_parquet_dir(Path("/vol/mogloss/asl_citizen/val"))
    val_by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cit_val:
        gk = _exact_variant_key(c.get("gloss", ""))
        if gk in gloss_to_id and 6 <= len(c["xy"]) <= 90:
            val_by_g[gk].append(c)
    val_1per = [sorted(val_by_g[g], key=lambda x: x["clip_id"])[0] for g in top_glosses]

    @torch.no_grad()
    def _sample(cs: float, cr: float) -> list[np.ndarray]:
        gen = torch.Generator(device=device).manual_seed(seed)
        xys: list[np.ndarray] = []
        for s in range(0, num_glosses, 64):
            gids = torch.arange(s, min(s + 64, num_glosses), dtype=torch.long, device=device)
            mv = torch.zeros((len(gids), 5), dtype=torch.float32, device=device)
            mv[:, 4] = 1.0
            wc = torch.ones((len(gids),), dtype=torch.float32, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_st = torch.round(torch.exp(model.predict_steps(bge_glob[gids], mv, wc))).long().clamp(3, 35)
                z_lat, _ = model.sample_latents(
                    bge_out[gids], bge_mask[gids], bge_glob[gids], mv,
                    num_steps_per_item=pred_st, ode_steps=16, cfg_scale=cs, cfg_rescale=cr, generator=gen,
                )
            xy_b = decode_fsq_latents_to_xy(fsq, z_lat.float()).cpu().numpy()
            for bi in range(len(gids)):
                xys.append(xy_b[bi, : int(pred_st[bi].item()) * stride].astype(np.float32))
        return xys

    @torch.no_grad()
    def _score_and_audit(label: str, xys: list[np.ndarray]) -> tuple[dict[str, Any], list[int]]:
        def _eval_one(rec: nn.Module, nmap: dict[str, int], sub200: torch.Tensor) -> tuple[float, float, float, list[int]]:
            t1_200 = t5_200 = t1_f = tot = 0
            hits: list[int] = []
            for s in range(0, len(xys), 64):
                bx = xys[s : s + 64]
                bg = top_glosses[s : s + 64]
                mt = max(len(x) for x in bx)
                xb = np.zeros((len(bx), mt, 123, 2), dtype=np.float32)
                mb = np.zeros((len(bx), mt), dtype=np.bool_)
                for bi, x in enumerate(bx):
                    xb[bi, : len(x)] = x
                    mb[bi, : len(x)] = True
                logits = rec(torch.from_numpy(xb).to(device), torch.from_numpy(mb).to(device))
                t5f = torch.topk(logits, 5, dim=-1).indices.cpu().tolist()
                t5s = torch.topk(logits.index_select(-1, sub200), 5, dim=-1).indices.cpu().tolist()
                for bi, g in enumerate(bg):
                    t1_f += int(t5f[bi][0] == nmap[g])
                    h = int(t5s[bi][0] == gloss_to_id[g])
                    t1_200 += h
                    t5_200 += int(gloss_to_id[g] in t5s[bi])
                    hits.append(h)
                    tot += 1
            return round(t1_200 / tot, 4), round(t5_200 / tot, 4), round(t1_f / tot, 4), hits

        rj1, rj5, rjf, hits = _eval_one(eval_recog, j_map, j_200)
        rc1, rc5, rcf, _ = _eval_one(rl_recog, r_map, r_200)
        palms, farms, fsegs = [], [], []
        for xy in xys:
            palms.append(float(np.linalg.norm(xy[:, 34 + 9] - xy[:, 34], axis=-1).max()))
            palms.append(float(np.linalg.norm(xy[:, 13 + 9] - xy[:, 13], axis=-1).max()))
            farms.append(float(np.linalg.norm(xy[:, 10] - xy[:, 8], axis=-1).max()))
            farms.append(float(np.linalg.norm(xy[:, 9] - xy[:, 7], axis=-1).max()))
            for sl in (slice(13, 34), slice(34, 55)):
                h = xy[:, sl]
                for b in (1, 5, 9, 13, 17):
                    for k in range(3):
                        fsegs.append(float(np.linalg.norm(h[:, b + k + 1] - h[:, b + k], axis=-1).max()))
        info = {
            "resnet_200_t1": rj1, "resnet_200_t5": rj5, "resnet_2731_t1": rjf,
            "conformer_200_t1": rc1, "conformer_200_t5": rc5, "conformer_2731_t1": rcf,
            "max_palm": round(max(palms), 3), "p95_palm": round(float(np.percentile(palms, 95)), 3),
            "max_forearm": round(max(farms), 3), "p95_forearm": round(float(np.percentile(farms, 95)), 3),
            "max_fseg": round(max(fsegs), 3),
        }
        print(f"[RESAMPLE] {label:24s} | ResNet={rj1*100:5.1f}% (T5={rj5*100:5.1f}%) Conf={rc1*100:5.1f}% | palm p95={info['p95_palm']:.2f} max={info['max_palm']:.2f} | farm p95={info['p95_forearm']:.2f} max={info['max_forearm']:.2f} | fseg max={info['max_fseg']:.2f}", flush=True)
        return info, hits

    sweep = {}
    chosen_xys: list[np.ndarray] = []
    chosen_hits: list[int] = []
    for cs, cr in ((2.0, 0.70), (2.5, 0.70), (3.0, 0.70), (2.5, 0.85)):
        xys = _sample(cs, cr)
        lbl = f"cfg{cs}_res{cr}"
        info, hits = _score_and_audit(lbl, xys)
        sweep[lbl] = info
        if abs(cs - cfg_scale) < 1e-4 and abs(cr - cfg_rescale) < 1e-4:
            chosen_xys = xys
            chosen_hits = hits

    pick_indices = list(range(10)) + list(range(20, 120, 10))
    viewer_pred = [
        _xy_to_viewer_entry(val_1per[i], chosen_xys[i], source=f"armB_cfg{cfg_scale}_res{cfg_rescale}_hit{chosen_hits[i]}")
        for i in pick_indices
    ]
    return {"sweep": sweep, "viewer_pred": viewer_pred, "elapsed_sec": round(time.time() - t0, 1)}


@app.local_entrypoint()
def main(
    action: str = "train",
    max_steps: int = 30000,
    patience: int = 6,
    run_arm_a: bool = False,
    run_arm_b: bool = True,
    keep_variants: bool = True,
    cfg_scale: float = 2.5,
    cfg_rescale: float = 0.70,
) -> None:
    eval_dir = Path(__file__).resolve().parents[2] / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    if action == "resample":
        res = resample_saved_arm_b.remote(cfg_scale=cfg_scale, cfg_rescale=cfg_rescale)
        (eval_dir / "test2_clean_armB_rescaled_pred.json").write_text(json.dumps(res["viewer_pred"]), encoding="utf-8")
        print(json.dumps(res["sweep"], indent=2))
        print(f"Saved eval/test2_clean_armB_rescaled_pred.json ({res['elapsed_sec']}s)")
        return
    res = run_iso200_test2.remote(
        max_steps=max_steps,
        patience=patience,
        run_arm_a=run_arm_a,
        run_arm_b=run_arm_b,
        keep_variants=keep_variants,
    )
    (eval_dir / "test2_clean_report.json").write_text(json.dumps(res["report"], indent=2), encoding="utf-8")
    (eval_dir / "test2_clean_real.json").write_text(json.dumps(res["viewer_real"]), encoding="utf-8")
    if res["viewer_a"]:
        (eval_dir / "test2_clean_armA_pred.json").write_text(json.dumps(res["viewer_a"]), encoding="utf-8")
    if res["viewer_b"]:
        (eval_dir / "test2_clean_armB_pred.json").write_text(json.dumps(res["viewer_b"]), encoding="utf-8")
    print(f"\nSaved eval/test2_clean_report.json (elapsed={res['report']['total_elapsed_sec']}s)")
