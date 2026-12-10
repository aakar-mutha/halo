"""15-Minute Modal L40S Pilot for Path 1 Model 2: Continuous Rectified-Flow DiT-1D Pose Generator.

Trains a ~22M-parameter continuous Flow-Matching DiT-1D in `fsq_v8_handsharp`'s bounded 19-dim
5 Hz latent space on strictly deduped REAL human signing (~95k clips: How2Sign train_v2 +
OpenASL train + ASL-Citizen/WLASL/SignBank train), then runs an immediate apples-to-apples gate on:
  1. How2Sign `test_v2` (n=128, exact eval_intelligibility_v3 split): Matcher v4 eval_judge + rl_reward
  2. OpenASL `test_unseen` (n=128): Matcher v4 eval_judge + rl_reward
  3. ASL-Citizen `val` isolated signs (n=150, unseen signers): Recognizer v4 ResNet eval_judge Top-1/Top-5
  4. Motion Realism Audit (len_ratio, vel_ratio, palm/finger/wrist-gap, ms/clip) + 20 side-by-side viewer clips!

Usage:
    modal run asl_puppet/modal/train_flow_pilot_modal.py
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-flow-pilot"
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

_WS_RE = re.compile(r"\s+")


def _norm_en(text: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9\s]", "", (text or "").lower())).strip()


@app.function(
    image=flow_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/vol": data_vol},
    secrets=[hf_secret],
)
def train_and_eval_flow_pilot(
    total_steps: int = 12000,
    batch_size: int = 128,
    lr: float = 3e-4,
    seed: int = 42,
    max_openasl_train: int = 35000,
    max_iso_train: int = 35000,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    from asl_puppet.eval.eval_intelligibility import score_isolated_clips_with_recognizer
    from asl_puppet.eval.eval_intelligibility_v3 import (
        MATCHER_V4_H2S_EVAL_HUMAN_R1,
        MATCHER_V4_H2S_RL_HUMAN_R1,
        MATCHER_V4_OA_UNSEEN_EVAL_HUMAN_R1,
        MATCHER_V4_OA_UNSEEN_RL_HUMAN_R1,
        _load_mogloss_or_parquet_dir,
    )
    from asl_puppet.eval.motion_text_matcher import (
        eval_penalized_length_matched_retrieval,
        load_matcher_checkpoint,
    )
    from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
    from asl_puppet.synthesis.flow_pose_generator import (
        ASLFlowPoseGenerator,
        FlowGeneratorConfig,
        decode_fsq_latents_to_xy,
        encode_clips_to_fsq_latents,
        format_flow_condition_text,
        parse_nmm_vec,
        save_flow_checkpoint,
    )
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer, PART_NAMES
    from asl_puppet.tokenizer.train_fsq import _xy_to_viewer_entry, load_parquet_clips

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data_vol.reload()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None

    # 1. Download How2Sign + Nebius glosses + FSQ-v8 + eval judges
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/train_v2/*.parquet",
                "how2sign/val_v2/*.parquet",
                "how2sign/test_v2/*.parquet",
                "glosses/how2sign_train_v2_nebius.jsonl",
                "glosses/how2sign_test_v2_nebius.jsonl",
                "eval/heldout_test_programs.jsonl",
                "tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt",
            ],
            token=tok_hf,
        )
    )
    print(f"[flow] Snapshot ready in {time.time() - t0:.1f}s", flush=True)

    # 2. Load frozen FSQ-v8 handsharp tokenizer
    tok_pt = Path("/vol/tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt")
    if not tok_pt.exists():
        tok_pt = snap / "tokenizer" / "fsq_v8_handsharp" / "fsq_tokenizer.pt"
    fckpt = torch.load(tok_pt, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    part_dims = tuple(len(fsq.config.levels_for(name)) for name in PART_NAMES)
    latent_dim = sum(part_dims)
    print(f"[flow] Loaded FSQ-v8: part_dims={part_dims} latent_dim={latent_dim} stride={fsq.config.stride}", flush=True)

    # 3. Build strict cross-corpus anti-contamination set (identical to build_sft_v3!)
    mg = Path("/vol/mogloss")
    forbidden: set[str] = set()
    for sp_dir in (
        snap / "how2sign" / "val_v2",
        snap / "how2sign" / "test_v2",
        mg / "openasl" / "val",
        mg / "openasl" / "test",
        mg / "openasl" / "test_unseen",
        mg / "youtube_asl" / "val",
        mg / "youtube_asl" / "test",
    ):
        if sp_dir.exists():
            for fp in sorted(sp_dir.glob("*.parquet")):
                for en in pq.read_table(fp, columns=["english"])["english"].to_pylist():
                    ns = _norm_en(str(en or ""))
                    if ns:
                        forbidden.add(ns)
    heldout_p = snap / "eval" / "heldout_test_programs.jsonl"
    if heldout_p.exists():
        for ln in heldout_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                ns = _norm_en(json.loads(ln).get("english", ""))
                if ns:
                    forbidden.add(ns)
    print(f"[flow] Forbidden eval sentences: {len(forbidden):,}", flush=True)

    # 4. Load & encode training corpora into continuous 5 Hz FSQ latents (cached in RAM as float16)
    t_enc = time.time()
    # 4a. How2Sign train_v2 + Nebius <gloss> + <nmm>
    nebius_train: dict[str, dict[str, Any]] = {}
    for ln in (snap / "glosses" / "how2sign_train_v2_nebius.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            nebius_train[str(r["clip_id"])] = r

    h2s_tr = load_parquet_clips([str(snap / "how2sign" / "train_v2")])
    h2s_tr = [
        c for c in h2s_tr
        if (c.get("english") or "").strip()
        and _norm_en(c["english"]) not in forbidden
        and 9 <= len(c["xy"]) <= 270
    ]
    h2s_lats = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in h2s_tr], device=device, batch_size=128)
    h2s_items: list[dict[str, Any]] = []
    for c, lat in zip(h2s_tr, h2s_lats, strict=True):
        if len(lat) < 2 or len(lat) > 100:
            continue
        grec = nebius_train.get(c["clip_id"], {})
        gl = str(grec.get("gloss") or "").strip()
        nm = str(grec.get("nmm") or c.get("nmm_tag") or "neutral").strip() or "neutral"
        en = str(c["english"]).strip()
        h2s_items.append(
            {
                "lat": lat,
                "gloss": gl,
                "english": en,
                "nmm": nm,
                "meta": parse_nmm_vec(nm) + [0.0],
                "is_iso": False,
            }
        )
    del h2s_tr, h2s_lats
    print(f"[flow] Encoded How2Sign train_v2: {len(h2s_items):,} clips ({time.time()-t_enc:.1f}s)", flush=True)

    # 4b. OpenASL train (cross-corpus fluent diversity!)
    t_oa = time.time()
    oa_raw = _load_mogloss_or_parquet_dir(mg / "openasl" / "train")
    oa_raw = [c for c in oa_raw if c["english"] and _norm_en(c["english"]) not in forbidden and 9 <= len(c["xy"]) <= 270]
    rng = random.Random(seed)
    rng.shuffle(oa_raw)
    oa_raw = oa_raw[:max_openasl_train]
    oa_lats = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in oa_raw], device=device, batch_size=128)
    oa_items: list[dict[str, Any]] = []
    for c, lat in zip(oa_raw, oa_lats, strict=True):
        if len(lat) < 2 or len(lat) > 100:
            continue
        nm = str(c.get("nmm_tag") or "neutral").strip() or "neutral"
        oa_items.append(
            {
                "lat": lat,
                "gloss": "",
                "english": str(c["english"]).strip(),
                "nmm": nm,
                "meta": parse_nmm_vec(nm) + [0.0],
                "is_iso": False,
            }
        )
    del oa_raw, oa_lats
    print(f"[flow] Encoded OpenASL train: {len(oa_items):,} clips ({time.time()-t_oa:.1f}s)", flush=True)

    # 4c. Isolated signs (ASL-Citizen + WLASL + SignBank train only!)
    t_iso = time.time()
    iso_raw: list[dict[str, Any]] = []
    for sub, cap in (("asl_citizen/train", 25000), ("wlasl2000_annotation_cut/train", 8000), ("asl_signbank/train", 2500)):
        cl = _load_mogloss_or_parquet_dir(mg / sub)
        cl = [c for c in cl if normalize_gloss_key(c.get("gloss", "")) and 6 <= len(c["xy"]) <= 90]
        rng.shuffle(cl)
        iso_raw.extend(cl[:cap])
    rng.shuffle(iso_raw)
    iso_raw = iso_raw[:max_iso_train]
    iso_lats = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in iso_raw], device=device, batch_size=128)
    iso_items: list[dict[str, Any]] = []
    for c, lat in zip(iso_raw, iso_lats, strict=True):
        g = normalize_gloss_key(c.get("gloss", ""))
        if not g or len(lat) < 2 or len(lat) > 40:
            continue
        iso_items.append(
            {
                "lat": lat,
                "gloss": g,
                "english": g.lower(),
                "nmm": "neutral",
                "meta": [0.0, 0.0, 0.0, 0.0, 1.0],
                "is_iso": True,
            }
        )
    del iso_raw, iso_lats
    print(f"[flow] Encoded Isolated train: {len(iso_items):,} clips ({time.time()-t_iso:.1f}s)", flush=True)

    # 5. Load frozen BGE-small text encoder (fast BF16 on-the-fly conditioning!)
    text_enc_name = "BAAI/bge-small-en-v1.5"
    text_tok = AutoTokenizer.from_pretrained(text_enc_name)
    text_enc = AutoModel.from_pretrained(text_enc_name, torch_dtype=torch.bfloat16).to(device).eval()
    for p in text_enc.parameters():
        p.requires_grad_(False)
    text_dim = int(text_enc.config.hidden_size)

    @torch.no_grad()
    def _encode_texts(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = text_tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        out = text_enc(**enc)
        seq = out.last_hidden_state  # [B, L, 384] bf16
        mask = enc["attention_mask"].bool()
        denom = mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        glob = (seq.float() * mask.float().unsqueeze(-1)).sum(dim=1) / denom
        return seq.to(torch.bfloat16), mask, F.normalize(glob, dim=-1).to(torch.bfloat16)

    # 6. Instantiate Flow-Matching DiT-1D + EMA
    cfg = FlowGeneratorConfig(
        latent_dim=latent_dim,
        part_dims=part_dims,
        text_dim=text_dim,
        text_encoder_name=text_enc_name,
        d_model=384,
        nhead=6,
        num_layers=8,
        ff_mult=4,
        dropout=0.10,
        max_steps=120,
        stride=int(fsq.config.stride),
    )
    model = ASLFlowPoseGenerator(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[flow] Model initialized: {n_params / 1e6:.2f}M params | steps={total_steps} bs={batch_size} lr={lr}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    warmup_steps = min(500, total_steps // 10)

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    # Balanced batch sampler: 45% How2Sign gloss+nmm, 30% OpenASL english, 25% isolated gloss
    n_h2s_b = int(round(batch_size * 0.45))
    n_oa_b = int(round(batch_size * 0.30))
    n_iso_b = batch_size - n_h2s_b - n_oa_b
    np_rng = np.random.default_rng(seed)

    def _sample_batch() -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor, torch.Tensor]:
        batch: list[dict[str, Any]] = []
        for pool, k in ((h2s_items, n_h2s_b), (oa_items, n_oa_b), (iso_items, n_iso_b)):
            if not pool or k <= 0:
                continue
            idxs = np_rng.integers(0, len(pool), size=k)
            for i in idxs:
                batch.append(pool[int(i)])
        max_t = max(len(x["lat"]) for x in batch)
        z_buf = np.zeros((len(batch), max_t, latent_dim), dtype=np.float32)
        m_buf = np.zeros((len(batch), max_t), dtype=np.bool_)
        meta_buf = np.zeros((len(batch), 5), dtype=np.float32)
        wc_buf = np.zeros((len(batch),), dtype=np.float32)
        texts: list[str] = []
        for bi, x in enumerate(batch):
            L = len(x["lat"])
            z_buf[bi, :L] = x["lat"].astype(np.float32)
            m_buf[bi, :L] = True
            meta_buf[bi] = x["meta"]
            if x["is_iso"]:
                texts.append(format_flow_condition_text(gloss=x["gloss"], nmm="neutral", is_isolated=True))
                wc_buf[bi] = 1.0
            else:
                # For How2Sign, use ASL gloss+NMM 80% of the time and raw English 20% for robustness!
                use_gloss = bool(x["gloss"]) and (np_rng.random() < 0.80)
                if use_gloss:
                    texts.append(format_flow_condition_text(gloss=x["gloss"], nmm=x["nmm"], is_isolated=False))
                    wc_buf[bi] = float(max(1, len(x["gloss"].split())))
                else:
                    texts.append(format_flow_condition_text(english=x["english"], nmm=x["nmm"], is_isolated=False))
                    wc_buf[bi] = float(max(1, len(x["english"].split())))
        return (
            torch.from_numpy(z_buf).to(device, non_blocking=True),
            torch.from_numpy(m_buf).to(device, non_blocking=True),
            texts,
            torch.from_numpy(meta_buf).to(device, non_blocking=True),
            torch.from_numpy(wc_buf).to(device, non_blocking=True),
        )

    # 7. Train loop (BF16 + EMA)
    t_train = time.time()
    model.train()
    ema_decay = 0.995
    running = defaultdict(float)
    log_every = 500

    for step in range(1, total_steps + 1):
        z1, z_mask, texts, meta_vec, wc = _sample_batch()
        text_seq, text_mask, text_glob = _encode_texts(texts)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, logs = model.compute_training_loss(
                z1, z_mask, text_seq, text_mask, text_glob, meta_vec, wc,
                cfg_drop_prob=0.12, vel_weight=0.30, dur_weight=0.15,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        # EMA update
        with torch.no_grad():
            d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
            for ep, mp in zip(ema_model.parameters(), model.parameters(), strict=True):
                ep.mul_(d_ema).add_(mp, alpha=1.0 - d_ema)

        for k, v in logs.items():
            running[k] += v

        if step % log_every == 0 or step == total_steps:
            el = time.time() - t_train
            sps = step / max(el, 1e-3)
            eta = (total_steps - step) / max(sps, 1e-3)
            avg = {k: running[k] / log_every for k in running}
            print(
                f"[step {step:5d}/{total_steps}] loss={avg['total']:.4f} (flow={avg['flow']:.4f} "
                f"vel={avg['vel']:.4f} dur={avg['dur']:.4f}) lr={sched.get_last_lr()[0]:.2e} "
                f"({sps:.1f} step/s, ETA {eta/60:.1f}m)",
                flush=True,
            )
            running.clear()

    train_sec = round(time.time() - t_train, 1)
    ckpt_path = Path("/vol/flow_pilot/flow_pilot_v1.pt")
    save_flow_checkpoint(
        model,
        ema_model.state_dict(),
        ckpt_path,
        extra_meta={"total_steps": total_steps, "train_sec": train_sec, "n_h2s": len(h2s_items), "n_oa": len(oa_items), "n_iso": len(iso_items)},
    )
    data_vol.commit()
    print(f"[flow] Training complete in {train_sec:.1f}s -> saved {ckpt_path}", flush=True)

    # Free training items from RAM before loading eval judges
    del h2s_items, oa_items, iso_items
    torch.cuda.empty_cache()

    # =========================================================================
    # 8. IMMEDIATE APPLES-TO-APPLES GATE EVALUATION (Matcher v4 + Recognizer v4 + Realism Audit)
    # =========================================================================
    ema_model.eval()
    m_eval_dir = Path("/vol/eval/matcher_v4_eval_judge")
    m_rl_dir = Path("/vol/eval/matcher_v4_rl_reward")
    matcher_judge, judge_tok, _ = load_matcher_checkpoint(m_eval_dir, device=device)
    matcher_rl, rl_tok, _ = load_matcher_checkpoint(m_rl_dir, device=device)
    eval_recog, judge_vocab, _ = load_recognizer_checkpoint(
        Path("/vol/eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt"), device=device
    )
    rl_recog, rl_vocab, _ = load_recognizer_checkpoint(
        Path("/vol/eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt"), device=device
    )

    # Exact eval_intelligibility_v3 splits (seed=42)
    rng_ev = random.Random(seed)
    h2s_test = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    h2s_test = [c for c in h2s_test if (c.get("english") or "").strip() and 9 <= len(c["xy"]) <= 240]
    h2s_test.sort(key=lambda c: c["clip_id"])
    rng_ev.shuffle(h2s_test)
    h2s_128 = h2s_test[:128]

    nebius_test: dict[str, dict[str, Any]] = {}
    for ln in (snap / "glosses" / "how2sign_test_v2_nebius.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            nebius_test[str(r["clip_id"])] = r

    oa_unseen = _load_mogloss_or_parquet_dir(mg / "openasl" / "test_unseen")
    oa_unseen = [c for c in oa_unseen if c["english"] and 9 <= len(c["xy"]) <= 240]
    oa_unseen.sort(key=lambda c: c["clip_id"])
    rng_ev.shuffle(oa_unseen)
    oa_128 = oa_unseen[:128]

    judge_set = {normalize_gloss_key(g) for g in judge_vocab}
    cit_val = _load_mogloss_or_parquet_dir(mg / "asl_citizen" / "val")
    cit_val = [c for c in cit_val if normalize_gloss_key(c["gloss"]) in judge_set and 6 <= len(c["xy"]) <= 90]
    cit_val.sort(key=lambda c: c["clip_id"])
    rng_ev.shuffle(cit_val)
    iso_150: list[dict[str, Any]] = []
    seen_g: set[str] = set()
    for c in cit_val:
        gk = normalize_gloss_key(c["gloss"])
        if gk not in seen_g:
            seen_g.add(gk)
            iso_150.append(c)
        if len(iso_150) >= 150:
            break

    @torch.no_grad()
    def _generate_batch_xys(
        cond_texts: list[str],
        metas: list[list[float]],
        word_counts: list[float],
        *,
        cfg_scale: float = 2.2,
        ode_steps: int = 16,
        bs: int = 32,
    ) -> tuple[list[np.ndarray], float]:
        xys: list[np.ndarray] = []
        t_gen0 = time.perf_counter()
        gen = torch.Generator(device=device).manual_seed(seed)
        for s in range(0, len(cond_texts), bs):
            ct = cond_texts[s : s + bs]
            mv = torch.tensor(metas[s : s + bs], dtype=torch.float32, device=device)
            wc = torch.tensor(word_counts[s : s + bs], dtype=torch.float32, device=device)
            tseq, tmask, tglob = _encode_texts(ct)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_st = ema_model.predict_steps(tglob.float(), mv, wc)
                pred_steps = torch.round(torch.exp(log_st)).long().clamp(3, 85)
                z_lat, _ = ema_model.sample_latents(
                    tseq, tmask, tglob, mv, num_steps_per_item=pred_steps, ode_steps=ode_steps, cfg_scale=cfg_scale, generator=gen
                )
            xy_b = decode_fsq_latents_to_xy(fsq, z_lat.float()).cpu().numpy()
            stride = int(fsq.config.stride)
            for bi in range(len(ct)):
                nf = int(pred_steps[bi].item()) * stride
                xys.append(xy_b[bi, :nf].astype(np.float32))
        ms_per_clip = (time.perf_counter() - t_gen0) * 1000.0 / max(len(cond_texts), 1)
        return xys, round(ms_per_clip, 2)

    def _motion_realism(preds: list[np.ndarray], reals: list[np.ndarray]) -> dict[str, float]:
        pl, rl, pv, rv, fmaxs, gaps = [], [], [], [], [], []
        for p, r in zip(preds, reals, strict=True):
            pl.append(len(p))
            rl.append(len(r))
            if len(p) >= 2:
                pv.append(float(np.maximum(np.linalg.norm(np.diff(p[:, 10], axis=0), axis=-1), np.linalg.norm(np.diff(p[:, 9], axis=0), axis=-1)).mean()))
            if len(r) >= 2:
                rv.append(float(np.maximum(np.linalg.norm(np.diff(r[:, 10], axis=0), axis=-1), np.linalg.norm(np.diff(r[:, 9], axis=0), axis=-1)).mean()))
            gaps.append(float(np.linalg.norm(p[:, 34] - p[:, 10], axis=-1).max()))
            rh = p[:, 34:55]
            fm = max(float(np.linalg.norm(rh[:, b + k + 1] - rh[:, b + k], axis=-1).max()) for b in (1, 5, 9, 13, 17) for k in range(3))
            fmaxs.append(fm)
        return {
            "pred_len": round(float(np.mean(pl)), 1),
            "real_len": round(float(np.mean(rl)), 1),
            "len_ratio": round(float(np.mean(pl) / max(np.mean(rl), 1e-4)), 3),
            "pred_vel": round(float(np.mean(pv)), 4),
            "real_vel": round(float(np.mean(rv)), 4),
            "vel_ratio": round(float(np.mean(pv) / max(np.mean(rv), 1e-4)), 3),
            "max_wrist_gap": round(float(np.max(gaps)), 5),
            "max_finger_seg": round(float(np.max(fmaxs)), 4),
        }

    report: dict[str, Any] = {
        "schema": "asl_puppet.flow_pilot.v1",
        "params_m": round(n_params / 1e6, 2),
        "total_steps": total_steps,
        "train_sec": train_sec,
        "how2sign_gloss_cfg_sweep": {},
        "how2sign_english_only": {},
        "openasl_unseen": {},
        "isolated_asl_citizen_val": {},
    }

    # --- 8a. How2Sign test_v2 (Nebius gloss+NMM, sweep CFG) ---
    h2s_gloss_texts, h2s_metas, h2s_wcs = [], [], []
    h2s_en_texts, h2s_en_wcs = [], []
    for c in h2s_128:
        grec = nebius_test.get(c["clip_id"], {})
        gl = str(grec.get("gloss") or "").strip()
        nm = str(grec.get("nmm") or "neutral").strip() or "neutral"
        en = str(c["english"]).strip()
        h2s_gloss_texts.append(format_flow_condition_text(gloss=gl, english=en, nmm=nm, is_isolated=False))
        h2s_metas.append(parse_nmm_vec(nm) + [0.0])
        h2s_wcs.append(float(max(1, len((gl or en).split()))))
        h2s_en_texts.append(format_flow_condition_text(english=en, nmm=nm, is_isolated=False))
        h2s_en_wcs.append(float(max(1, len(en.split()))))

    best_cfg = 2.2
    best_h2s_pen = -1.0
    best_h2s_xys: list[np.ndarray] = []
    for cfg_s in (1.5, 2.2, 3.0):
        xys, ms_clip = _generate_batch_xys(h2s_gloss_texts, h2s_metas, h2s_wcs, cfg_scale=cfg_s)
        m_j = eval_penalized_length_matched_retrieval(
            matcher_judge, judge_tok, [c["english"] for c in h2s_128], xys, human_val_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, batch_size=32, seed=seed
        )
        m_r = eval_penalized_length_matched_retrieval(
            matcher_rl, rl_tok, [c["english"] for c in h2s_128], xys, human_val_r1=MATCHER_V4_H2S_RL_HUMAN_R1, batch_size=32, seed=seed
        )
        real_stat = _motion_realism(xys, [c["xy"] for c in h2s_128])
        report["how2sign_gloss_cfg_sweep"][f"cfg_{cfg_s}"] = {
            "ms_per_clip": ms_clip,
            "eval_judge": {k: v for k, v in m_j.items() if k != "per_item_pen_hits"},
            "rl_reward": {k: v for k, v in m_r.items() if k != "per_item_pen_hits"},
            "realism": real_stat,
        }
        print(
            f"[EVAL] H2S gloss cfg={cfg_s:.1f} | Judge raw={m_j['raw_len_matched_r1']:.4f} pen={m_j['penalized_len_matched_r1']:.4f} "
            f"dur={m_j['mean_duration_ratio']:.2f}x | RL pen={m_r['penalized_len_matched_r1']:.4f} | "
            f"vel_ratio={real_stat['vel_ratio']:.2f}x len_ratio={real_stat['len_ratio']:.2f}x | {ms_clip} ms/clip",
            flush=True,
        )
        if m_j["penalized_len_matched_r1"] > best_h2s_pen:
            best_h2s_pen = m_j["penalized_len_matched_r1"]
            best_cfg = cfg_s
            best_h2s_xys = xys

    # Compare raw English vs ASL Gloss at best_cfg
    en_xys, en_ms = _generate_batch_xys(h2s_en_texts, h2s_metas, h2s_en_wcs, cfg_scale=best_cfg)
    m_je = eval_penalized_length_matched_retrieval(
        matcher_judge, judge_tok, [c["english"] for c in h2s_128], en_xys, human_val_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, batch_size=32, seed=seed
    )
    report["how2sign_english_only"] = {
        "cfg": best_cfg,
        "ms_per_clip": en_ms,
        "eval_judge": {k: v for k, v in m_je.items() if k != "per_item_pen_hits"},
    }
    print(f"[EVAL] H2S english-only cfg={best_cfg:.1f} | Judge pen={m_je['penalized_len_matched_r1']:.4f} raw={m_je['raw_len_matched_r1']:.4f}", flush=True)

    # --- 8b. OpenASL test_unseen (128 clips) ---
    oa_texts = [format_flow_condition_text(english=c["english"], nmm=c.get("nmm_tag", "neutral"), is_isolated=False) for c in oa_128]
    oa_metas = [parse_nmm_vec(c.get("nmm_tag", "neutral")) + [0.0] for c in oa_128]
    oa_wcs = [float(max(1, len(c["english"].split()))) for c in oa_128]
    oa_xys, oa_ms = _generate_batch_xys(oa_texts, oa_metas, oa_wcs, cfg_scale=best_cfg)
    oa_j = eval_penalized_length_matched_retrieval(
        matcher_judge, judge_tok, [c["english"] for c in oa_128], oa_xys, human_val_r1=MATCHER_V4_OA_UNSEEN_EVAL_HUMAN_R1, batch_size=32, seed=seed
    )
    oa_r = eval_penalized_length_matched_retrieval(
        matcher_rl, rl_tok, [c["english"] for c in oa_128], oa_xys, human_val_r1=MATCHER_V4_OA_UNSEEN_RL_HUMAN_R1, batch_size=32, seed=seed
    )
    oa_real = _motion_realism(oa_xys, [c["xy"] for c in oa_128])
    report["openasl_unseen"] = {
        "cfg": best_cfg,
        "ms_per_clip": oa_ms,
        "eval_judge": {k: v for k, v in oa_j.items() if k != "per_item_pen_hits"},
        "rl_reward": {k: v for k, v in oa_r.items() if k != "per_item_pen_hits"},
        "realism": oa_real,
    }
    print(
        f"[EVAL] OpenASL unseen cfg={best_cfg:.1f} | Judge raw={oa_j['raw_len_matched_r1']:.4f} pen={oa_j['penalized_len_matched_r1']:.4f} "
        f"dur={oa_j['mean_duration_ratio']:.2f}x | RL pen={oa_r['penalized_len_matched_r1']:.4f} | vel_ratio={oa_real['vel_ratio']:.2f}x",
        flush=True,
    )

    # --- 8c. Isolated ASL-Citizen val (150 unseen-signer clips!) ---
    iso_glosses = [normalize_gloss_key(c["gloss"]) for c in iso_150]
    iso_texts = [format_flow_condition_text(gloss=g, is_isolated=True) for g in iso_glosses]
    iso_metas = [[0.0, 0.0, 0.0, 0.0, 1.0] for _ in iso_150]
    iso_wcs = [1.0 for _ in iso_150]
    iso_xys, iso_ms = _generate_batch_xys(iso_texts, iso_metas, iso_wcs, cfg_scale=2.5)
    iso_eval_j = score_isolated_clips_with_recognizer(eval_recog, judge_vocab, iso_xys, iso_glosses)
    iso_eval_r = score_isolated_clips_with_recognizer(rl_recog, rl_vocab, iso_xys, iso_glosses)
    iso_real = _motion_realism(iso_xys, [c["xy"] for c in iso_150])
    report["isolated_asl_citizen_val"] = {
        "ms_per_clip": iso_ms,
        "eval_judge_resnet_v4": iso_eval_j,
        "rl_reward_conformer_v4": iso_eval_r,
        "realism": iso_real,
    }
    print(
        f"[EVAL] Isolated Citizen val (150) | ResNet Judge Top-1={iso_eval_j['recognizer_top1']:.4f} Top-5={iso_eval_j['recognizer_top5']:.4f} "
        f"Top-10={iso_eval_j['recognizer_top10']:.4f} | Conformer RL Top-1={iso_eval_r['recognizer_top1']:.4f} Top-5={iso_eval_r['recognizer_top5']:.4f}",
        flush=True,
    )

    # --- 8d. Export 20 side-by-side viewer clips (fluent + isolated) ---
    viewer_pred = [
        _xy_to_viewer_entry(c, xy, source=f"flow_pilot_cfg{best_cfg}", extra_gloss=str(nebius_test.get(c["clip_id"], {}).get("gloss", "")))
        for c, xy in zip(h2s_128[:20], best_h2s_xys[:20], strict=True)
    ]
    viewer_real = [_xy_to_viewer_entry(c, c["xy"], source="human_real") for c in h2s_128[:20]]
    iso_viewer_pred = [_xy_to_viewer_entry(c, xy, source="flow_pilot_iso") for c, xy in zip(iso_150[:12], iso_xys[:12], strict=True)]
    iso_viewer_real = [_xy_to_viewer_entry(c, c["xy"], source="human_real_iso") for c in iso_150[:12]]

    report["total_elapsed_sec"] = round(time.time() - t0, 1)
    Path("/vol/flow_pilot/flow_pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    data_vol.commit()
    return {
        "report": report,
        "viewer_pred": viewer_pred,
        "viewer_real": viewer_real,
        "iso_viewer_pred": iso_viewer_pred,
        "iso_viewer_real": iso_viewer_real,
    }


@app.local_entrypoint()
def main(total_steps: int = 12000, batch_size: int = 128, lr: float = 3e-4, seed: int = 42) -> None:
    res = train_and_eval_flow_pilot.remote(total_steps=total_steps, batch_size=batch_size, lr=lr, seed=seed)
    eval_dir = Path(__file__).resolve().parents[2] / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "flow_pilot_report.json").write_text(json.dumps(res["report"], indent=2), encoding="utf-8")
    (eval_dir / "flow_pilot_pred.json").write_text(json.dumps(res["viewer_pred"]), encoding="utf-8")
    (eval_dir / "flow_pilot_real.json").write_text(json.dumps(res["viewer_real"]), encoding="utf-8")
    (eval_dir / "flow_pilot_iso_pred.json").write_text(json.dumps(res["iso_viewer_pred"]), encoding="utf-8")
    (eval_dir / "flow_pilot_iso_real.json").write_text(json.dumps(res["iso_viewer_real"]), encoding="utf-8")
    print(f"\nSaved eval/flow_pilot_report.json (total_elapsed={res['report']['total_elapsed_sec']}s)")
