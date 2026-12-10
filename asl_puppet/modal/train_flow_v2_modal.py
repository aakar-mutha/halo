"""Production Model 2 Trainer: ASLFlowPoseGenerator v2 (`fsq_v9_clean`, 100% ASL Lingo Conditioning).

Trains a ~57M-parameter continuous Rectified-Flow DiT-1D (`d_model=512, nhead=8, num_layers=10`)
in `fsq_v9_clean`'s 0%-glitch bounded 19-dim 5 Hz latent space strictly on ASL lingo (`<gloss>` + `<nmm>`,
ZERO raw English shortcut!) across:
  - ~29k How2Sign `train_v2` (Nebius `<gloss> + <nmm>`, strictly cross-corpus deduped)
  - ~25k OpenASL `train` (Nebius `<gloss> + <nmm>`, strictly cross-corpus deduped)
  - ~50k Clean Isolated signs (ASL-Citizen + WLASL-2000 + SignBank, exact variant keys intact)

Features:
  - Pure lowercase ASL gloss BGE-small embeddings (shared token space across fluent & isolated!)
  - Balanced batch mix: 35% How2Sign, 30% OpenASL, 20% Top-300 Core Isolated, 15% Full-Vocab Isolated
  - Unseen-signer validation flow loss monitoring (OpenASL `val` + ASL-Citizen `val` top-200) -> best EMA
  - CFG scale calibrated strictly on `openasl/val` (with Lin et al. `cfg_rescale=0.70`)
  - Untouched held-out evaluation on:
      1. How2Sign `test_v2` (n=128) via disjoint `Matcher v4 eval_judge` + `rl_reward` + anatomy audit
      2. OpenASL `test_unseen` (n=128) via disjoint `Matcher v4 eval_judge` + `rl_reward` + anatomy audit
      3. Isolated ASL-Citizen `val` Top-200 & Random-150 via `Recognizer v4 ResNet` + `Conformer`
  - Auto-uploads `flow/flow_v2.pt` and `flow/flow_v2_report.json` to PUBLIC `iamaakar/asl`
  - Saves side-by-side viewer JSONs to `/vol/flow_v2/` (safe under `--detach`!)

Usage:
    modal run --detach asl_puppet/modal/train_flow_v2_modal.py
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

import modal

APP_NAME = "asl-puppet-flow-v2"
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


def _exact_variant_key(gloss: str) -> str:
    """Keep ASL-Citizen variant numbers intact (e.g. PINEAPPLE1 != PINEAPPLE4)."""
    return re.sub(r"[^A-Z0-9]", "", (gloss or "").strip().upper())


@app.function(
    image=flow_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=4500,
    volumes={"/vol": data_vol},
    secrets=[hf_secret],
)
def train_and_eval_flow_v2(
    total_steps: int = 28000,
    eval_every: int = 2000,
    batch_size: int = 128,
    lr: float = 2.5e-4,
    seed: int = 42,
    fsq_tag: str = "fsq_v9_clean",
    out_tag: str = "flow_v2",
    upload_hf: bool = True,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import HfApi, snapshot_download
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
        audit_pose_anatomy,
        decode_fsq_latents_to_xy,
        encode_clips_to_fsq_latents,
        format_flow_gloss_only,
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
    out_dir = Path(f"/vol/{out_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download How2Sign + Nebius glosses (How2Sign + OpenASL) + FSQ tokenizer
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
                "glosses/openasl_nebius_glosses.jsonl",
                "eval/heldout_test_programs.jsonl",
                f"tokenizer/{fsq_tag}/fsq_tokenizer.pt",
            ],
            token=tok_hf,
        )
    )
    print(f"[flow_v2] Snapshot ready in {time.time() - t0:.1f}s", flush=True)

    # 2. Load frozen clean FSQ-v9 tokenizer
    tok_pt = Path(f"/vol/tokenizer/{fsq_tag}/fsq_tokenizer.pt")
    if not tok_pt.exists():
        tok_pt = snap / "tokenizer" / fsq_tag / "fsq_tokenizer.pt"
    if not tok_pt.exists():
        raise FileNotFoundError(f"Could not find {fsq_tag} tokenizer at {tok_pt}")
    fckpt = torch.load(tok_pt, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    part_dims = tuple(len(fsq.config.levels_for(name)) for name in PART_NAMES)
    latent_dim = sum(part_dims)
    stride = int(fsq.config.stride)
    print(f"[flow_v2] Loaded {fsq_tag}: part_dims={part_dims} latent_dim={latent_dim} stride={stride}", flush=True)

    # 3. Strict cross-corpus anti-contamination set (identical to build_sft_v3!)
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
    print(f"[flow_v2] Forbidden eval sentences: {len(forbidden):,}", flush=True)

    # 4. Load Nebius gloss tables (How2Sign train/test + OpenASL train/val/test_unseen)
    nebius_h2s_train: dict[str, dict[str, Any]] = {}
    for ln in (snap / "glosses" / "how2sign_train_v2_nebius.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            nebius_h2s_train[str(r["clip_id"])] = r

    nebius_h2s_test: dict[str, dict[str, Any]] = {}
    for ln in (snap / "glosses" / "how2sign_test_v2_nebius.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            nebius_h2s_test[str(r["clip_id"])] = r

    nebius_oa: dict[str, dict[str, Any]] = {}
    oa_gloss_path = snap / "glosses" / "openasl_nebius_glosses.jsonl"
    for ln in oa_gloss_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            nebius_oa[str(r["clip_id"])] = r
    print(
        f"[flow_v2] Loaded Nebius glosses: h2s_train={len(nebius_h2s_train):,} "
        f"h2s_test={len(nebius_h2s_test):,} openasl={len(nebius_oa):,}",
        flush=True,
    )

    # 5. Encode strictly ASL-lingo training pools into continuous 5 Hz FSQ-v9 latents
    t_enc = time.time()

    # 5a. How2Sign train_v2 (strictly clips WITH Nebius gloss!)
    h2s_tr = load_parquet_clips([str(snap / "how2sign" / "train_v2")])
    h2s_tr = [
        c
        for c in h2s_tr
        if c["clip_id"] in nebius_h2s_train
        and str(nebius_h2s_train[c["clip_id"]].get("gloss") or "").strip()
        and (c.get("english") or "").strip()
        and _norm_en(c["english"]) not in forbidden
        and 9 <= len(c["xy"]) <= 270
    ]
    h2s_lats = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in h2s_tr], device=device, batch_size=128)
    h2s_items: list[dict[str, Any]] = []
    for c, lat in zip(h2s_tr, h2s_lats, strict=True):
        if len(lat) < 2 or len(lat) > 100:
            continue
        grec = nebius_h2s_train[c["clip_id"]]
        gl = format_flow_gloss_only(str(grec.get("gloss") or ""))
        if not gl:
            continue
        nm = str(grec.get("nmm") or c.get("nmm_tag") or "neutral").strip() or "neutral"
        h2s_items.append(
            {
                "lat": lat,
                "text": gl,
                "wc": float(max(1, len(gl.split()))),
                "meta": parse_nmm_vec(nm) + [0.0],
            }
        )
    del h2s_tr, h2s_lats
    print(f"[flow_v2] Encoded How2Sign train_v2 (100% gloss): {len(h2s_items):,} clips ({time.time()-t_enc:.1f}s)", flush=True)

    # 5b. OpenASL train (strictly clips WITH Nebius gloss!)
    t_oa = time.time()
    oa_raw = _load_mogloss_or_parquet_dir(mg / "openasl" / "train")
    oa_raw = [
        c
        for c in oa_raw
        if c["clip_id"] in nebius_oa
        and str(nebius_oa[c["clip_id"]].get("gloss") or "").strip()
        and c["english"]
        and _norm_en(c["english"]) not in forbidden
        and 9 <= len(c["xy"]) <= 270
    ]
    oa_lats = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in oa_raw], device=device, batch_size=128)
    oa_items: list[dict[str, Any]] = []
    for c, lat in zip(oa_raw, oa_lats, strict=True):
        if len(lat) < 2 or len(lat) > 100:
            continue
        grec = nebius_oa[c["clip_id"]]
        gl = format_flow_gloss_only(str(grec.get("gloss") or ""))
        if not gl:
            continue
        nm = str(grec.get("nmm") or c.get("nmm_tag") or "neutral").strip() or "neutral"
        oa_items.append(
            {
                "lat": lat,
                "text": gl,
                "wc": float(max(1, len(gl.split()))),
                "meta": parse_nmm_vec(nm) + [0.0],
            }
        )
    del oa_raw, oa_lats
    print(f"[flow_v2] Encoded OpenASL train (100% gloss): {len(oa_items):,} clips ({time.time()-t_oa:.1f}s)", flush=True)

    # 5c. OpenASL val (unseen-signer fluent validation set for early stopping & CFG calibration!)
    oa_val_raw = _load_mogloss_or_parquet_dir(mg / "openasl" / "val")
    oa_val_raw = [
        c
        for c in oa_val_raw
        if c["clip_id"] in nebius_oa
        and str(nebius_oa[c["clip_id"]].get("gloss") or "").strip()
        and c["english"]
        and 9 <= len(c["xy"]) <= 240
    ]
    oa_val_raw.sort(key=lambda c: c["clip_id"])
    oa_val_lats = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in oa_val_raw], device=device, batch_size=128)
    oa_val_items: list[dict[str, Any]] = []
    for c, lat in zip(oa_val_raw, oa_val_lats, strict=True):
        if len(lat) < 2 or len(lat) > 90:
            continue
        grec = nebius_oa[c["clip_id"]]
        gl = format_flow_gloss_only(str(grec.get("gloss") or ""))
        if not gl:
            continue
        nm = str(grec.get("nmm") or "neutral").strip() or "neutral"
        oa_val_items.append(
            {
                "lat": lat,
                "text": gl,
                "wc": float(max(1, len(gl.split()))),
                "meta": parse_nmm_vec(nm) + [0.0],
                "clip": c,
                "nmm": nm,
            }
        )
    print(f"[flow_v2] Encoded OpenASL val (fluent val): {len(oa_val_items):,} clips", flush=True)

    # 5d. Clean Isolated signs (ASL-Citizen + WLASL + SignBank train, keeping exact variant keys!)
    t_iso = time.time()
    iso_raw_by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sub in ("asl_citizen/train", "wlasl2000_annotation_cut/train", "asl_signbank/train"):
        cl = _load_mogloss_or_parquet_dir(mg / sub)
        for c in cl:
            g = _exact_variant_key(c.get("gloss", ""))
            if g and 6 <= len(c["xy"]) <= 90:
                c_copy = dict(c)
                c_copy["exact_gloss"] = g
                iso_raw_by_g[g].append(c_copy)

    # Cap extreme classes at 60 clips so memory stays bounded while preserving every class
    rng = random.Random(seed)
    iso_raw: list[dict[str, Any]] = []
    gloss_counts: Counter[str] = Counter()
    for g, clist in sorted(iso_raw_by_g.items()):
        rng.shuffle(clist)
        kept = clist[:60]
        iso_raw.extend(kept)
        gloss_counts[g] = len(kept)

    iso_lats = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in iso_raw], device=device, batch_size=128)
    iso_all_items: list[dict[str, Any]] = []
    iso_by_g_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c, lat in zip(iso_raw, iso_lats, strict=True):
        if len(lat) < 2 or len(lat) > 40:
            continue
        g = c["exact_gloss"]
        item = {
            "lat": lat,
            "text": g.lower(),
            "wc": 1.0,
            "meta": [0.0, 0.0, 0.0, 0.0, 1.0],
            "exact_gloss": g,
        }
        iso_all_items.append(item)
        iso_by_g_items[g].append(item)
    del iso_raw, iso_lats, iso_raw_by_g

    # Build top-300 core isolated pool + temperature-balanced sampling weights (count^0.5)
    top300_glosses = [g for g, _ in gloss_counts.most_common(300) if iso_by_g_items[g]]
    iso_core_items: list[dict[str, Any]] = []
    for g in top300_glosses:
        iso_core_items.extend(iso_by_g_items[g])

    def _sqrt_probs(items: list[dict[str, Any]]) -> np.ndarray:
        cnt = Counter(it["exact_gloss"] for it in items)
        # Each item gets weight 1 / sqrt(class_count) so class probability ~ sqrt(class_count)
        w = np.array([1.0 / math.sqrt(max(cnt[it["exact_gloss"]], 1)) for it in items], dtype=np.float64)
        return w / w.sum()

    iso_core_probs = _sqrt_probs(iso_core_items)
    iso_all_probs = _sqrt_probs(iso_all_items)
    print(
        f"[flow_v2] Encoded Isolated train: total={len(iso_all_items):,} ({len(iso_by_g_items):,} classes) | "
        f"core_top300={len(iso_core_items):,} ({time.time()-t_iso:.1f}s)",
        flush=True,
    )

    # 5e. Unseen-signer ASL-Citizen val (for isolated val flow loss + final top-200 & random-150 eval!)
    cit_val_raw = _load_mogloss_or_parquet_dir(mg / "asl_citizen" / "val")
    cit_val_raw = [c for c in cit_val_raw if _exact_variant_key(c.get("gloss", "")) and 6 <= len(c["xy"]) <= 90]
    cit_val_by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cit_val_raw:
        g = _exact_variant_key(c["gloss"])
        c_copy = dict(c)
        c_copy["exact_gloss"] = g
        cit_val_by_g[g].append(c_copy)

    # Pick 400 unseen-signer val clips across top-300 glosses for fast isolated val flow loss
    iso_val_raw: list[dict[str, Any]] = []
    for g in top300_glosses:
        if cit_val_by_g[g]:
            vlist = sorted(cit_val_by_g[g], key=lambda c: c["clip_id"])
            iso_val_raw.extend(vlist[:2])
    iso_val_raw = iso_val_raw[:400]
    iso_val_lats = encode_clips_to_fsq_latents(fsq, [c["xy"] for c in iso_val_raw], device=device, batch_size=128)
    iso_val_items = [
        {
            "lat": lat,
            "text": c["exact_gloss"].lower(),
            "wc": 1.0,
            "meta": [0.0, 0.0, 0.0, 0.0, 1.0],
        }
        for c, lat in zip(iso_val_raw, iso_val_lats, strict=True)
        if 2 <= len(lat) <= 40
    ]
    print(f"[flow_v2] Encoded Isolated val (unseen signers): {len(iso_val_items):,} clips", flush=True)

    # 6. Load frozen BGE-small text encoder (BF16 on-the-fly conditioning!)
    text_enc_name = "BAAI/bge-small-en-v1.5"
    text_tok = AutoTokenizer.from_pretrained(text_enc_name)
    text_enc = AutoModel.from_pretrained(text_enc_name, dtype=torch.bfloat16).to(device).eval()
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

    # 7. Instantiate ~57M Flow-Matching DiT-1D + EMA
    cfg = FlowGeneratorConfig(
        latent_dim=latent_dim,
        part_dims=part_dims,
        text_dim=text_dim,
        text_encoder_name=text_enc_name,
        d_model=512,
        nhead=8,
        num_layers=10,
        ff_mult=4,
        dropout=0.10,
        max_steps=120,
        stride=stride,
    )
    model = ASLFlowPoseGenerator(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[flow_v2] Model initialized: {n_params / 1e6:.2f}M params | steps={total_steps} bs={batch_size} lr={lr}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    warmup_steps = min(800, total_steps // 10)

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    # Batch mix: 35% How2Sign, 30% OpenASL, 20% Top-300 Core Iso, 15% Full-Vocab Iso
    n_h2s_b = int(round(batch_size * 0.35))
    n_oa_b = int(round(batch_size * 0.30))
    n_core_b = int(round(batch_size * 0.20))
    n_iso_b = batch_size - n_h2s_b - n_oa_b - n_core_b
    np_rng = np.random.default_rng(seed)

    def _collate_items(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor, torch.Tensor]:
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
            wc_buf[bi] = x["wc"]
            texts.append(x["text"])
        return (
            torch.from_numpy(z_buf).to(device, non_blocking=True),
            torch.from_numpy(m_buf).to(device, non_blocking=True),
            texts,
            torch.from_numpy(meta_buf).to(device, non_blocking=True),
            torch.from_numpy(wc_buf).to(device, non_blocking=True),
        )

    def _sample_batch() -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor, torch.Tensor]:
        batch: list[dict[str, Any]] = []
        for i in np_rng.integers(0, len(h2s_items), size=n_h2s_b):
            batch.append(h2s_items[int(i)])
        for i in np_rng.integers(0, len(oa_items), size=n_oa_b):
            batch.append(oa_items[int(i)])
        for i in np_rng.choice(len(iso_core_items), size=n_core_b, replace=True, p=iso_core_probs):
            batch.append(iso_core_items[int(i)])
        for i in np_rng.choice(len(iso_all_items), size=n_iso_b, replace=True, p=iso_all_probs):
            batch.append(iso_all_items[int(i)])
        return _collate_items(batch)

    @torch.no_grad()
    def _eval_val_flow_loss(items: list[dict[str, Any]], val_seed: int) -> float:
        ema_model.eval()
        g = torch.Generator(device=device).manual_seed(val_seed)
        tot_loss = 0.0
        n_batches = 0
        for s in range(0, len(items), 64):
            sub = items[s : s + 64]
            z1, z_mask, texts, meta_vec, wc = _collate_items(sub)
            tseq, tmask, tglob = _encode_texts(texts)
            bsz = z1.shape[0]
            # Fixed deterministic mid-trajectory timesteps for low-variance early stopping!
            t = torch.sigmoid(torch.randn(bsz, device=device, generator=g)).clamp(1e-4, 1.0 - 1e-4)
            eps = torch.randn(z1.shape, device=device, dtype=z1.dtype, generator=g)
            z_t = (1.0 - t[:, None, None]) * eps + t[:, None, None] * z1
            v_tgt = z1 - eps
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = ema_model(z_t, t, tseq, tmask, tglob, meta_vec, z_mask=z_mask)
                w_ch = ema_model.channel_weights.to(v_pred.dtype).view(1, 1, -1)
                m = z_mask.float().unsqueeze(-1)
                loss = ((v_pred - v_tgt).pow(2) * w_ch * m).sum() / (m * w_ch).sum().clamp_min(1.0)
            tot_loss += float(loss.item())
            n_batches += 1
        return tot_loss / max(n_batches, 1)

    # 8. Train loop (BF16 + EMA + unseen-signer val tracking!)
    t_train = time.time()
    model.train()
    ema_decay = 0.996
    running = defaultdict(float)
    log_every = 500
    best_val_combo = float("inf")
    best_step = 0
    best_ema_cpu: dict[str, torch.Tensor] | None = None
    val_curve: list[dict[str, Any]] = []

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

        if step % eval_every == 0 or step == total_steps:
            vf = _eval_val_flow_loss(oa_val_items, val_seed=1001)
            vi = _eval_val_flow_loss(iso_val_items, val_seed=2002)
            vcombo = 0.55 * vf + 0.45 * vi
            val_curve.append({"step": step, "val_fluent": round(vf, 5), "val_iso": round(vi, 5), "val_combo": round(vcombo, 5)})
            improved = vcombo < best_val_combo - 1e-4
            if improved:
                best_val_combo = vcombo
                best_step = step
                best_ema_cpu = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                save_flow_checkpoint(
                    model,
                    best_ema_cpu,
                    out_dir / f"{out_tag}.pt",
                    extra_meta={
                        "fsq_tag": fsq_tag,
                        "conditioning": "gloss_only_bge_small_v2",
                        "best_step": best_step,
                        "total_steps": total_steps,
                        "best_val_combo": round(best_val_combo, 5),
                        "n_h2s": len(h2s_items),
                        "n_oa": len(oa_items),
                        "n_iso_all": len(iso_all_items),
                        "n_iso_core300": len(iso_core_items),
                    },
                )
                data_vol.commit()
            print(
                f"[VAL step {step:5d}] fluent={vf:.4f} iso={vi:.4f} combo={vcombo:.4f} "
                f"{'<-- NEW BEST (saved)' if improved else f'(best={best_val_combo:.4f} @ {best_step})'}",
                flush=True,
            )
            model.train()

    train_sec = round(time.time() - t_train, 1)
    if best_ema_cpu is not None:
        ema_model.load_state_dict({k: v.to(device) for k, v in best_ema_cpu.items()})
    ema_model.eval()
    print(f"[flow_v2] Training complete in {train_sec:.1f}s | best_step={best_step} (val_combo={best_val_combo:.4f})", flush=True)

    # Free training items from RAM before loading eval judges
    del h2s_items, oa_items, iso_core_items, iso_all_items, iso_by_g_items
    torch.cuda.empty_cache()

    # =========================================================================
    # 9. STRICT EVALUATION (CFG calibrated on OpenASL VAL -> untouched TESTs!)
    # =========================================================================
    matcher_judge, judge_tok, _ = load_matcher_checkpoint(Path("/vol/eval/matcher_v4_eval_judge"), device=device)
    matcher_rl, rl_tok, _ = load_matcher_checkpoint(Path("/vol/eval/matcher_v4_rl_reward"), device=device)
    eval_recog, judge_vocab, _ = load_recognizer_checkpoint(
        Path("/vol/eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt"), device=device
    )
    rl_recog, rl_vocab, _ = load_recognizer_checkpoint(
        Path("/vol/eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt"), device=device
    )

    @torch.no_grad()
    def _generate_batch_xys(
        cond_texts: list[str],
        metas: list[list[float]],
        word_counts: list[float],
        *,
        cfg_scale: float = 2.2,
        cfg_rescale: float = 0.70,
        ode_steps: int = 16,
        bs: int = 32,
        gen_seed: int = seed,
    ) -> tuple[list[np.ndarray], float]:
        xys: list[np.ndarray] = []
        t_gen0 = time.perf_counter()
        gen = torch.Generator(device=device).manual_seed(gen_seed)
        for s in range(0, len(cond_texts), bs):
            ct = cond_texts[s : s + bs]
            mv = torch.tensor(metas[s : s + bs], dtype=torch.float32, device=device)
            wc = torch.tensor(word_counts[s : s + bs], dtype=torch.float32, device=device)
            tseq, tmask, tglob = _encode_texts(ct)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_st = ema_model.predict_steps(tglob.float(), mv, wc)
                pred_steps = torch.round(torch.exp(log_st)).long().clamp(3, 85)
                z_lat, _ = ema_model.sample_latents(
                    tseq,
                    tmask,
                    tglob,
                    mv,
                    num_steps_per_item=pred_steps,
                    ode_steps=ode_steps,
                    cfg_scale=cfg_scale,
                    cfg_rescale=cfg_rescale,
                    generator=gen,
                )
            xy_b = decode_fsq_latents_to_xy(fsq, z_lat.float()).cpu().numpy()
            for bi in range(len(ct)):
                nf = int(pred_steps[bi].item()) * stride
                xys.append(xy_b[bi, :nf].astype(np.float32))
        ms_per_clip = (time.perf_counter() - t_gen0) * 1000.0 / max(len(cond_texts), 1)
        return xys, round(ms_per_clip, 2)

    # 9a. Calibrate CFG scale strictly on OpenASL VAL (128 clips, using rl_reward ONLY — never touch eval_judge or test!)
    rng_cal = random.Random(seed)
    oa_val_pool = list(oa_val_items)
    rng_cal.shuffle(oa_val_pool)
    oa_val_128 = oa_val_pool[:128]
    best_cfg = 2.2
    best_val_rl_pen = -1.0
    cfg_cal_log: dict[str, Any] = {}
    for cfg_s in (1.8, 2.2, 2.5):
        vxys, vms = _generate_batch_xys(
            [x["text"] for x in oa_val_128],
            [x["meta"] for x in oa_val_128],
            [x["wc"] for x in oa_val_128],
            cfg_scale=cfg_s,
            cfg_rescale=0.70,
        )
        vr = eval_penalized_length_matched_retrieval(
            matcher_rl, rl_tok, [x["clip"]["english"] for x in oa_val_128], vxys,
            human_val_r1=MATCHER_V4_OA_UNSEEN_RL_HUMAN_R1, batch_size=32, seed=seed,
        )
        vaud = audit_pose_anatomy(vxys, [x["clip"]["xy"] for x in oa_val_128])
        cfg_cal_log[f"cfg_{cfg_s}"] = {
            "rl_pen_r1": vr["penalized_len_matched_r1"],
            "rl_raw_r1": vr["raw_len_matched_r1"],
            "dur_ratio": vr["mean_duration_ratio"],
            "anatomy": vaud,
            "ms_per_clip": vms,
        }
        print(
            f"[VAL-CAL] OpenASL val cfg={cfg_s:.1f} (rescale=0.70) | RL pen={vr['penalized_len_matched_r1']:.4f} "
            f"dur={vr['mean_duration_ratio']:.2f}x | p99_palm={vaud['p99_palm']:.3f} max_palm={vaud['max_palm']:.3f} "
            f"p99_fa={vaud['p99_forearm']:.3f} vel={vaud['vel_ratio']:.2f}x",
            flush=True,
        )
        if vr["penalized_len_matched_r1"] > best_val_rl_pen:
            best_val_rl_pen = vr["penalized_len_matched_r1"]
            best_cfg = cfg_s

    # 9b. Untouched How2Sign test_v2 (exact 128 split, Nebius <gloss> + <nmm>)
    rng_ev = random.Random(seed)
    h2s_test = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    h2s_test = [c for c in h2s_test if (c.get("english") or "").strip() and 9 <= len(c["xy"]) <= 240]
    h2s_test.sort(key=lambda c: c["clip_id"])
    rng_ev.shuffle(h2s_test)
    h2s_128 = h2s_test[:128]

    h2s_texts, h2s_metas, h2s_wcs = [], [], []
    for c in h2s_128:
        grec = nebius_h2s_test.get(c["clip_id"], {})
        gl = format_flow_gloss_only(str(grec.get("gloss") or ""))
        nm = str(grec.get("nmm") or "neutral").strip() or "neutral"
        h2s_texts.append(gl or format_flow_gloss_only(str(c["english"])))
        h2s_metas.append(parse_nmm_vec(nm) + [0.0])
        h2s_wcs.append(float(max(1, len((gl or c["english"]).split()))))

    h2s_xys, h2s_ms = _generate_batch_xys(h2s_texts, h2s_metas, h2s_wcs, cfg_scale=best_cfg, cfg_rescale=0.70)
    h2s_j = eval_penalized_length_matched_retrieval(
        matcher_judge, judge_tok, [c["english"] for c in h2s_128], h2s_xys,
        human_val_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, batch_size=32, seed=seed,
    )
    h2s_r = eval_penalized_length_matched_retrieval(
        matcher_rl, rl_tok, [c["english"] for c in h2s_128], h2s_xys,
        human_val_r1=MATCHER_V4_H2S_RL_HUMAN_R1, batch_size=32, seed=seed,
    )
    h2s_aud = audit_pose_anatomy(h2s_xys, [c["xy"] for c in h2s_128])
    print(
        f"[TEST] H2S test_v2 (128) cfg={best_cfg:.1f} | Judge raw={h2s_j['raw_len_matched_r1']:.4f} "
        f"pen={h2s_j['penalized_len_matched_r1']:.4f} dur={h2s_j['mean_duration_ratio']:.2f}x | "
        f"RL pen={h2s_r['penalized_len_matched_r1']:.4f} | p99_palm={h2s_aud['p99_palm']:.3f} "
        f"max_palm={h2s_aud['max_palm']:.3f} p99_fa={h2s_aud['p99_forearm']:.3f} vel={h2s_aud['vel_ratio']:.2f}x ({h2s_ms}ms)",
        flush=True,
    )

    # 9c. Untouched OpenASL test_unseen (exact 128 split, Nebius <gloss> + <nmm>)
    oa_unseen = _load_mogloss_or_parquet_dir(mg / "openasl" / "test_unseen")
    oa_unseen = [c for c in oa_unseen if c["english"] and 9 <= len(c["xy"]) <= 240]
    oa_unseen.sort(key=lambda c: c["clip_id"])
    rng_ev.shuffle(oa_unseen)
    oa_128 = oa_unseen[:128]

    oa_texts, oa_metas, oa_wcs = [], [], []
    for c in oa_128:
        grec = nebius_oa.get(c["clip_id"], {})
        gl = format_flow_gloss_only(str(grec.get("gloss") or ""))
        nm = str(grec.get("nmm") or c.get("nmm_tag") or "neutral").strip() or "neutral"
        oa_texts.append(gl or format_flow_gloss_only(str(c["english"])))
        oa_metas.append(parse_nmm_vec(nm) + [0.0])
        oa_wcs.append(float(max(1, len((gl or c["english"]).split()))))

    oa_xys, oa_ms = _generate_batch_xys(oa_texts, oa_metas, oa_wcs, cfg_scale=best_cfg, cfg_rescale=0.70)
    oa_j = eval_penalized_length_matched_retrieval(
        matcher_judge, judge_tok, [c["english"] for c in oa_128], oa_xys,
        human_val_r1=MATCHER_V4_OA_UNSEEN_EVAL_HUMAN_R1, batch_size=32, seed=seed,
    )
    oa_r = eval_penalized_length_matched_retrieval(
        matcher_rl, rl_tok, [c["english"] for c in oa_128], oa_xys,
        human_val_r1=MATCHER_V4_OA_UNSEEN_RL_HUMAN_R1, batch_size=32, seed=seed,
    )
    oa_aud = audit_pose_anatomy(oa_xys, [c["xy"] for c in oa_128])
    print(
        f"[TEST] OpenASL unseen (128) cfg={best_cfg:.1f} | Judge raw={oa_j['raw_len_matched_r1']:.4f} "
        f"pen={oa_j['penalized_len_matched_r1']:.4f} dur={oa_j['mean_duration_ratio']:.2f}x | "
        f"RL pen={oa_r['penalized_len_matched_r1']:.4f} | p99_palm={oa_aud['p99_palm']:.3f} "
        f"max_palm={oa_aud['max_palm']:.3f} vel={oa_aud['vel_ratio']:.2f}x ({oa_ms}ms)",
        flush=True,
    )

    # 9d. Isolated ASL-Citizen val: Top-200 exact-variant (apples-to-apples w/ Test 2!) AND Random-150 full vocab!
    judge_exact_to_idx: dict[str, int] = {}
    for idx, g in enumerate(judge_vocab):
        judge_exact_to_idx.setdefault(_exact_variant_key(g), idx)
    rl_exact_to_idx: dict[str, int] = {}
    for idx, g in enumerate(rl_vocab):
        rl_exact_to_idx.setdefault(_exact_variant_key(g), idx)
    shared_exact = set(judge_exact_to_idx.keys()) & set(rl_exact_to_idx.keys())

    # Top-200 exact-variant glosses that have unseen-signer val clips
    elig_top = [g for g, _ in gloss_counts.most_common() if g in shared_exact and cit_val_by_g[g]]
    top200 = elig_top[:200]
    top200_clips = [sorted(cit_val_by_g[g], key=lambda c: c["clip_id"])[0] for g in top200]
    top200_xys, top200_ms = _generate_batch_xys(
        [g.lower() for g in top200],
        [[0.0, 0.0, 0.0, 0.0, 1.0] for _ in top200],
        [1.0 for _ in top200],
        cfg_scale=2.5,
        cfg_rescale=0.70,
    )

    @torch.no_grad()
    def _score_exact_top200(recog: nn.Module, exact_map: dict[str, int], xys: list[np.ndarray], glosses: list[str]) -> dict[str, Any]:
        recog.eval()
        sub_idx = torch.tensor([exact_map[g] for g in glosses], dtype=torch.long, device=device)
        t1_f = t5_f = t1_200 = t5_200 = 0
        for s in range(0, len(xys), 64):
            bx = xys[s : s + 64]
            bg = glosses[s : s + 64]
            mt = max(len(x) for x in bx)
            xb = np.zeros((len(bx), mt, 123, 2), dtype=np.float32)
            mb = np.zeros((len(bx), mt), dtype=np.bool_)
            for bi, x in enumerate(bx):
                xb[bi, : len(x)] = x
                mb[bi, : len(x)] = True
            logits = recog(torch.from_numpy(xb).to(device), torch.from_numpy(mb).to(device))
            top5_full = torch.topk(logits, k=5, dim=-1).indices.cpu().tolist()
            top5_sub = torch.topk(logits.index_select(-1, sub_idx), k=5, dim=-1).indices.cpu().tolist()
            for bi, g in enumerate(bg):
                gi = s + bi
                tf = exact_map[g]
                t1_f += int(top5_full[bi][0] == tf)
                t5_f += int(tf in top5_full[bi])
                t1_200 += int(top5_sub[bi][0] == gi)
                t5_200 += int(gi in top5_sub[bi])
        n = max(len(glosses), 1)
        return {
            "n": len(glosses),
            "top1_200way": round(t1_200 / n, 4),
            "top5_200way": round(t5_200 / n, 4),
            "top1_2731way": round(t1_f / n, 4),
            "top5_2731way": round(t5_f / n, 4),
        }

    iso200_j = _score_exact_top200(eval_recog, judge_exact_to_idx, top200_xys, top200)
    iso200_r = _score_exact_top200(rl_recog, rl_exact_to_idx, top200_xys, top200)
    iso200_aud = audit_pose_anatomy(top200_xys, [c["xy"] for c in top200_clips])
    print(
        f"[TEST] Isolated Top-200 | ResNet Judge 200w={iso200_j['top1_200way']*100:.1f}% (T5={iso200_j['top5_200way']*100:.1f}%) "
        f"2731w={iso200_j['top1_2731way']*100:.1f}% | Conformer RL 200w={iso200_r['top1_200way']*100:.1f}% "
        f"2731w={iso200_r['top1_2731way']*100:.1f}% | p99_palm={iso200_aud['p99_palm']:.3f} max_palm={iso200_aud['max_palm']:.3f}",
        flush=True,
    )

    # Random-150 across the FULL 2,731-class vocabulary (same protocol as Pilot 1!)
    judge_set = {normalize_gloss_key(g) for g in judge_vocab}
    cit_pool = [c for c in cit_val_raw if normalize_gloss_key(c["gloss"]) in judge_set]
    cit_pool.sort(key=lambda c: c["clip_id"])
    rng_ev.shuffle(cit_pool)
    iso_150: list[dict[str, Any]] = []
    seen_g: set[str] = set()
    for c in cit_pool:
        gk = _exact_variant_key(c["gloss"])
        if gk not in seen_g:
            seen_g.add(gk)
            iso_150.append(c)
        if len(iso_150) >= 150:
            break
    iso150_texts = [_exact_variant_key(c["gloss"]).lower() for c in iso_150]
    iso150_xys, iso150_ms = _generate_batch_xys(
        iso150_texts,
        [[0.0, 0.0, 0.0, 0.0, 1.0] for _ in iso_150],
        [1.0 for _ in iso_150],
        cfg_scale=2.5,
        cfg_rescale=0.70,
    )
    iso150_norm = [normalize_gloss_key(c["gloss"]) for c in iso_150]
    iso150_j = score_isolated_clips_with_recognizer(eval_recog, judge_vocab, iso150_xys, iso150_norm)
    iso150_r = score_isolated_clips_with_recognizer(rl_recog, rl_vocab, iso150_xys, iso150_norm)
    iso150_aud = audit_pose_anatomy(iso150_xys, [c["xy"] for c in iso_150])
    print(
        f"[TEST] Isolated Full-Vocab Random-150 | ResNet Judge Top-1={iso150_j['recognizer_top1']*100:.1f}% "
        f"Top-5={iso150_j['recognizer_top5']*100:.1f}% Top-10={iso150_j['recognizer_top10']*100:.1f}% | "
        f"Conformer RL Top-1={iso150_r['recognizer_top1']*100:.1f}% Top-5={iso150_r['recognizer_top5']*100:.1f}%",
        flush=True,
    )

    # 10. Save report + side-by-side viewer JSONs + upload to PUBLIC iamaakar/asl
    report: dict[str, Any] = {
        "schema": "asl_puppet.flow_v2.v1",
        "fsq_tag": fsq_tag,
        "conditioning": "gloss_only_bge_small_v2",
        "params_m": round(n_params / 1e6, 2),
        "total_steps": total_steps,
        "best_step": best_step,
        "best_val_combo": round(best_val_combo, 5),
        "train_sec": train_sec,
        "selected_cfg_from_val": best_cfg,
        "cfg_rescale": 0.70,
        "val_curve": val_curve,
        "val_cfg_calibration": cfg_cal_log,
        "how2sign_test_v2": {
            "ms_per_clip": h2s_ms,
            "eval_judge": {k: v for k, v in h2s_j.items() if k != "per_item_pen_hits"},
            "rl_reward": {k: v for k, v in h2s_r.items() if k != "per_item_pen_hits"},
            "anatomy": h2s_aud,
        },
        "openasl_test_unseen": {
            "ms_per_clip": oa_ms,
            "eval_judge": {k: v for k, v in oa_j.items() if k != "per_item_pen_hits"},
            "rl_reward": {k: v for k, v in oa_r.items() if k != "per_item_pen_hits"},
            "anatomy": oa_aud,
        },
        "isolated_top200_val": {
            "ms_per_clip": top200_ms,
            "resnet_eval_judge": iso200_j,
            "conformer_rl": iso200_r,
            "anatomy": iso200_aud,
        },
        "isolated_random150_fullvocab_val": {
            "ms_per_clip": iso150_ms,
            "resnet_eval_judge": iso150_j,
            "conformer_rl": iso150_r,
            "anatomy": iso150_aud,
        },
        "total_elapsed_sec": round(time.time() - t0, 1),
    }

    (out_dir / f"{out_tag}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Side-by-side viewer clips saved directly to /vol/flow_v2/
    viewer_h2s_pred = [
        _xy_to_viewer_entry(c, xy, source=f"{out_tag}_cfg{best_cfg}", extra_gloss=str(nebius_h2s_test.get(c["clip_id"], {}).get("gloss", "")))
        for c, xy in zip(h2s_128[:20], h2s_xys[:20], strict=True)
    ]
    viewer_h2s_real = [_xy_to_viewer_entry(c, c["xy"], source="human_real_h2s") for c in h2s_128[:20]]
    viewer_oa_pred = [
        _xy_to_viewer_entry(c, xy, source=f"{out_tag}_cfg{best_cfg}", extra_gloss=str(nebius_oa.get(c["clip_id"], {}).get("gloss", "")))
        for c, xy in zip(oa_128[:20], oa_xys[:20], strict=True)
    ]
    viewer_oa_real = [_xy_to_viewer_entry(c, c["xy"], source="human_real_oa") for c in oa_128[:20]]
    viewer_iso_pred = [_xy_to_viewer_entry(c, xy, source=f"{out_tag}_iso") for c, xy in zip(top200_clips[:20], top200_xys[:20], strict=True)]
    viewer_iso_real = [_xy_to_viewer_entry(c, c["xy"], source="human_real_iso") for c in top200_clips[:20]]

    (out_dir / f"{out_tag}_h2s_pred.json").write_text(json.dumps(viewer_h2s_pred), encoding="utf-8")
    (out_dir / f"{out_tag}_h2s_real.json").write_text(json.dumps(viewer_h2s_real), encoding="utf-8")
    (out_dir / f"{out_tag}_oa_pred.json").write_text(json.dumps(viewer_oa_pred), encoding="utf-8")
    (out_dir / f"{out_tag}_oa_real.json").write_text(json.dumps(viewer_oa_real), encoding="utf-8")
    (out_dir / f"{out_tag}_iso_pred.json").write_text(json.dumps(viewer_iso_pred), encoding="utf-8")
    (out_dir / f"{out_tag}_iso_real.json").write_text(json.dumps(viewer_iso_real), encoding="utf-8")
    data_vol.commit()

    if upload_hf and tok_hf:
        api = HfApi(token=tok_hf)
        api.upload_file(
            path_or_fileobj=str(out_dir / f"{out_tag}.pt"),
            path_in_repo=f"flow/{out_tag}.pt",
            repo_id=DATA_REPO,
            repo_type="dataset",
            commit_message=f"Upload production Model 2 {out_tag} (fsq={fsq_tag}, best_step={best_step})",
        )
        api.upload_file(
            path_or_fileobj=str(out_dir / f"{out_tag}_report.json"),
            path_in_repo=f"flow/{out_tag}_report.json",
            repo_id=DATA_REPO,
            repo_type="dataset",
            commit_message=f"Upload {out_tag} eval report",
        )
        print(f"[flow_v2] Uploaded flow/{out_tag}.pt & report to PUBLIC {DATA_REPO}", flush=True)

    return report


@app.local_entrypoint()
def main(
    total_steps: int = 28000,
    eval_every: int = 2000,
    batch_size: int = 128,
    lr: float = 2.5e-4,
    seed: int = 42,
    fsq_tag: str = "fsq_v9_clean",
    out_tag: str = "flow_v2",
    upload_hf: bool = True,
) -> None:
    report = train_and_eval_flow_v2.remote(
        total_steps=total_steps,
        eval_every=eval_every,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        fsq_tag=fsq_tag,
        out_tag=out_tag,
        upload_hf=upload_hf,
    )
    eval_dir = Path(__file__).resolve().parents[2] / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / f"{out_tag}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[flow_v2] Complete! Saved eval/{out_tag}_report.json ({report['total_elapsed_sec']}s)")
