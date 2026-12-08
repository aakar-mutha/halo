"""Train TWO Strictly Disjoint Multi-Corpus ASL Motion <-> Text Matchers (Matcher v4) on `1x L40S`.

Upgrades Matcher v3 on 5 orthogonal axes while preserving 100% zero-overlap anti-hacking isolation:
  1. 692-dim Scale-Invariant Stokoe V4 features (palm-normalized hands, finger bone unit dirs,
     anatomical contact anchors, 2nd-order tap/flick acceleration — FP32-safe inside BF16!).
  2. Higher temporal resolution (`fixed_len=128` -> 32 sign segments instead of 24) + `hidden_dim=512`.
  3. Architecturally disjoint upgraded backbones + stronger 768-d text encoders (top 4 layers unfrozen):
       - Half 0 (`rl_reward`):  6-layer Conformer + `sentence-transformers/all-mpnet-base-v2`
       - Half 1 (`eval_judge`): 8-block zero-attention Dilated SE-ResNet + `BAAI/bge-base-en-v1.5`
  4. Full 2x multi-corpus data (~210k continuous clips/half across all 5 corpora + disjoint isolated),
     duplicate-text-masked InfoNCE, 50% within-video + 30% length-matched hard batches + 20% lexical.
  5. GPU-vectorized L<->R mirroring + scale/shift/noise, BF16 autocast, EMA (0.998), non-finite guard.

Uploads to PUBLIC `iamaakar/asl/eval/matcher_v4_{rl_reward,eval_judge}/`.
"""

from __future__ import annotations

import copy
import hashlib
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

APP_NAME = "asl-puppet-matcher-v4"
DATA_REPO = "iamaakar/asl"
VOL_NAME = "asl-puppet-data"
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "numpy", "scipy", "pyarrow", "huggingface_hub")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/tmp/hf"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)


def _get_hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")
    return tok


def _norm_en(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\?']", "", (s or "").lower())).strip()


def _video_half(key: str) -> int:
    return int(hashlib.blake2b(key.encode("utf-8"), digest_size=4).hexdigest(), 16) % 2


def _build_mirror_perm_123() -> list[int]:
    """Exact 123-pt canonical L<->R keypoint swap permutation for GPU-vectorized mirroring."""
    perm = list(range(123))
    # Body pairs: (1,2), (3,4), (5,6), (7,8), (9,10), (11,12)
    for a, b in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)):
        perm[a], perm[b] = b, a
    # Left hand (13..33) <-> Right hand (34..54)
    for i in range(21):
        perm[13 + i] = 34 + i
        perm[34 + i] = 13 + i
    # Face 68-pt (55..122): jaw (0..16), brows (17..26), nose bottom (31..35), eyes (36..47), outer/inner mouth
    f_pairs = (
        [(i, 16 - i) for i in range(8)]
        + [(17 + i, 26 - i) for i in range(5)]
        + [(31, 35), (32, 34)]
        + [(36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46)]
        + [(48, 54), (49, 53), (50, 52), (59, 55), (58, 56)]
        + [(60, 64), (61, 63), (67, 65)]
    )
    for a, b in f_pairs:
        perm[55 + a], perm[55 + b] = 55 + b, 55 + a
    return perm


def _load_half_clips(
    dir_path: Path,
    *,
    corpus: str,
    target_half: int | None,
    max_clips: int,
    is_eval_dup_fn,
    seed: int = 42,
) -> list[dict[str, Any]]:
    import numpy as np
    import pyarrow.parquet as pq

    if not dir_path.exists():
        return []
    files = sorted(dir_path.glob("*.parquet"))
    if not files:
        return []
    rng = random.Random(seed)
    rng.shuffle(files)

    out: list[dict[str, Any]] = []
    for fp in files:
        cols = ["clip_id", "video_id", "english", "gloss", "xy_f16", "xy_shape"]
        avail = set(pq.read_schema(fp).names)
        rows = pq.read_table(fp, columns=[c for c in cols if c in avail]).to_pylist()
        rng.shuffle(rows)
        for r in rows:
            en = str(r.get("english") or "").strip()
            if not en:
                continue
            vid = str(r.get("video_id") or r.get("clip_id") or "").strip()
            vid_key = f"{corpus}:{vid}"
            if target_half is not None and _video_half(vid_key) != target_half:
                continue
            if is_eval_dup_fn is not None and is_eval_dup_fn(en):
                continue
            sh = tuple(r["xy_shape"])
            if sh[0] < 6:
                continue
            xy = np.frombuffer(r["xy_f16"], dtype=np.float16).reshape(sh).astype(np.float32)
            if not np.isfinite(xy).all():
                continue
            out.append(
                {
                    "clip_id": r["clip_id"],
                    "corpus": corpus,
                    "vid": vid_key,
                    "english": en,
                    "gloss": str(r.get("gloss") or ""),
                    "xy": xy,
                }
            )
            if len(out) >= max_clips:
                return out
    return out


@app.function(
    image=gpu_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=4 * 3600,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def train_and_verify_matcher_v4(
    role: str = "rl_reward",
    epochs: int = 12,
    batch_size: int = 192,
    clips_per_epoch: int = 140000,
    lr: float = 2.5e-4,
    text_lr: float = 3.0e-5,
    seed: int = 42,
    push_to_hub: bool = True,
) -> dict[str, Any]:
    """Train one strictly disjoint Multi-Corpus Matcher v4 (`rl_reward` or `eval_judge`) on 1x L40S."""
    import numpy as np
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    from asl_puppet.eval.motion_text_matcher import (
        MotionTextMatcherV2,
        encode_corpus,
        eval_batched_retrieval,
        eval_within_video_retrieval,
        save_matcher_checkpoint,
    )
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    vol.reload()
    tok_hf = _get_hf_token()

    if role == "rl_reward":
        target_half = 0
        motion_arch = "conformer"
        text_model_name = "sentence-transformers/all-mpnet-base-v2"
        iso_dirs = ["/vol/mogloss/asl_citizen/train", "/vol/mogloss/wlasl2000_annotation_cut/train"]
        repo_subdir = "eval/matcher_v4_rl_reward"
    elif role == "eval_judge":
        target_half = 1
        motion_arch = "se_dilated_resnet"
        text_model_name = "BAAI/bge-base-en-v1.5"
        iso_dirs = ["/vol/mogloss/asl_citizen/test", "/vol/mogloss/wlasl2000_annotation_cut/test"]
        repo_subdir = "eval/matcher_v4_eval_judge"
    else:
        raise ValueError(f"role must be 'rl_reward' or 'eval_judge', got {role}")

    # 1. Load ALL held-out eval benchmarks (100% untouched during training & checkpoint selection!)
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=["how2sign/train_v2/*.parquet", "how2sign/val_v2/*.parquet", "how2sign/test_v2/*.parquet"],
            token=tok_hf,
        )
    )
    h2s_val = [c for c in load_parquet_clips([str(snap / "how2sign" / "val_v2")]) if (c.get("english") or "").strip()]
    h2s_test = [c for c in load_parquet_clips([str(snap / "how2sign" / "test_v2")]) if (c.get("english") or "").strip()]

    mg = Path("/vol/mogloss")
    openasl_val = _load_half_clips(mg / "openasl" / "val", corpus="openasl", target_half=None, max_clips=1000, is_eval_dup_fn=None)
    openasl_test_unseen = _load_half_clips(mg / "openasl" / "test_unseen", corpus="openasl", target_half=None, max_clips=1000, is_eval_dup_fn=None)
    openasl_test_seen = _load_half_clips(mg / "openasl" / "test", corpus="openasl", target_half=None, max_clips=1000, is_eval_dup_fn=None)
    yt_val = _load_half_clips(mg / "youtube_asl" / "val", corpus="youtube_asl", target_half=None, max_clips=1000, is_eval_dup_fn=None)
    yt_test = _load_half_clips(mg / "youtube_asl" / "test", corpus="youtube_asl", target_half=None, max_clips=4000, is_eval_dup_fn=None)

    # Strict exact + token-Jaccard >= 0.75 contamination scrub over ALL held-out eval texts!
    forb_exact: set[str] = set()
    forb_sets: list[set[str]] = []
    for c in (*h2s_val, *h2s_test, *openasl_val, *openasl_test_unseen, *openasl_test_seen, *yt_val, *yt_test):
        ns = _norm_en(c.get("english", ""))
        if ns and ns not in forb_exact:
            forb_exact.add(ns)
            ts = set(ns.split())
            if len(ts) >= 3:
                forb_sets.append(ts)
    inv_forb: dict[str, list[int]] = defaultdict(list)
    for ei, ts in enumerate(forb_sets):
        for w in ts:
            inv_forb[w].append(ei)

    def _is_eval_dup(en: str) -> bool:
        ns = _norm_en(en)
        if not ns or ns in forb_exact:
            return True
        ts = set(ns.split())
        if len(ts) < 3:
            return False
        cc: dict[int, int] = defaultdict(int)
        for w in ts:
            for ei in inv_forb.get(w, ()):
                cc[ei] += 1
        return any((inter / (len(ts) + len(forb_sets[ei]) - inter)) >= 0.75 for ei, inter in cc.items())

    # 2. Load FULL strictly disjoint Half-{0,1} across ALL 5 corpora (~190k-215k clips/half!)
    h2s_half = _load_half_clips(snap / "how2sign" / "train_v2", corpus="how2sign", target_half=target_half, max_clips=25000, is_eval_dup_fn=_is_eval_dup, seed=seed)
    openasl_half = _load_half_clips(mg / "openasl" / "train", corpus="openasl", target_half=target_half, max_clips=50000, is_eval_dup_fn=_is_eval_dup, seed=seed)
    yt_half = _load_half_clips(mg / "youtube_asl" / "train", corpus="youtube_asl", target_half=target_half, max_clips=90000, is_eval_dup_fn=_is_eval_dup, seed=seed)
    sl25_half = _load_half_clips(mg / "youtube_sl25_ase" / "train", corpus="youtube_sl25_ase", target_half=target_half, max_clips=30000, is_eval_dup_fn=_is_eval_dup, seed=seed)
    stem_half = _load_half_clips(mg / "asl_stem_wiki" / "train", corpus="asl_stem_wiki", target_half=target_half, max_clips=20000, is_eval_dup_fn=_is_eval_dup, seed=seed)

    # Slightly upsample How2Sign (2x) in training mix since How2Sign is our hardest clean-studio benchmark!
    all_cont = h2s_half + openasl_half + yt_half + sl25_half + stem_half

    vids = sorted({c["vid"] for c in all_cont})
    rng = random.Random(seed)
    rng.shuffle(vids)
    n_dev_v = max(25, int(round(0.04 * len(vids))))
    dev_vid_set = set(vids[:n_dev_v])
    tr_cont = [c for c in all_cont if c["vid"] not in dev_vid_set]
    dev_cont = [c for c in all_cont if c["vid"] in dev_vid_set]
    if len(dev_cont) > 2048:
        dev_cont = rng.sample(dev_cont, 2048)

    # Upsample clean How2Sign training clips 2x so the model gets balanced clean-studio + wild-YouTube signal
    tr_h2s_extra = [c for c in tr_cont if c["corpus"] == "how2sign"]
    tr_pool = tr_cont + tr_h2s_extra

    tr_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in tr_pool:
        tr_by_vid[c["vid"]].append(c)
    tr_vids = list(tr_by_vid.keys())

    # Strictly disjoint native-RTMPose isolated lexical anchors
    iso_items: list[dict[str, Any]] = []
    for idir in iso_dirs:
        if Path(idir).exists():
            for c in load_parquet_clips([idir]):
                g = normalize_gloss_key(c.get("gloss", "")).lower().replace("_", " ").strip()
                if g and 8 <= len(c["xy"]) <= 60:
                    iso_items.append({"english": g, "xy": c["xy"], "vid": f"iso_{g}", "corpus": "iso"})

    corpus_counts = {
        "how2sign": len(h2s_half),
        "openasl": len(openasl_half),
        "youtube_asl": len(yt_half),
        "youtube_sl25_ase": len(sl25_half),
        "asl_stem_wiki": len(stem_half),
        "iso_aux": len(iso_items),
        "tr_pool_total": len(tr_pool),
    }
    print(
        f"[matcher_v4:{role}] arch={motion_arch} text={text_model_name} | "
        f"counts={corpus_counts} | dev={len(dev_cont):,}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(text_model_name)
    model = MotionTextMatcherV2(
        text_model_name=text_model_name,
        motion_arch=motion_arch,
        embed_dim=256,
        hidden_dim=512,
        feature_version="v4",
        fixed_len=128,
        freeze_text_bottom=True,
        unfreeze_last_n_layers=4,
        from_pretrained_text=True,
    ).to(device)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = 0.998

    text_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("text_encoder.")]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("text_encoder.")]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": lr, "weight_decay": 1e-2},
            {"params": text_params, "lr": text_lr, "weight_decay": 1e-2},
        ]
    )
    # 1-epoch linear warmup -> cosine decay (essential for 6-layer Conformer stability!)
    total_steps_est = max(100, epochs * (clips_per_epoch // batch_size))
    warmup_steps = max(50, clips_per_epoch // batch_size)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps_est - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    mirror_perm = torch.tensor(_build_mirror_perm_123(), dtype=torch.long, device=device)
    max_frames = 180
    max_text_len = 32

    def _gpu_augment(xy_t: torch.Tensor) -> torch.Tensor:
        """Blazing-fast GPU-vectorized L<->R mirror + scale + shift + jitter."""
        b = xy_t.shape[0]
        # 50% L<->R mirror
        do_m = torch.rand((b, 1, 1, 1), device=xy_t.device) < 0.5
        mir = xy_t[:, :, mirror_perm, :].clone()
        mir[..., 0] = -mir[..., 0]
        xy_t = torch.where(do_m, mir, xy_t)
        # Scale + shift + subtle keypoint jitter
        sc = torch.empty((b, 1, 1, 1), device=xy_t.device).uniform_(0.93, 1.07)
        sh = torch.empty((b, 1, 1, 2), device=xy_t.device).normal_(0.0, 0.022)
        noise = torch.empty_like(xy_t).normal_(0.0, 0.004)
        return xy_t * sc + sh + noise

    def _build_epoch_batches() -> list[list[dict[str, Any]]]:
        """Rotating ~140k-clip epoch: 55% within-video + 30% hard length-bucketed + 15% isolated (~3 min/epoch!)."""
        target_batches = max(120, clips_per_epoch // batch_size)
        n_vid_b = int(round(target_batches * 0.55))
        n_len_b = int(round(target_batches * 0.30))
        n_iso_b = max(12, target_batches - n_vid_b - n_len_b)

        batches: list[list[dict[str, Any]]] = []
        # 1. Within-video grouped batches (55% -> kills signer/framing shortcuts)
        vids_shuf = list(tr_vids)
        rng.shuffle(vids_shuf)
        cur: list[dict[str, Any]] = []
        for vid in vids_shuf:
            clist = list(tr_by_vid[vid])
            rng.shuffle(clist)
            for s in range(0, len(clist), 6):
                cur.extend(clist[s : s + 6])
                if len(cur) >= batch_size:
                    batches.append(cur[:batch_size])
                    cur = cur[batch_size:]
                    if len(batches) >= n_vid_b:
                        break
            if len(batches) >= n_vid_b:
                break

        # 2. Length-bucketed HARD batches (30% -> sharpens length-matched discrimination!)
        sub_len = rng.sample(tr_pool, min(len(tr_pool), n_len_b * batch_size))
        sub_len.sort(key=lambda c: len(c["xy"]) + rng.randint(-3, 3))
        for s in range(0, len(sub_len) - batch_size + 1, batch_size):
            batches.append(sub_len[s : s + batch_size])

        # 3. Disjoint isolated lexical batches (15% -> sharpens handshape/word-level MaxSim!)
        iso_shuf = list(iso_items)
        rng.shuffle(iso_shuf)
        ptr = 0
        for _ in range(n_iso_b):
            b_iso: list[dict[str, Any]] = []
            seen_g: set[str] = set()
            while len(b_iso) < batch_size and ptr < len(iso_shuf):
                it = iso_shuf[ptr]
                ptr += 1
                if it["english"] not in seen_g:
                    seen_g.add(it["english"])
                    b_iso.append(it)
            if len(b_iso) >= batch_size // 2:
                batches.append(b_iso)
        rng.shuffle(batches)
        return batches

    dev_texts = [c["english"] for c in dev_cont]
    dev_xys = [c["xy"] for c in dev_cont]
    dev_lens = [len(x) for x in dev_xys]
    dev_vids = [c["vid"] for c in dev_cont]
    dev_len_idx = list(np.argsort(dev_lens).astype(int))
    dev_rand_idx = list(range(len(dev_cont)))
    random.Random(seed).shuffle(dev_rand_idx)

    best_score = -1.0
    best_state = None
    out_dir = Path("/vol") / repo_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        batches = _build_epoch_batches()
        loss_sum = 0.0
        n_ok = 0

        for b_items in batches:
            b = len(b_items)
            arr = np.zeros((b, max_frames, 123, 2), dtype=np.float32)
            msk = np.zeros((b, max_frames), dtype=np.bool_)
            texts = []
            for i, it in enumerate(b_items):
                xy = it["xy"]
                tl = min(len(xy), max_frames)
                arr[i, :tl] = xy[:tl]
                if tl < max_frames:
                    arr[i, tl:] = xy[tl - 1 : tl]
                msk[i, :tl] = True
                texts.append(it["english"])

            enc = tokenizer(texts, padding=True, truncation=True, max_length=max_text_len, return_tensors="pt")
            xy_t = _gpu_augment(torch.from_numpy(arr).to(device))
            msk_t = torch.from_numpy(msk).to(device)
            ids_t = enc["input_ids"].to(device)
            am_t = enc["attention_mask"].to(device)
            # Immutable exact-string duplicate mask (zero possibility of embedding-collapse shortcut!)
            norm_txts = [_norm_en(t) for t in texts]
            dup_np = np.zeros((b, b), dtype=np.bool_)
            for ii in range(b):
                ni = norm_txts[ii]
                for jj in range(ii + 1, b):
                    if ni == norm_txts[jj]:
                        dup_np[ii, jj] = True
                        dup_np[jj, ii] = True
            dup_t = torch.from_numpy(dup_np).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.contrastive_loss(xy_t, msk_t, ids_t, am_t, dup_mask=dup_t)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gnorm):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            sched.step()

            # EMA update
            with torch.no_grad():
                for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                    p_e.data.mul_(ema_decay).add_(p_m.data, alpha=1.0 - ema_decay)

            loss_sum += float(loss.detach().cpu())
            n_ok += 1

        ep_dt = time.time() - ep_t0

        if ep == 1 or ep % 2 == 0 or ep == epochs:
            ev_m = ema_model if ep >= 4 else model
            embs = encode_corpus(ev_m, tokenizer, dev_texts, dev_xys, max_frames=max_frames, max_text_len=max_text_len, batch_size=128)
            r_len = eval_batched_retrieval(ev_m, embs, dev_len_idx, batch_size=32)
            r_rnd = eval_batched_retrieval(ev_m, embs, dev_rand_idx, batch_size=32)
            r_vid = eval_within_video_retrieval(ev_m, embs, dev_vids, clip_lengths=dev_lens, length_matched=True, group_size=8, seed=seed)
            score = 0.60 * r_len["r1"] + 0.40 * r_vid["r1"]
            print(
                f"[matcher_v4:{role}] Ep {ep:02d}/{epochs} ({ep_dt:.1f}s) | loss={loss_sum/max(n_ok,1):.3f} | "
                f"dev_len32 R@1={r_len['r1']:.2%} R@5={r_len['r5']:.2%} | rand32={r_rnd['r1']:.2%} | "
                f"within_vid_k8={r_vid['r1']:.2%}",
                flush=True,
            )
            if ep == 2 and r_len["r1"] < 0.12:
                raise RuntimeError(f"Fast collapse guard triggered at Ep 2: dev_len32 R@1={r_len['r1']:.4f}")
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in ev_m.state_dict().items()}
        else:
            print(f"[matcher_v4:{role}] Ep {ep:02d}/{epochs} ({ep_dt:.1f}s) | loss={loss_sum/max(n_ok,1):.3f}", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # 3. Evaluate on ALL 4 completely untouched cross-corpus held-out benchmarks + anti-cheat suite!
    def _eval_bench(clips: list[dict[str, Any]], name: str, run_cheats: bool = False) -> dict[str, Any]:
        texts = [c["english"] for c in clips]
        xys = [c["xy"] for c in clips]
        lens = [len(x) for x in xys]
        vids_b = [str(c.get("vid") or c.get("video_id") or c.get("clip_id")) for c in clips]
        l_idx = list(np.argsort(lens).astype(int))
        r_idx = list(range(len(clips)))
        random.Random(seed).shuffle(r_idx)
        embs = encode_corpus(model, tokenizer, texts, xys, max_frames=max_frames, max_text_len=max_text_len, batch_size=128)
        out_b: dict[str, Any] = {
            "n_clips": len(clips),
            "len_matched_32": eval_batched_retrieval(model, embs, l_idx, batch_size=32),
            "random_32": eval_batched_retrieval(model, embs, r_idx, batch_size=32),
            "within_video_k8": eval_within_video_retrieval(model, embs, vids_b, clip_lengths=lens, length_matched=True, group_size=8, seed=seed),
        }
        if run_cheats:
            # Cheat 1: Wrong-sentence shuffled motions
            shuf_xys = list(xys)
            random.Random(seed + 99).shuffle(shuf_xys)
            e_wrong = encode_corpus(model, tokenizer, texts, shuf_xys, max_frames=max_frames, max_text_len=max_text_len, batch_size=128)
            out_b["cheat_wrong_sentence_len32"] = eval_batched_retrieval(model, e_wrong, l_idx, batch_size=32)["r1"]
            # Cheat 2: Constant-pose same-duration clips
            const_xys = [np.repeat(x[len(x) // 2 : len(x) // 2 + 1], len(x), axis=0) for x in xys]
            e_const = encode_corpus(model, tokenizer, texts, const_xys, max_frames=max_frames, max_text_len=max_text_len, batch_size=128)
            out_b["cheat_constant_pose_len32"] = eval_batched_retrieval(model, e_const, l_idx, batch_size=32)["r1"]
        return out_b

    benchmarks = {
        "how2sign_val_v2": _eval_bench(h2s_val, "how2sign_val_v2", run_cheats=True),
        "openasl_val": _eval_bench(openasl_val, "openasl_val", run_cheats=True),
        "openasl_test_unseen": _eval_bench(openasl_test_unseen, "openasl_test_unseen", run_cheats=False),
        "youtube_asl_val": _eval_bench(yt_val, "youtube_asl_val", run_cheats=False),
    }

    report = {
        "role": role,
        "version": "matcher_v4",
        "motion_arch": motion_arch,
        "text_model_name": text_model_name,
        "feature_version": "v4",
        "fixed_len": 128,
        "hidden_dim": 512,
        "corpus_counts": corpus_counts,
        "benchmarks": benchmarks,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    save_matcher_checkpoint(model, tokenizer, out_dir, extra_meta=report)
    (out_dir / "matcher_v4_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    vol.commit()

    if push_to_hub:
        api = HfApi(token=tok_hf)
        if hasattr(api, "update_repo_settings"):
            api.update_repo_settings(repo_id=DATA_REPO, repo_type="dataset", private=False)
        h2s_r1 = benchmarks["how2sign_val_v2"]["len_matched_32"]["r1"]
        oa_r1 = benchmarks["openasl_test_unseen"]["len_matched_32"]["r1"]
        api.upload_folder(
            folder_path=str(out_dir),
            path_in_repo=repo_subdir,
            repo_id=DATA_REPO,
            repo_type="dataset",
            commit_message=f"Upload Matcher v4 {role} ({motion_arch} + {text_model_name}, H2S={h2s_r1:.3f}, OA_unseen={oa_r1:.3f})",
        )
        print(f"[matcher_v4:{role}] Uploaded to PUBLIC {DATA_REPO}/{repo_subdir}", flush=True)

    print(f"\n=== MATCHER V4 ({role.upper()}) REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main(role: str = "rl_reward", epochs: int = 18) -> None:
    res = train_and_verify_matcher_v4.remote(role=role, epochs=epochs)
    print(json.dumps(res, indent=2), flush=True)
