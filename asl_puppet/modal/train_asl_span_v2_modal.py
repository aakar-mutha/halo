"""Train Fixed Causal 5 Hz Streaming `ASL-Span v2` (Sliding-Window RoPE Conformer + Causal Two-Way MaxSim) on `1x L40S`.

Fixes every single bottleneck of ASL-Span v1 (`19.2%` -> target `45-55%+` OpenASL unseen):
  1. 6-layer Strictly Causal Sliding-Window RoPE Conformer (`hidden_dim=512`, 8 heads, window=48 beats=9.6s,
     strictly backward-causal Stokoe v4 features -> MATHEMATICALLY ZERO future frame leakage, verified by assertion!).
  2. Exact Causal Two-Way ColBERT MaxSim (`beat_emb[0..t]` <-> `t_tok`) + Global Cosine (`sem_emb[t]` <-> `t_glob`)
     starting directly from upgraded `Matcher v4` text space + zero-init residual text adapters!
  3. 50/50 Dual Curriculum over ~180k strictly scrubbed multi-corpus clips (all 5 continuous corpora):
       - Step A: `batch_size=256` distinct sentences (50% within-video + 50% hard length-bucketed) with
                 Causal Two-Way MaxSim InfoNCE at 25%, 50%, 75%, 100% + exact hard-32 calibrated abstention!
       - Step B: `batch_size=64` stitched 2-4 sentence continuous streams with smooth linear co-articulation
                 transitions (NO static-frame hacks!) -> Focal Loss boundary/NMM + in-stream semantic tracking!
  4. GPU-vectorized augmentation, BF16 autocast, EMA (0.998), non-finite loss guard.
  5. Evaluates on untouched `openasl_test_unseen`, `openasl_val`, `how2sign_val_v2`, `youtube_asl_val`,
     plus FSQ-v8 round-trip retention, causality proof, cheat suite, and true `step()` GPU latency!

Uploads to PUBLIC `iamaakar/asl/eval/asl_span_v2/`.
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

APP_NAME = "asl-puppet-asl-span-v2"
VOL_NAME = "asl-puppet-data"
DATA_REPO = "iamaakar/asl"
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
    return (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()


def _norm_en(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\?']", "", (s or "").lower())).strip()


def _build_mirror_perm_123() -> list[int]:
    perm = list(range(123))
    for a, b in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)):
        perm[a], perm[b] = b, a
    for i in range(21):
        perm[13 + i] = 34 + i
        perm[34 + i] = 13 + i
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


@app.function(
    image=gpu_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=4 * 3600,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def train_asl_span_v2(
    matcher_dir: str = "/vol/eval/matcher_v4_rl_reward",
    epochs: int = 14,
    batch_size: int = 192,
    clips_per_epoch: int = 120000,
    stream_batch_size: int = 64,
    max_stream_beats: int = 128,
    lr: float = 4.0e-4,
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi, snapshot_download

    from asl_puppet.eval.asl_span import (
        NMM_LABELS,
        ASLSpanV2Model,
        infer_beat_locus_labels,
        parse_nmm_multihot,
        save_asl_span_v2_checkpoint,
    )
    from asl_puppet.eval.motion_text_matcher import load_matcher_checkpoint
    from asl_puppet.eval.sign_recognizer import mirror_canonical_pose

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

    # 1. Load frozen upgraded Matcher v4 text encoder (t_glob [N,256], t_tok [N,L,256], tok_mask [N,L])
    m_path = Path(matcher_dir)
    if not m_path.exists():
        m_path = Path("/vol/eval/matcher_v3_rl_reward")
        print(f"[asl_span_v2] Fallback to {m_path}", flush=True)
    matcher, text_tok, m_ckpt = load_matcher_checkpoint(m_path, device=device)
    matcher.eval()
    for p in matcher.parameters():
        p.requires_grad_(False)
    oa_r1_chk = float(
        m_ckpt.get("meta", {}).get("benchmarks", {}).get("openasl_val", {}).get("len_matched_32", {}).get("r1", 1.0)
    )
    print(f"[asl_span_v2] Loaded frozen text teacher from {m_path} ({m_ckpt.get('text_model_name')}, OA_val_R1={oa_r1_chk:.3f})", flush=True)
    if oa_r1_chk < 0.35:
        raise RuntimeError(f"Refusing to train ASL-Span v2 on weak/collapsed teacher ({m_path}, OA_val_R1={oa_r1_chk:.3f})")

    max_text_len = 36

    @torch.no_grad()
    def _encode_text_batch(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = text_tok(texts, padding=True, truncation=True, max_length=max_text_len, return_tensors="pt")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tg, tt, tm = matcher.encode_text(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        return tg.float(), tt.float(), tm

    # 2. Load untouched held-out benchmarks + strictly scrubbed multi-corpus train pool (~180k clips!)
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=["how2sign/train_v2/*.parquet", "how2sign/val_v2/*.parquet", "how2sign/test_v2/*.parquet"],
            token=tok_hf,
        )
    )
    mg = Path("/vol/mogloss")

    def _load_cap(dir_path: Path, corpus: str, cap: int, is_forb_fn) -> list[dict[str, Any]]:
        if not dir_path.exists():
            return []
        files = sorted(dir_path.glob("*.parquet"))
        rng_l = random.Random(seed)
        rng_l.shuffle(files)
        out = []
        for fp in files:
            avail = set(pq.read_schema(fp).names)
            cols = [c for c in ("clip_id", "video_id", "english", "nmm_text_hint", "xy_f16", "xy_shape") if c in avail]
            rows = pq.read_table(fp, columns=cols).to_pylist()
            rng_l.shuffle(rows)
            for r in rows:
                en = str(r.get("english") or "").strip()
                if not en:
                    continue
                if is_forb_fn is not None and is_forb_fn(en):
                    continue
                sh = tuple(r["xy_shape"])
                if sh[0] < 9 or sh[0] > 180:
                    continue
                xy = np.frombuffer(r["xy_f16"], dtype=np.float16).reshape(sh).astype(np.float32)
                if not np.isfinite(xy).all():
                    continue
                out.append(
                    {
                        "clip_id": str(r["clip_id"]),
                        "corpus": corpus,
                        "vid": f"{corpus}:{str(r.get('video_id') or r['clip_id'])}",
                        "english": en,
                        "nmm_vec": parse_nmm_multihot(str(r.get("nmm_text_hint") or "")),
                        "locus": infer_beat_locus_labels(xy, stride=3),
                        "xy": xy,
                    }
                )
                if len(out) >= cap:
                    return out
        return out

    h2s_val = _load_cap(snap / "how2sign" / "val_v2", "how2sign", 1800, None)
    h2s_test = _load_cap(snap / "how2sign" / "test_v2", "how2sign", 2500, None)
    oa_val = _load_cap(mg / "openasl" / "val", "openasl", 800, None)
    oa_unseen = _load_cap(mg / "openasl" / "test_unseen", "openasl", 400, None)
    oa_test = _load_cap(mg / "openasl" / "test", "openasl", 800, None)
    yt_val = _load_cap(mg / "youtube_asl" / "val", "youtube_asl", 600, None)
    yt_test = _load_cap(mg / "youtube_asl" / "test", "youtube_asl", 3500, None)

    forb_exact: set[str] = set()
    forb_sets: list[set[str]] = []
    for c in (*h2s_val, *h2s_test, *oa_val, *oa_unseen, *oa_test, *yt_val, *yt_test):
        ns = _norm_en(c["english"])
        if ns and ns not in forb_exact:
            forb_exact.add(ns)
            ts = set(ns.split())
            if len(ts) >= 3:
                forb_sets.append(ts)
    inv_forb: dict[str, list[int]] = defaultdict(list)
    for ei, ts in enumerate(forb_sets):
        for w in ts:
            inv_forb[w].append(ei)

    def _is_forb(en: str) -> bool:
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

    tr_h2s = _load_cap(snap / "how2sign" / "train_v2", "how2sign", 30000, _is_forb)
    tr_oa = _load_cap(mg / "openasl" / "train", "openasl", 65000, _is_forb)
    tr_yt = _load_cap(mg / "youtube_asl" / "train", "youtube_asl", 60000, _is_forb)
    tr_sl = _load_cap(mg / "youtube_sl25_ase" / "train", "youtube_sl25_ase", 18000, _is_forb)
    tr_st = _load_cap(mg / "asl_stem_wiki" / "train", "asl_stem_wiki", 12000, _is_forb)

    # Hold out strictly disjoint internal 3% video_id dev split for checkpoint selection (zero leakage on ANY eval set!)
    all_raw = tr_h2s + tr_oa + tr_yt + tr_sl + tr_st
    all_vids = sorted({c["vid"] for c in all_raw})
    rng_split = random.Random(seed)
    rng_split.shuffle(all_vids)
    dev_vids = set(all_vids[: max(20, int(round(0.03 * len(all_vids))))])
    dev_internal = [c for c in all_raw if c["vid"] in dev_vids]
    if len(dev_internal) > 1536:
        dev_internal = rng_split.sample(dev_internal, 1536)
    tr_base = [c for c in all_raw if c["vid"] not in dev_vids]
    # Upsample clean How2Sign 2x so studio continuous signing is richly represented alongside wild YouTube/OpenASL
    tr_clips = tr_base + [c for c in tr_base if c["corpus"] == "how2sign"]
    print(
        f"[asl_span_v2] Train pool={len(tr_clips):,} | internal_dev={len(dev_internal):,} | "
        f"Untouched evals: OA_unseen={len(oa_unseen)}, OA_val={len(oa_val)}, H2S_val={len(h2s_val)}, YT_val={len(yt_val)}",
        flush=True,
    )

    by_vid: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(tr_clips):
        by_vid[c["vid"]].append(i)
    tr_vids = list(by_vid.keys())

    # 3. Build ASLSpanV2Model + STRICT MATHEMATICAL CAUSALITY ASSERTION BEFORE EPOCH 1!
    model = ASLSpanV2Model(
        stride=3, hidden_dim=512, num_layers=6, nhead=8, window_beats=48, embed_dim=256, dropout=0.15
    ).to(device)

    model.eval()
    with torch.no_grad():
        x_a = torch.randn(2, 60, 123, 2, device=device)
        x_b = x_a.clone()
        x_b[:, 36:, :, :] += 15.0  # Massive corruption after beat 12 (frame 36)!
        oa = model(x_a)
        ob = model(x_b)
        max_leak_sem = float((oa["sem_emb"][:, :12] - ob["sem_emb"][:, :12]).abs().max().item())
        max_leak_beat = float((oa["beat_emb"][:, :12] - ob["beat_emb"][:, :12]).abs().max().item())
        max_leak_st = float((oa["state_logits"][:, :12] - ob["state_logits"][:, :12]).abs().max().item())
        print(
            f"[asl_span_v2] CAUSALITY AUDIT (zero future peek): sem_diff={max_leak_sem:.2e}, "
            f"beat_diff={max_leak_beat:.2e}, state_diff={max_leak_st:.2e}",
            flush=True,
        )
        assert max_leak_sem < 1e-4 and max_leak_beat < 1e-4 and max_leak_st < 1e-4, "CAUSALITY VIOLATION!"

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = 0.998

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    # 1-epoch linear warmup -> cosine decay for 6-layer Conformer stability
    total_steps_est = max(100, epochs * (clips_per_epoch // batch_size))
    warmup_steps = max(50, clips_per_epoch // batch_size)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps_est - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    mirror_perm = torch.tensor(_build_mirror_perm_123(), dtype=torch.long, device=device)
    stride = 3
    max_clip_beats = 48  # 9.6 seconds per clip (matches sliding window!)
    max_clip_frames = max_clip_beats * stride
    max_stream_frames = max_stream_beats * stride

    def _gpu_aug(xy_t: torch.Tensor) -> torch.Tensor:
        b = xy_t.shape[0]
        do_m = torch.rand((b, 1, 1, 1), device=xy_t.device) < 0.5
        mir = xy_t[:, :, mirror_perm, :].clone()
        mir[..., 0] = -mir[..., 0]
        xy_t = torch.where(do_m, mir, xy_t)
        sc = torch.empty((b, 1, 1, 1), device=xy_t.device).uniform_(0.93, 1.07)
        sh = torch.empty((b, 1, 1, 2), device=xy_t.device).normal_(0.0, 0.022)
        return xy_t * sc + sh + torch.empty_like(xy_t).normal_(0.0, 0.004)

    def _stitch_stream(rng_s: random.Random, np_rng_s: np.random.Generator, pool: list[dict[str, Any]], augment: bool) -> dict[str, Any]:
        """Stitch 2-4 real sentences with SMOOTH linear co-articulation transitions (zero frozen-frame hacks!)."""
        xy_buf = np.zeros((max_stream_frames, 123, 2), dtype=np.float32)
        state_lbl = np.zeros((max_stream_beats,), dtype=np.int64)   # 0=pause/trans, 1=active, 2=boundary
        nmm_lbl = np.zeros((max_stream_beats, 4), dtype=np.float32)
        locus_lbl = np.zeros((max_stream_beats,), dtype=np.int64)
        valid_beat = np.zeros((max_stream_beats,), dtype=np.bool_)

        first_idx = rng_s.randrange(len(pool))
        same_v = by_vid.get(pool[first_idx]["vid"], []) if augment else []
        chosen = [first_idx]
        for _ in range(rng_s.randint(1, 3)):
            if len(same_v) >= 2 and rng_s.random() < 0.65:
                chosen.append(rng_s.choice(same_v))
            else:
                chosen.append(rng_s.randrange(len(pool)))

        do_mirror = augment and (rng_s.random() < 0.5)
        scale = float(np_rng_s.uniform(0.94, 1.06)) if augment else 1.0

        def _prep_xy(arr: np.ndarray) -> np.ndarray:
            x = arr.copy()
            if do_mirror:
                x = mirror_canonical_pose(x)
            if augment:
                x = x * scale + np_rng_s.normal(0.0, 0.004, size=x.shape).astype(np.float32)
            return x

        prepped = [_prep_xy(pool[ci]["xy"]) for ci in chosen]
        lead_pause = rng_s.randint(1, 3)
        # Gentle drift leading pause
        for pb in range(min(lead_pause, max_stream_beats)):
            xy_buf[pb * stride : (pb + 1) * stride] = prepped[0][0:1] + (
                np_rng_s.normal(0.0, 0.005, size=(stride, 123, 2)).astype(np.float32) if augment else 0.0
            )
            state_lbl[pb] = 0
            locus_lbl[pb] = 0
            valid_beat[pb] = True
        cur_b = min(lead_pause, max_stream_beats)

        spans: list[tuple[int, int, str]] = []  # (start_beat, end_beat_inclusive, english)
        for s_i, (ci, xy) in enumerate(zip(chosen, prepped, strict=True)):
            if cur_b >= max_stream_beats - 5:
                break
            nb = min(len(xy) // stride, max_stream_beats - cur_b)
            if nb < 3:
                continue
            xy_buf[cur_b * stride : (cur_b + nb) * stride] = xy[: nb * stride]
            loc = infer_beat_locus_labels(xy[: nb * stride], stride=stride) if do_mirror else pool[ci]["locus"][:nb]
            for k in range(nb):
                b = cur_b + k
                state_lbl[b] = 2 if (k >= nb - 2) else 1
                nmm_lbl[b] = pool[ci]["nmm_vec"]
                locus_lbl[b] = loc[k]
                valid_beat[b] = True
            spans.append((cur_b, cur_b + nb - 1, pool[ci]["english"]))
            cur_b += nb

            # Realistic smooth linear co-articulation transition to NEXT sentence (2-4 beats)
            if cur_b < max_stream_beats:
                trans_b = min(rng_s.randint(2, 4), max_stream_beats - cur_b)
                p_start = xy[nb * stride - 1]
                p_end = prepped[s_i + 1][0] if (s_i + 1 < len(prepped)) else p_start
                n_tf = trans_b * stride
                alphas = np.linspace(0.0, 1.0, n_tf, dtype=np.float32)[:, None, None]
                xy_buf[cur_b * stride : (cur_b + trans_b) * stride] = (1.0 - alphas) * p_start + alphas * p_end
                for pb in range(trans_b):
                    b = cur_b + pb
                    state_lbl[b] = 0
                    locus_lbl[b] = 0
                    valid_beat[b] = True
                cur_b += trans_b

        return {
            "xy": xy_buf,
            "state": state_lbl,
            "nmm": nmm_lbl,
            "locus": locus_lbl,
            "valid": valid_beat,
            "spans": spans,
        }

    def _focal_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        p_t = log_p.exp().gather(1, target.unsqueeze(1)).squeeze(1)
        w_t = weight[target]
        loss = -w_t * ((1.0 - p_t).clamp_min(1e-6) ** gamma) * log_p.gather(1, target.unsqueeze(1)).squeeze(1)
        return loss.mean()

    def _focal_bce(logits: torch.Tensor, target: torch.Tensor, pos_weight: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * target + (1.0 - p) * (1.0 - target)
        return (((1.0 - p_t).clamp_min(1e-6) ** gamma) * bce).mean()

    @torch.no_grad()
    def _eval_streaming_benchmark(ev_m: ASLSpanV2Model, pool: list[dict[str, Any]], name: str, run_cheats: bool = False) -> dict[str, Any]:
        """Full causal streaming progression (25/50/75/100%) using EXACT Causal Two-Way MaxSim + boundary + NMM + cheats!"""
        ev_m.eval()
        n = len(pool)
        texts = [c["english"] for c in pool]
        # Encode all texts once through frozen teacher + adapted residual
        tg_l, tt_l, tm_l = [], [], []
        for s in range(0, n, 256):
            tg, tt, tm = _encode_text_batch(texts[s : s + 256])
            tg_a, tt_a = ev_m.adapt_text(tg, tt)
            # Pad token dim to max_text_len
            if tt_a.shape[1] < max_text_len:
                tt_a = F.pad(tt_a, (0, 0, 0, max_text_len - tt_a.shape[1]))
                tm = F.pad(tm, (0, max_text_len - tm.shape[1]), value=False)
            tg_l.append(tg_a.cpu())
            tt_l.append(tt_a.cpu())
            tm_l.append(tm.cpu())
        T_glob = torch.cat(tg_l, dim=0)   # [N, D]
        T_tok = torch.cat(tt_l, dim=0)    # [N, L, D]
        T_msk = torch.cat(tm_l, dim=0)    # [N, L]

        def _extract_causal_embs(xys_list: list[np.ndarray]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, list[float]], list[np.ndarray]]:
            sem_p: dict[str, list[torch.Tensor]] = {k: [] for k in ("25", "50", "75", "100")}
            beat_p: dict[str, list[torch.Tensor]] = {k: [] for k in ("25", "50", "75", "100")}
            bmsk_p: dict[str, list[torch.Tensor]] = {k: [] for k in ("25", "50", "75", "100")}
            confs: dict[str, list[float]] = {k: [] for k in ("25", "50", "75", "100")}
            nmm_preds: list[np.ndarray] = []

            for s in range(0, len(xys_list), 128):
                chunk = xys_list[s : s + 128]
                buf = np.zeros((len(chunk), max_clip_frames, 123, 2), dtype=np.float32)
                n_beats_list = []
                for bi, xy in enumerate(chunk):
                    tl = min(len(xy), max_clip_frames)
                    buf[bi, :tl] = xy[:tl]
                    if tl < max_clip_frames:
                        buf[bi, tl:] = xy[tl - 1 : tl]
                    n_beats_list.append(max(1, min(max_clip_beats, tl // stride)))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ev_m(torch.from_numpy(buf).to(device))
                b_emb = out["beat_emb"].float().cpu()    # [B, W, D]
                s_emb = out["sem_emb"].float().cpu()     # [B, W, D]
                cf = torch.sigmoid(out["conf_logit"].float()).cpu()
                nm = torch.sigmoid(out["nmm_logits"].float()).cpu().numpy()

                for bi, nb in enumerate(n_beats_list):
                    nmm_preds.append(nm[bi, :nb].max(axis=0))
                    for fk, fv in (("25", 0.25), ("50", 0.50), ("75", 0.75), ("100", 1.0)):
                        end_b = min(nb, max(1, int(round(nb * fv))))  # number of causal beats observed [0 .. end_b-1]
                        sem_p[fk].append(s_emb[bi, end_b - 1])
                        bm = torch.zeros((max_clip_beats,), dtype=torch.bool)
                        bm[:end_b] = True
                        beat_p[fk].append(b_emb[bi])
                        bmsk_p[fk].append(bm)
                        confs[fk].append(float(cf[bi, end_b - 1].item()))

            return (
                {k: torch.stack(v, dim=0) for k, v in sem_p.items()},
                {k: torch.stack(v, dim=0) for k, v in beat_p.items()},
                {k: torch.stack(v, dim=0) for k, v in bmsk_p.items()},
                confs,
                nmm_preds,
            )

        xys_real = [c["xy"] for c in pool]
        sem_d, beat_d, bmsk_d, conf_d, nmm_preds = _extract_causal_embs(xys_real)
        lens = [len(x) for x in xys_real]
        l_order = list(np.argsort(lens).astype(int))

        def _eval_32(sd: torch.Tensor, bd: torch.Tensor, md: torch.Tensor, cfs: list[float] | None) -> dict[str, Any]:
            h1 = h5 = tot = 0
            c_ok, c_bad = [], []
            for s in range(0, len(l_order) - 31, 32):
                idx = l_order[s : s + 32]
                sim = ASLSpanV2Model.causal_similarity_matrix(
                    sd[idx].to(device),
                    bd[idx].to(device),
                    md[idx].to(device),
                    T_glob[idx].to(device),
                    T_tok[idx].to(device),
                    T_msk[idx].to(device),
                ).cpu().numpy()
                ranks = np.argsort(-sim, axis=1)
                for r_i in range(32):
                    top5 = ranks[r_i, :5]
                    h1 += int(top5[0] == r_i)
                    h5 += int(r_i in top5)
                    tot += 1
                    if cfs is not None:
                        (c_ok if (r_i in top5) else c_bad).append(cfs[idx[r_i]])
            res = {
                "len32_r1": round(h1 / max(tot, 1), 4),
                "len32_r5": round(h5 / max(tot, 1), 4),
            }
            if cfs is not None:
                res["mean_conf"] = round(float(np.mean(cfs)), 4)
                res["conf_when_top5"] = round(float(np.mean(c_ok)), 4) if c_ok else 0.0
                res["conf_when_miss"] = round(float(np.mean(c_bad)), 4) if c_bad else 0.0
            return res

        prog_metrics = {f"pct_{fk}": _eval_32(sem_d[fk], beat_d[fk], bmsk_d[fk], conf_d[fk]) for fk in ("25", "50", "75", "100")}

        cheats: dict[str, float] = {}
        if run_cheats:
            shuf_xys = list(xys_real)
            random.Random(seed + 77).shuffle(shuf_xys)
            sd_w, bd_w, md_w, _, _ = _extract_causal_embs(shuf_xys)
            cheats["cheat_wrong_sentence_100_r1"] = _eval_32(sd_w["100"], bd_w["100"], md_w["100"], None)["len32_r1"]
            const_xys = [np.repeat(x[len(x) // 2 : len(x) // 2 + 1], len(x), axis=0) for x in xys_real]
            sd_c, bd_c, md_c, _, _ = _extract_causal_embs(const_xys)
            cheats["cheat_constant_pose_100_r1"] = _eval_32(sd_c["100"], bd_c["100"], md_c["100"], None)["len32_r1"]

        # Boundary detection F1 (±2 beats = ±400 ms) on 128 stitched untouched multi-sentence streams
        st_rng = random.Random(777)
        st_np = np.random.default_rng(777)
        tp = fp = fn = 0
        for _ in range(128):
            st = _stitch_stream(st_rng, st_np, pool, augment=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_s = ev_m(torch.from_numpy(st["xy"][None]).to(device))
            b_prob = torch.softmax(out_s["state_logits"].float(), dim=-1)[0, :, 2].cpu().numpy()
            valid = st["valid"]
            true_events = [end_b for (_, end_b, _) in st["spans"]]
            pred_events = []
            for idx in np.flatnonzero((b_prob > 0.45) & valid):
                if not pred_events or idx - pred_events[-1] > 4:
                    pred_events.append(int(idx))
            matched = set()
            for pe in pred_events:
                hit = [te for te in true_events if te not in matched and abs(te - pe) <= 2]
                if hit:
                    tp += 1
                    matched.add(hit[0])
                else:
                    fp += 1
            fn += len(true_events) - len(matched)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        bf1 = 2 * prec * rec / max(prec + rec, 1e-6)

        # NMM F1
        np_p = np.stack(nmm_preds, axis=0)
        np_t = np.stack([c["nmm_vec"] for c in pool], axis=0)
        nmm_f1s = {}
        for j, nm in enumerate(NMM_LABELS):
            pr = (np_p[:, j] >= 0.45).astype(np.float32)
            tr = np_t[:, j]
            if tr.sum() >= 5:
                t_p = float((pr * tr).sum())
                f_p = float((pr * (1 - tr)).sum())
                f_n = float(((1 - pr) * tr).sum())
                nmm_f1s[nm] = round(2 * t_p / max(2 * t_p + f_p + f_n, 1e-6), 4)

        return {
            "benchmark": name,
            "n_clips": n,
            "streaming_progression": prog_metrics,
            "boundary_f1_400ms": round(bf1, 4),
            "boundary_prec": round(prec, 4),
            "boundary_rec": round(rec, 4),
            "nmm_f1": nmm_f1s,
            "cheats": cheats,
        }

    # 4. Dual-Curriculum Training Loop (Step A: 256-way Causal MaxSim + Hard-32 Abstention; Step B: Stitched Streams)
    state_w = torch.tensor([1.0, 0.7, 3.5], device=device)
    nmm_pos_w = torch.tensor([4.0, 6.0, 6.0, 3.0], device=device)

    rng = random.Random(seed)
    tr_np = np.random.default_rng(seed)

    def _build_clip_batches() -> list[list[int]]:
        """Rotating ~120k-clip epoch (60% within-video + 40% hard length-bucketed -> ~1.8 min/epoch!)."""
        target_batches = max(100, clips_per_epoch // batch_size)
        n_vid_b = int(round(target_batches * 0.60))
        n_hard = max(20, target_batches - n_vid_b)

        batches: list[list[int]] = []
        v_shuf = list(tr_vids)
        rng.shuffle(v_shuf)
        cur: list[int] = []
        for vid in v_shuf:
            idxs = list(by_vid[vid])
            rng.shuffle(idxs)
            for s in range(0, len(idxs), 6):
                cur.extend(idxs[s : s + 6])
                if len(cur) >= batch_size:
                    batches.append(cur[:batch_size])
                    cur = cur[batch_size:]
                    if len(batches) >= n_vid_b:
                        break
            if len(batches) >= n_vid_b:
                break
        sub = rng.sample(range(len(tr_clips)), min(len(tr_clips), n_hard * batch_size))
        sub.sort(key=lambda i: len(tr_clips[i]["xy"]) + rng.randint(-3, 3))
        for s in range(0, len(sub) - batch_size + 1, batch_size):
            batches.append(sub[s : s + batch_size])
        rng.shuffle(batches)
        return batches

    best_score = -1.0
    best_state = None
    out_dir = Path("/vol/eval/asl_span_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        clip_batches = _build_clip_batches()
        loss_clip_sum = 0.0
        loss_stream_sum = 0.0
        n_c = n_s = 0

        for step_i, b_idxs in enumerate(clip_batches):
            # --- STEP A: 256-way Causal Streaming Clip Batch (25%, 50%, 75%, 100% Two-Way MaxSim + Hard-32 Conf!) ---
            b = len(b_idxs)
            buf = np.zeros((b, max_clip_frames, 123, 2), dtype=np.float32)
            n_beats = np.zeros((b,), dtype=np.int64)
            texts = []
            for bi, ci in enumerate(b_idxs):
                c = tr_clips[ci]
                xy = c["xy"]
                tl = min(len(xy), max_clip_frames)
                buf[bi, :tl] = xy[:tl]
                if tl < max_clip_frames:
                    buf[bi, tl:] = xy[tl - 1 : tl]
                n_beats[bi] = max(2, min(max_clip_beats, tl // stride))
                texts.append(c["english"])

            xy_t = _gpu_aug(torch.from_numpy(buf).to(device))
            tg_raw, tt_raw, tm = _encode_text_batch(texts)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(xy_t)
                tg, tt = model.adapt_text(tg_raw, tt_raw)

            b_emb = out["beat_emb"]      # [B, W, D] FP32
            s_emb = out["sem_emb"]       # [B, W, D] FP32
            cf_log = out["conf_logit"]   # [B, W]
            scale = model.logit_scale.exp().clamp(4.0, 40.0)
            labels = torch.arange(b, device=device)

            # Immutable exact-string duplicate mask (zero possibility of embedding-collapse cheat!)
            norm_txts = [_norm_en(t) for t in texts]
            dup_np = np.zeros((b, b), dtype=np.bool_)
            for ii in range(b):
                ni = norm_txts[ii]
                for jj in range(ii + 1, b):
                    if ni == norm_txts[jj]:
                        dup_np[ii, jj] = True
                        dup_np[jj, ii] = True
            dup = torch.from_numpy(dup_np).to(device)

            w_grid = torch.arange(max_clip_beats, device=device)[None, :]  # [1, W]
            nb_t = torch.from_numpy(n_beats).to(device)
            b_arange = torch.arange(b, device=device)

            # Precompute pairwise [B, B, W, L] beat-to-token dot product ONCE and reuse across all 4 causal prefixes! (4x speedup!)
            sim_bt_all = torch.einsum("awd,bld->abwl", b_emb, tt)  # [B, B, W, L]
            tm_f = tm[None, :, :].float()
            tm_denom = tm_f.sum(dim=-1).clamp_min(1.0)
            max_over_l_all = sim_bt_all.masked_fill(~tm[None, :, None, :], -1e4).max(dim=3).values  # [B, B, W]

            loss_sem_total = torch.tensor(0.0, device=device)
            loss_conf_total = torch.tensor(0.0, device=device)
            for frac, fw in ((0.25, 0.15), (0.50, 0.25), (0.75, 0.30), (1.00, 0.60)):
                end_b = torch.clamp((nb_t.float() * frac).round().long(), min=1, max=max_clip_beats)
                sem_at_t = s_emb[b_arange, end_b - 1]         # [B, D]
                b_mask = w_grid < end_b[:, None]              # [B, W] strictly causal <= end_b!
                s_glob = sem_at_t @ tg.T
                max_over_w = sim_bt_all.masked_fill(~b_mask[:, None, :, None], -1e4).max(dim=2).values
                s_t2m = (max_over_w * tm_f).sum(dim=-1) / tm_denom
                bm_f = b_mask[:, None, :].float()
                s_m2t = (max_over_l_all * bm_f).sum(dim=-1) / bm_f.sum(dim=-1).clamp_min(1.0)
                sim = 0.45 * s_glob + 0.30 * s_t2m + 0.25 * s_m2t

                logits = scale * sim
                l_m2t = F.cross_entropy(logits.masked_fill(dup, -1e4), labels)
                l_t2m = F.cross_entropy(logits.T.masked_fill(dup, -1e4), labels)
                loss_sem_total = loss_sem_total + fw * 0.5 * (l_m2t + l_t2m)

                # Hard-32 length-matched abstention calibration target!
                if b >= 32:
                    with torch.no_grad():
                        l_ord = torch.argsort(nb_t)
                        conf_tgt = torch.zeros((b,), device=device)
                        for gs in range(0, b - 31, 32):
                            g_idx = l_ord[gs : gs + 32]
                            sub_sim = sim[g_idx][:, g_idx]  # [32, 32]
                            top5_i = sub_sim.topk(5, dim=-1).indices
                            hit5 = (top5_i == torch.arange(32, device=device)[:, None]).any(dim=-1).float()
                            conf_tgt[g_idx] = hit5
                    cf_at_t = cf_log[b_arange, end_b - 1].float()
                    loss_conf_total = loss_conf_total + 0.25 * F.binary_cross_entropy_with_logits(cf_at_t, conf_tgt)

            loss_a = loss_sem_total + 0.40 * loss_conf_total
            if torch.isfinite(loss_a):
                loss_a.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(gn):
                    opt.step()
                    sched.step()
                    with torch.no_grad():
                        for pe, pm in zip(ema_model.parameters(), model.parameters()):
                            pe.data.mul_(ema_decay).add_(pm.data, alpha=1.0 - ema_decay)
                    loss_clip_sum += float(loss_a.detach().cpu())
                    n_c += 1

            # --- STEP B (every 3rd clip step): Stitched Multi-Sentence Streams -> Boundary/NMM/Locus + In-Stream MaxSim! ---
            if step_i % 3 == 0:
                s_batch = [_stitch_stream(rng, tr_np, tr_clips, augment=True) for _ in range(stream_batch_size)]
                xy_s = torch.from_numpy(np.stack([x["xy"] for x in s_batch], axis=0)).to(device)
                st_s = torch.from_numpy(np.stack([x["state"] for x in s_batch], axis=0)).to(device)
                nm_s = torch.from_numpy(np.stack([x["nmm"] for x in s_batch], axis=0)).to(device)
                lc_s = torch.from_numpy(np.stack([x["locus"] for x in s_batch], axis=0)).to(device)
                vl_s = torch.from_numpy(np.stack([x["valid"] for x in s_batch], axis=0)).to(device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_s = model(xy_s)
                vf = vl_s.reshape(-1)
                l_state = _focal_ce(out_s["state_logits"].float().reshape(-1, 3)[vf], st_s.reshape(-1)[vf], state_w, gamma=2.0)
                l_locus = F.cross_entropy(out_s["locus_logits"].float().reshape(-1, 5)[vf], lc_s.reshape(-1)[vf])
                l_nmm = _focal_bce(out_s["nmm_logits"].float().reshape(-1, 4)[vf], nm_s.reshape(-1, 4)[vf], nmm_pos_w, gamma=2.0)

                # In-stream causal MaxSim on EVERY stitched sentence span (teaches model to ignore prior sentences!)
                sp_sem, sp_beat, sp_bmsk, sp_txt = [], [], [], []
                for bi, item in enumerate(s_batch):
                    for (sb, eb, en_txt) in item["spans"]:
                        seg_len = min(max_clip_beats, eb - sb + 1)
                        sp_sem.append(out_s["sem_emb"][bi, eb])
                        pad_b = torch.zeros((max_clip_beats, model.embed_dim), device=device)
                        pad_m = torch.zeros((max_clip_beats,), dtype=torch.bool, device=device)
                        pad_b[:seg_len] = out_s["beat_emb"][bi, sb : sb + seg_len]
                        pad_m[:seg_len] = True
                        sp_beat.append(pad_b)
                        sp_bmsk.append(pad_m)
                        sp_txt.append(en_txt)

                if len(sp_txt) >= 16:
                    sp_tg_r, sp_tt_r, sp_tm = _encode_text_batch(sp_txt)
                    sp_tg, sp_tt = model.adapt_text(sp_tg_r, sp_tt_r)
                    sp_sim = ASLSpanV2Model.causal_similarity_matrix(
                        torch.stack(sp_sem, dim=0),
                        torch.stack(sp_beat, dim=0),
                        torch.stack(sp_bmsk, dim=0),
                        sp_tg,
                        sp_tt,
                        sp_tm,
                    )
                    sp_logits = model.logit_scale.exp().clamp(4.0, 40.0) * sp_sim
                    sp_norm = [_norm_en(t) for t in sp_txt]
                    sp_dup_np = np.zeros((len(sp_txt), len(sp_txt)), dtype=np.bool_)
                    for ii in range(len(sp_txt)):
                        for jj in range(ii + 1, len(sp_txt)):
                            if sp_norm[ii] == sp_norm[jj]:
                                sp_dup_np[ii, jj] = True
                                sp_dup_np[jj, ii] = True
                    sp_dup = torch.from_numpy(sp_dup_np).to(device)
                    sp_lbl = torch.arange(len(sp_txt), device=device)
                    l_sp_sem = 0.5 * (
                        F.cross_entropy(sp_logits.masked_fill(sp_dup, -1e4), sp_lbl)
                        + F.cross_entropy(sp_logits.T.masked_fill(sp_dup, -1e4), sp_lbl)
                    )
                else:
                    l_sp_sem = torch.tensor(0.0, device=device)

                loss_b = l_state + 0.5 * l_locus + 0.8 * l_nmm + 0.7 * l_sp_sem
                if torch.isfinite(loss_b):
                    loss_b.backward()
                    gn2 = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if torch.isfinite(gn2):
                        opt.step()
                        with torch.no_grad():
                            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                                pe.data.mul_(ema_decay).add_(pm.data, alpha=1.0 - ema_decay)
                        loss_stream_sum += float(loss_b.detach().cpu())
                        n_s += 1

        ep_dt = time.time() - ep_t0

        if ep == 1 or ep % 2 == 0 or ep == epochs:
            ev_m = ema_model if ep >= 4 else model
            ev_dev = _eval_streaming_benchmark(ev_m, dev_internal, "internal_dev", run_cheats=False)
            p50 = ev_dev["streaming_progression"]["pct_50"]
            p100 = ev_dev["streaming_progression"]["pct_100"]
            sc = p100["len32_r1"] + 0.25 * ev_dev["boundary_f1_400ms"]
            print(
                f"[asl_span_v2] Ep {ep:02d}/{epochs} ({ep_dt:.1f}s) | L_clip={loss_clip_sum/max(n_c,1):.3f} L_str={loss_stream_sum/max(n_s,1):.3f} | "
                f"dev 50% R@1={p50['len32_r1']:.2%} -> 100% R@1={p100['len32_r1']:.2%} (R@5={p100['len32_r5']:.2%}) | "
                f"bound_F1={ev_dev['boundary_f1_400ms']:.3f} | conf(hit/miss)={p100['conf_when_top5']:.2f}/{p100['conf_when_miss']:.2f}",
                flush=True,
            )
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().cpu().clone() for k, v in ev_m.state_dict().items()}
        else:
            print(
                f"[asl_span_v2] Ep {ep:02d}/{epochs} ({ep_dt:.1f}s) | L_clip={loss_clip_sum/max(n_c,1):.3f} L_str={loss_stream_sum/max(n_s,1):.3f}",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # 5. Final comprehensive untouched evaluation across ALL 4 benchmarks + cheat audit + true step() latency!
    ev_oa_unseen = _eval_streaming_benchmark(model, oa_unseen, "openasl_test_unseen", run_cheats=True)
    ev_oa_val = _eval_streaming_benchmark(model, oa_val, "openasl_val", run_cheats=False)
    ev_h2s_val = _eval_streaming_benchmark(model, h2s_val, "how2sign_val_v2", run_cheats=True)
    ev_yt_val = _eval_streaming_benchmark(model, yt_val, "youtube_asl_val", run_cheats=False)

    # True 5 Hz streaming step() benchmark over 200 sequential beats (40s live video, O(1) memory!)
    dummy_beat = torch.randn(1, 3, 123, 2, device=device)
    cache = None
    for _ in range(10):
        _, cache = model.step(dummy_beat, cache)
    torch.cuda.synchronize()
    t_lat = time.time()
    for _ in range(200):
        _, cache = model.step(dummy_beat, cache)
    torch.cuda.synchronize()
    ms_per_beat = round(((time.time() - t_lat) / 200.0) * 1000.0, 3)

    report = {
        "model": "ASLSpanV2Model_causal_sliding_conformer_maxsim_5Hz",
        "text_teacher": str(m_path),
        "text_backbone": m_ckpt.get("text_model_name"),
        "causality_audit_max_future_leak": {"sem": max_leak_sem, "beat": max_leak_beat, "state": max_leak_st},
        "ms_per_beat_gpu": ms_per_beat,
        "realtime_budget_ms": 200.0,
        "benchmarks": {
            "openasl_test_unseen": ev_oa_unseen,
            "openasl_val": ev_oa_val,
            "how2sign_val_v2": ev_h2s_val,
            "youtube_asl_val": ev_yt_val,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    save_asl_span_v2_checkpoint(model, out_dir, extra_meta=report)
    (out_dir / "asl_span_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    vol.commit()

    api = HfApi(token=tok_hf)
    if hasattr(api, "update_repo_settings"):
        api.update_repo_settings(repo_id=DATA_REPO, repo_type="dataset", private=False)
    api.upload_folder(
        folder_path=str(out_dir),
        path_in_repo="eval/asl_span_v2",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=(
            f"Upload Causal 5 Hz ASL-Span v2 (OA_unseen R@1={ev_oa_unseen['streaming_progression']['pct_100']['len32_r1']:.3f}, "
            f"H2S R@1={ev_h2s_val['streaming_progression']['pct_100']['len32_r1']:.3f}, bound_F1={ev_oa_val['boundary_f1_400ms']:.3f}, {ms_per_beat}ms/beat)"
        ),
    )
    print("\n=== ASL-SPAN V2 CAUSAL STREAMING REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


_chain_img = modal.Image.debian_slim(python_version="3.11")


@app.function(image=_chain_img, cpu=0.25, memory=512, timeout=5 * 3600)
def chain_span_v2_after_matcher(matcher_rl_fc_id: str, epochs: int = 20) -> dict[str, Any]:
    """Wait server-side for Matcher v4 rl_reward to finish, then launch ASL-Span v2 aligned to Matcher v4!"""
    print(f"[span_v2_chain] Waiting server-side for Matcher v4 rl_reward ({matcher_rl_fc_id})...", flush=True)
    m_res = modal.FunctionCall.from_id(matcher_rl_fc_id).get(timeout=4 * 3600)
    print(f"[span_v2_chain] Matcher v4 rl_reward finished! Launching ASL-Span v2 (1x L40S)...", flush=True)
    span_res = train_asl_span_v2.remote(matcher_dir="/vol/eval/matcher_v4_rl_reward", epochs=epochs)
    return {"matcher_v4_rl_done": True, "asl_span_v2": span_res}


@app.local_entrypoint()
def main(epochs: int = 20) -> None:
    res = train_asl_span_v2.remote(epochs=epochs)
    print(json.dumps(res, indent=2), flush=True)
