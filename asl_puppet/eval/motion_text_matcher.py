"""Continuous Fluent ASL Motion <-> English Text Matcher v2 (ColBERT Late-Interaction + Global Dual Encoder).

Designed specifically to replace isolated-dictionary spotting on continuous fluent How2Sign signing
while resisting every known shortcut:
  1. Signer/framing/video-topic shortcut: trained with within-video grouped batches (4-8 clips from the
     same `video_id` in every InfoNCE batch) + 50% L<->R mirror + spatial/speed jitter.
  2. Word-order mismatch (ASL topic-comment / WH-final vs English SVO): combines global cosine (0.5)
     with ColBERT-style token-to-segment MaxSim (0.5), letting each contextualized English token attend
     to its matching temporal sign segment anywhere in the clip.
  3. Zero extra installs: uses stock `transformers.AutoModel` + `AutoTokenizer` (already inside Halo 1.3.0).
  4. Anti-hacking separation: supports two distinct architectures (`transformer` + `bge-small-en-v1.5`
     for Eval-Only Judge vs `dilated_resnet` + `all-MiniLM-L6-v2` for RL Reward), trained on strictly
     disjoint How2Sign `video_id` halves + strictly disjoint ASL-Citizen signers.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from asl_puppet.eval.sign_recognizer import (
    _ConformerBlock,
    _DilatedSEResBlock,
    canonical_to_stokoe_features,
    canonical_to_stokoe_v4_features,
)


class _DilatedResBlock1D(nn.Module):
    def __init__(self, dim: int, dilation: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class MotionTextMatcherV2(nn.Module):
    """Dual encoder with global cosine + ColBERT token-to-segment MaxSim for continuous fluent ASL."""

    def __init__(
        self,
        *,
        text_model_name: str = "BAAI/bge-small-en-v1.5",
        motion_arch: str = "transformer",
        embed_dim: int = 256,
        hidden_dim: int = 384,
        feature_version: str = "v3",
        fixed_len: int = 96,
        freeze_text_bottom: bool = True,
        unfreeze_last_n_layers: int = 2,
        from_pretrained_text: bool = True,
        text_config_dict: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.text_model_name = text_model_name
        self.motion_arch = motion_arch
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.feature_version = feature_version
        self.fixed_len = fixed_len
        self.in_dim = 692 if feature_version == "v4" else 532

        # Text backbone (loaded from pretrained during training, or from saved config+state_dict during eval)
        if from_pretrained_text:
            self.text_encoder = AutoModel.from_pretrained(text_model_name)
        else:
            if text_config_dict is None:
                raise ValueError("text_config_dict required when from_pretrained_text=False")
            mtype = text_config_dict["model_type"]
            cfg = AutoConfig.for_model(mtype, **{k: v for k, v in text_config_dict.items() if k != "model_type"})
            self.text_encoder = AutoModel.from_config(cfg)

        if freeze_text_bottom and from_pretrained_text:
            for p in self.text_encoder.parameters():
                p.requires_grad = False
            # Unfreeze top transformer layers + pooler for cross-modal ASL adaptation
            layers = getattr(getattr(self.text_encoder, "encoder", None), "layer", None)
            if layers is not None and unfreeze_last_n_layers > 0:
                for layer in layers[-unfreeze_last_n_layers:]:
                    for p in layer.parameters():
                        p.requires_grad = True
            if hasattr(self.text_encoder, "pooler") and self.text_encoder.pooler is not None:
                for p in self.text_encoder.pooler.parameters():
                    p.requires_grad = True

        t_dim = int(self.text_encoder.config.hidden_size)
        self.t_glob_proj = nn.Sequential(nn.LayerNorm(t_dim), nn.Linear(t_dim, embed_dim))
        self.t_tok_proj = nn.Sequential(nn.LayerNorm(t_dim), nn.Linear(t_dim, embed_dim))

        # Motion stem: 532-dim (v3) or 692-dim (v4) Stokoe features -> stride-4 downsampling
        self.m_in_norm = nn.LayerNorm(self.in_dim) if feature_version == "v4" else None
        self.m_stem = nn.Sequential(
            nn.Conv1d(self.in_dim, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, hidden_dim) if feature_version == "v4" else nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, hidden_dim) if feature_version == "v4" else nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        if motion_arch == "transformer":
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=6,
                dim_feedforward=hidden_dim * 2,
                dropout=0.15,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.m_backbone: nn.Module = nn.TransformerEncoder(enc_layer, num_layers=4)
            self.m_pos_emb = nn.Parameter(torch.randn(1, 128, hidden_dim) * 0.02)
        elif motion_arch == "conformer":
            self.m_backbone = nn.ModuleList(
                [_ConformerBlock(hidden_dim, nhead=8, kernel_size=7, dropout=0.15) for _ in range(6)]
            )
            self.m_pos_emb = nn.Parameter(torch.randn(1, 128, hidden_dim) * 0.02)
        elif motion_arch == "dilated_resnet":
            self.m_backbone = nn.Sequential(
                _DilatedResBlock1D(hidden_dim, dilation=1, dropout=0.15),
                _DilatedResBlock1D(hidden_dim, dilation=2, dropout=0.15),
                _DilatedResBlock1D(hidden_dim, dilation=4, dropout=0.15),
                _DilatedResBlock1D(hidden_dim, dilation=1, dropout=0.15),
                _DilatedResBlock1D(hidden_dim, dilation=2, dropout=0.15),
                _DilatedResBlock1D(hidden_dim, dilation=4, dropout=0.15),
            )
            self.m_pos_emb = None
        elif motion_arch == "se_dilated_resnet":
            self.m_backbone = nn.ModuleList(
                [
                    _DilatedSEResBlock(hidden_dim, dilation=d, dropout=0.15)
                    for d in (1, 2, 4, 8, 1, 2, 4, 8)
                ]
            )
            self.m_pos_emb = None
        else:
            raise ValueError(f"Unsupported motion_arch: {motion_arch}")

        self.m_attn_pool = nn.Linear(hidden_dim, 1)
        self.m_glob_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, embed_dim))
        self.m_seg_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, embed_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_motion(
        self, xy: torch.Tensor, mask: torch.Tensor | None = None, *, fixed_len: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (m_glob [B, D], m_seg [B, T', D], seg_mask [B, T']).

        Computes Stokoe v3 (532-d) or v4 (692-d) features at native 15 FPS in FP32 (preserving true hand speed),
        then resamples each valid clip to `fixed_len` frames so clip duration leaks ZERO bits.
        """
        fl = fixed_len if fixed_len is not None else self.fixed_len
        with torch.amp.autocast("cuda", enabled=False):
            if self.feature_version == "v4":
                feats = canonical_to_stokoe_v4_features(xy.float())  # [B, T, 692]
            else:
                feats = canonical_to_stokoe_features(xy.float())  # [B, T, 532]
        if self.m_in_norm is not None:
            feats = self.m_in_norm(feats.to(self.m_in_norm.weight.dtype))
        else:
            feats = feats.to(self.m_stem[0].weight.dtype)

        bsz = feats.shape[0]
        res_list = []
        for i in range(bsz):
            t_valid = int(mask[i].sum().item()) if mask is not None else feats.shape[1]
            t_valid = max(2, min(t_valid, feats.shape[1]))
            fi = feats[i, :t_valid].transpose(0, 1).unsqueeze(0)  # [1, C, t_valid]
            res_list.append(F.interpolate(fi, size=fl, mode="linear", align_corners=False)[0])
        resampled = torch.stack(res_list, dim=0)

        h = self.m_stem(resampled)  # [B, H, fl // 4]
        t_out = h.shape[2]
        seg_mask = torch.ones((bsz, t_out), dtype=torch.bool, device=xy.device)

        if self.motion_arch in ("transformer", "conformer"):
            ht = h.transpose(1, 2)  # [B, T', H]
            pos = self.m_pos_emb[:, : min(t_out, self.m_pos_emb.shape[1]), :]
            if t_out > self.m_pos_emb.shape[1]:
                pos = F.interpolate(self.m_pos_emb.transpose(1, 2), size=t_out, mode="linear", align_corners=False).transpose(1, 2)
            ht = ht + pos
            if self.motion_arch == "transformer":
                ht = self.m_backbone(ht)
            else:
                for blk in self.m_backbone:
                    ht = blk(ht)
        elif self.motion_arch == "se_dilated_resnet":
            hc = h
            for blk in self.m_backbone:
                hc = blk(hc)
            ht = hc.transpose(1, 2)
        else:
            ht = self.m_backbone(h).transpose(1, 2)  # [B, T', H]

        logits = self.m_attn_pool(ht).squeeze(-1)
        w = torch.softmax(logits, dim=-1).unsqueeze(-1)
        m_glob = F.normalize(self.m_glob_proj((ht * w).sum(dim=1)).float(), dim=-1)
        m_seg = F.normalize(self.m_seg_proj(ht).float(), dim=-1)
        return m_glob, m_seg, seg_mask

    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (t_glob [B, D], t_tok [B, L, D], tok_mask [B, L])."""
        out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state  # [B, L, H_t]
        am = attention_mask.bool()
        # Mean-pool over valid tokens
        denom = am.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_h = (h * am.float().unsqueeze(-1)).sum(dim=1) / denom
        t_glob = F.normalize(self.t_glob_proj(mean_h).float(), dim=-1)
        t_tok = F.normalize(self.t_tok_proj(h).float(), dim=-1)
        # Exclude [CLS] (pos 0) from token-level MaxSim when sequence has >2 tokens so content words drive alignment
        tok_mask = am.clone()
        if tok_mask.shape[1] > 2:
            tok_mask[:, 0] = False
        return t_glob, t_tok, tok_mask

    def similarity_matrix(
        self,
        m_glob: torch.Tensor,
        m_seg: torch.Tensor,
        seg_mask: torch.Tensor,
        t_glob: torch.Tensor,
        t_tok: torch.Tensor,
        tok_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute [B_m, B_t] hybrid similarity:
          0.50 * global cosine
        + 0.25 * text->motion ColBERT MaxSim (every English word finds its best motion segment)
        + 0.25 * motion->text ColBERT MaxSim (every motion segment must match a text token -> kills padding!)
        """
        s_glob = m_glob @ t_glob.T  # [Bm, Bt]
        # Pairwise segment-token dot products: [Bm, Bt, T', L]
        sim_ts = torch.einsum("asd,btd->abst", m_seg, t_tok)

        # 1. Text -> Motion MaxSim: mask invalid motion segments (dim=2), max over motion, mean over valid text tokens
        sim_t2m = sim_ts.masked_fill(~seg_mask[:, None, :, None], -1e4)
        max_over_m = sim_t2m.max(dim=2).values  # [Bm, Bt, L]
        tm_f = tok_mask[None, :, :].float()  # [1, Bt, L]
        s_t2m = (max_over_m * tm_f).sum(dim=-1) / tm_f.sum(dim=-1).clamp_min(1.0)  # [Bm, Bt]

        # 2. Motion -> Text MaxSim: mask invalid text tokens (dim=3), max over text, mean over valid motion segments
        sim_m2t = sim_ts.masked_fill(~tok_mask[None, :, None, :], -1e4)
        max_over_t = sim_m2t.max(dim=3).values  # [Bm, Bt, T']
        sm_f = seg_mask[:, None, :].float()  # [Bm, 1, T']
        s_m2t = (max_over_t * sm_f).sum(dim=-1) / sm_f.sum(dim=-1).clamp_min(1.0)  # [Bm, Bt]

        return 0.50 * s_glob + 0.25 * s_t2m + 0.25 * s_m2t

    def contrastive_loss(
        self,
        xy: torch.Tensor,
        xy_mask: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        dup_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m_glob, m_seg, seg_mask = self.encode_motion(xy, xy_mask)
        t_glob, t_tok, tok_mask = self.encode_text(input_ids, attention_mask)
        sim = self.similarity_matrix(m_glob, m_seg, seg_mask, t_glob, t_tok, tok_mask)
        scale = self.logit_scale.exp().clamp(4.0, 40.0)
        logits = scale * sim
        if dup_mask is not None:
            # Immutable string-equality mask ONLY (never trainable cosine -> prevents collapse cheat!)
            dm = dup_mask.to(device=xy.device, dtype=torch.bool)
            logits_m2t = logits.masked_fill(dm, -1e4)
            logits_t2m = logits.T.masked_fill(dm.T, -1e4)
        else:
            logits_m2t, logits_t2m = logits, logits.T
        labels = torch.arange(len(xy), device=xy.device)
        return 0.5 * (F.cross_entropy(logits_m2t, labels) + F.cross_entropy(logits_t2m, labels))


def save_matcher_checkpoint(
    model: MotionTextMatcherV2,
    tokenizer: Any,
    out_dir: Path,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = out_dir / "text_tokenizer"
    tokenizer.save_pretrained(str(tok_dir))
    payload = {
        "schema": "asl_puppet.motion_text_matcher.v4" if model.feature_version == "v4" else "asl_puppet.motion_text_matcher.v2",
        "text_model_name": model.text_model_name,
        "motion_arch": model.motion_arch,
        "embed_dim": model.embed_dim,
        "hidden_dim": model.hidden_dim,
        "feature_version": model.feature_version,
        "fixed_len": model.fixed_len,
        "text_config_dict": model.text_encoder.config.to_dict(),
        "state_dict": model.state_dict(),
        "meta": extra_meta or {},
    }
    torch.save(payload, out_dir / "matcher_v2.pt")


def load_matcher_checkpoint(ckpt_dir: str | Path, device: torch.device) -> tuple[MotionTextMatcherV2, Any, dict[str, Any]]:
    ckpt_dir = Path(ckpt_dir)
    pt_path = ckpt_dir / "matcher_v2.pt" if ckpt_dir.is_dir() else ckpt_dir
    base_dir = pt_path.parent
    ckpt = torch.load(pt_path, map_location=device, weights_only=False)
    tok_dir = base_dir / "text_tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.exists() else ckpt["text_model_name"])
    model = MotionTextMatcherV2(
        text_model_name=ckpt["text_model_name"],
        motion_arch=ckpt["motion_arch"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        feature_version=ckpt.get("feature_version", "v3"),
        fixed_len=int(ckpt.get("fixed_len", 96)),
        from_pretrained_text=False,
        text_config_dict=ckpt["text_config_dict"],
    ).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    return model, tokenizer, ckpt


@torch.no_grad()
def encode_corpus(
    model: MotionTextMatcherV2,
    tokenizer: Any,
    texts: list[str],
    xys: list[np.ndarray],
    *,
    max_frames: int = 180,
    max_text_len: int = 40,
    batch_size: int = 64,
) -> dict[str, torch.Tensor]:
    """Encode parallel lists of texts and motion clips into CPU tensors for fast retrieval evaluation."""
    model.eval()
    device = next(model.parameters()).device
    n = min(len(texts), len(xys))
    mg_l, ms_l, sm_l, tg_l, tt_l, tm_l = [], [], [], [], [], []
    # Fixed segment length matching fixed_len // 4 (24 for v2/v3, 32 for v4)
    seg_len = max(1, getattr(model, "fixed_len", 96) // 4)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        b = e - s
        arr = np.zeros((b, max_frames, 123, 2), dtype=np.float32)
        msk = np.zeros((b, max_frames), dtype=np.bool_)
        for i, xy in enumerate(xys[s:e]):
            tl = min(len(xy), max_frames)
            if tl >= 2:
                arr[i, :tl] = xy[:tl]
                msk[i, :tl] = True
            else:
                msk[i, :2] = True
        enc = tokenizer(
            texts[s:e],
            padding="max_length",
            truncation=True,
            max_length=max_text_len,
            return_tensors="pt",
        )
        mg, ms, sm = model.encode_motion(torch.from_numpy(arr).to(device), torch.from_numpy(msk).to(device))
        tg, tt, tm = model.encode_text(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        # Pad/trim segment dim consistently
        if ms.shape[1] < seg_len:
            ms = F.pad(ms, (0, 0, 0, seg_len - ms.shape[1]))
            sm = F.pad(sm, (0, seg_len - sm.shape[1]), value=False)
        else:
            ms = ms[:, :seg_len]
            sm = sm[:, :seg_len]
        mg_l.append(mg.cpu())
        ms_l.append(ms.cpu())
        sm_l.append(sm.cpu())
        tg_l.append(tg.cpu())
        tt_l.append(tt.cpu())
        tm_l.append(tm.cpu())

    return {
        "m_glob": torch.cat(mg_l, dim=0),
        "m_seg": torch.cat(ms_l, dim=0),
        "seg_mask": torch.cat(sm_l, dim=0),
        "t_glob": torch.cat(tg_l, dim=0),
        "t_tok": torch.cat(tt_l, dim=0),
        "tok_mask": torch.cat(tm_l, dim=0),
    }


@torch.no_grad()
def eval_batched_retrieval(
    model: MotionTextMatcherV2,
    embs: dict[str, torch.Tensor],
    indices: list[int],
    *,
    batch_size: int = 32,
) -> dict[str, float]:
    """Evaluate Top-1 / Top-3 / Top-5 / MRR / mean_sim across fixed-size retrieval batches."""
    device = next(model.parameters()).device
    top1 = top3 = top5 = total = 0
    mrr_sum = 0.0
    diag_sims: list[float] = []
    for s in range(0, len(indices) - batch_size + 1, batch_size):
        idx = indices[s : s + batch_size]
        sim = model.similarity_matrix(
            embs["m_glob"][idx].to(device),
            embs["m_seg"][idx].to(device),
            embs["seg_mask"][idx].to(device),
            embs["t_glob"][idx].to(device),
            embs["t_tok"][idx].to(device),
            embs["tok_mask"][idx].to(device),
        ).cpu()
        diag_sims.extend(sim.diag().tolist())
        ranks = torch.argsort(-sim, dim=-1)
        tg = torch.arange(batch_size)
        pos = (ranks == tg.unsqueeze(-1)).nonzero(as_tuple=False)[:, 1]  # 0-indexed rank
        top1 += int((pos == 0).sum())
        top3 += int((pos < 3).sum())
        top5 += int((pos < 5).sum())
        mrr_sum += float((1.0 / (pos.float() + 1.0)).sum())
        total += batch_size
    if total == 0:
        return {"r1": 0.0, "r3": 0.0, "r5": 0.0, "mrr": 0.0, "mean_sim": 0.0, "n": 0}
    return {
        "r1": round(top1 / total, 4),
        "r3": round(top3 / total, 4),
        "r5": round(top5 / total, 4),
        "mrr": round(mrr_sum / total, 4),
        "mean_sim": round(float(np.mean(diag_sims)), 4),
        "n": total,
    }


@torch.no_grad()
def eval_within_video_retrieval(
    model: MotionTextMatcherV2,
    embs: dict[str, torch.Tensor],
    video_ids: list[str],
    *,
    clip_lengths: list[int] | None = None,
    length_matched: bool = False,
    group_size: int = 8,
    seed: int = 42,
) -> dict[str, float]:
    """Within-video retrieval: ALL candidates come from the EXACT SAME `video_id` (same signer, framing & topic!).

    When `length_matched=True` (and `clip_lengths` provided), sorts clips within each `video_id` by clip
    duration before forming groups of `group_size=8`, defeating BOTH signer/topic AND duration shortcuts!
    """
    by_vid: dict[str, list[int]] = defaultdict(list)
    for i, vid in enumerate(video_ids):
        by_vid[vid].append(i)

    rng = random.Random(seed)
    device = next(model.parameters()).device
    top1 = top3 = total = n_groups = 0
    mrr_sum = 0.0
    len_spreads: list[float] = []
    for vid, idxs in sorted(by_vid.items()):
        if len(idxs) < group_size:
            continue
        ordered = list(idxs)
        if length_matched and clip_lengths is not None:
            ordered.sort(key=lambda idx: clip_lengths[idx])
        else:
            rng.shuffle(ordered)
        for s in range(0, len(ordered) - group_size + 1, group_size):
            g = ordered[s : s + group_size]
            if clip_lengths is not None:
                glens = [clip_lengths[k] for k in g]
                len_spreads.append(float(max(glens) - min(glens)))
            sim = model.similarity_matrix(
                embs["m_glob"][g].to(device),
                embs["m_seg"][g].to(device),
                embs["seg_mask"][g].to(device),
                embs["t_glob"][g].to(device),
                embs["t_tok"][g].to(device),
                embs["tok_mask"][g].to(device),
            ).cpu()
            ranks = torch.argsort(-sim, dim=-1)
            tg = torch.arange(group_size)
            pos = (ranks == tg.unsqueeze(-1)).nonzero(as_tuple=False)[:, 1]
            top1 += int((pos == 0).sum())
            top3 += int((pos < 3).sum())
            mrr_sum += float((1.0 / (pos.float() + 1.0)).sum())
            total += group_size
            n_groups += 1
    return {
        "group_size": group_size,
        "length_matched": length_matched,
        "chance_r1": round(1.0 / group_size, 4),
        "r1": round(top1 / max(total, 1), 4),
        "r3": round(top3 / max(total, 1), 4),
        "mrr": round(mrr_sum / max(total, 1), 4),
        "mean_group_len_spread_frames": round(float(np.mean(len_spreads)), 1) if len_spreads else 0.0,
        "n_clips": total,
        "n_groups": n_groups,
    }


# =============================================================================
# Duration Guard (fitted strictly on How2Sign train_v2, N=30,804 — zero val/test leakage!)
# =============================================================================

_DUR_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "by", "for", "with", "as", "it", "its",
    "this", "that", "these", "those", "so", "or", "and", "but", "if", "then",
    "than", "just", "really", "very", "um", "uh",
}

# Exact How2Sign val_v2 ceilings for locked v6 normalization (eval_judge length-matched 32-way R@1)
MATCHER_V2_CHANCE_32 = 1.0 / 32.0  # 0.03125
MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1 = 0.1586
MATCHER_V2_RL_REWARD_HUMAN_VAL_R1 = 0.2049


def count_content_words(english: str) -> int:
    toks = re.findall(r"[a-z0-9']+", (english or "").lower())
    return max(1, sum(1 for t in toks if t not in _DUR_STOPWORDS))


def expected_frames_for_english(english: str) -> float:
    """Expected 15-FPS clip duration (frames) fitted strictly on How2Sign train_v2 (8.264 * n_content - 0.4)."""
    nc = count_content_words(english)
    return float(max(12.0, 8.264 * nc - 0.4))


def duration_penalty(actual_frames: int, expected_frames: float) -> float:
    """Two-sided duration guard: 1.0 within [0.5x, 2.0x] expected frames; linear decay outside."""
    if actual_frames < 3:
        return 0.0
    ratio = actual_frames / max(expected_frames, 12.0)
    if ratio < 0.5:
        return float(max(0.0, ratio / 0.5))
    if ratio > 2.0:
        return float(max(0.0, 2.0 / ratio))
    return 1.0


@torch.no_grad()
def eval_penalized_length_matched_retrieval(
    model: MotionTextMatcherV2,
    tokenizer: Any,
    texts: list[str],
    xys: list[np.ndarray | None],
    *,
    human_val_r1: float = MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1,
    batch_size: int = 32,
    max_frames: int = 360,
    seed: int = 42,
) -> dict[str, Any]:
    """Primary v6 Fluent Sentence evaluator: length-matched 32-way retrieval x two-sided duration guard.

    - Non-decodable clips (None or <3 frames) receive 0.0 penalized hit.
    - Length-matched batches sort sentences by expected English duration (using prompt text only, so
      batch grouping is IDENTICAL across Base, Lookup, SFT, and GRPO!).
    - Normalizes penalized R@1 against real-human val_v2 ceiling: clip((pen_r1 - 0.0313) / (human - 0.0313), 0, 1).
    """
    n = min(len(texts), len(xys))
    if n < batch_size:
        return {
            "raw_len_matched_r1": 0.0,
            "raw_random_r1": 0.0,
            "penalized_len_matched_r1": 0.0,
            "normalized_fluent_score": 0.0,
            "mean_dur_pen": 0.0,
            "mean_duration_ratio": 0.0,
            "mean_sim": 0.0,
            "per_item_pen_hits": [0.0] * n,
            "n_evaluated": n,
        }

    device = next(model.parameters()).device
    valid_flags = [xy is not None and len(xy) >= 3 for xy in xys[:n]]
    safe_xys = [xy if (xy is not None and len(xy) >= 3) else np.zeros((4, 123, 2), dtype=np.float32) for xy in xys[:n]]
    embs = encode_corpus(model, tokenizer, texts[:n], safe_xys, max_frames=max_frames)

    # Sort strictly by prompt expected length so batch grouping is model-independent and length-matched!
    exp_lens = [expected_frames_for_english(t) for t in texts[:n]]
    len_order = list(np.argsort(exp_lens).astype(int))
    rand_order = list(range(n))
    random.Random(seed).shuffle(rand_order)

    def _run_order(order: list[int]) -> tuple[float, float, list[float], list[float], list[float], float]:
        raw_hits, pen_hits, d_pens, d_ratios, sims = [], [], [], [], []
        for s in range(0, len(order) - batch_size + 1, batch_size):
            idx = order[s : s + batch_size]
            sim = model.similarity_matrix(
                embs["m_glob"][idx].to(device),
                embs["m_seg"][idx].to(device),
                embs["seg_mask"][idx].to(device),
                embs["t_glob"][idx].to(device),
                embs["t_tok"][idx].to(device),
                embs["tok_mask"][idx].to(device),
            ).cpu()
            # Invalid/non-decodable motion rows get -1e4 so they never win by tie-breaking
            for k, orig_i in enumerate(idx):
                if not valid_flags[orig_i]:
                    sim[k, :] = -1e4
            preds = sim.argmax(dim=-1)
            for k, orig_i in enumerate(idx):
                if not valid_flags[orig_i]:
                    raw_hits.append(0.0)
                    pen_hits.append(0.0)
                    d_pens.append(0.0)
                    d_ratios.append(0.0)
                    sims.append(0.0)
                else:
                    act_f = len(xys[orig_i])
                    ef = exp_lens[orig_i]
                    dp = duration_penalty(act_f, ef)
                    hit = 1.0 if int(preds[k]) == k else 0.0
                    raw_hits.append(hit)
                    pen_hits.append(hit * dp)
                    d_pens.append(dp)
                    d_ratios.append(act_f / max(ef, 12.0))
                    sims.append(float(sim[k, k].item()))
        return (
            float(np.mean(raw_hits)) if raw_hits else 0.0,
            float(np.mean(pen_hits)) if pen_hits else 0.0,
            pen_hits,
            d_pens,
            d_ratios,
            float(np.mean(sims)) if sims else 0.0,
        )

    raw_len_r1, pen_len_r1, pen_hits, d_pens, d_ratios, mean_sim = _run_order(len_order)
    raw_rand_r1, _, _, _, _, _ = _run_order(rand_order)
    norm_score = float(np.clip((pen_len_r1 - MATCHER_V2_CHANCE_32) / max(human_val_r1 - MATCHER_V2_CHANCE_32, 1e-4), 0.0, 1.0))
    return {
        "raw_len_matched_r1": round(raw_len_r1, 4),
        "raw_random_r1": round(raw_rand_r1, 4),
        "penalized_len_matched_r1": round(pen_len_r1, 4),
        "normalized_fluent_score": round(norm_score, 4),
        "human_val_r1_anchor": human_val_r1,
        "mean_dur_pen": round(float(np.mean(d_pens)), 4) if d_pens else 0.0,
        "mean_duration_ratio": round(float(np.mean(d_ratios)), 4) if d_ratios else 0.0,
        "mean_sim": round(mean_sim, 4),
        "per_item_pen_hits": pen_hits,
        "n_evaluated": len(pen_hits),
    }


@torch.no_grad()
def score_contrastive_length_matched_reward(
    model: MotionTextMatcherV2,
    xy: np.ndarray,
    prompt_idx: int,
    pool_t_glob: torch.Tensor,
    pool_t_tok: torch.Tensor,
    pool_tok_mask: torch.Tensor,
    pool_exp_lens: list[float],
    *,
    n_distractors: int = 31,
    max_frames: int = 360,
) -> dict[str, float]:
    """Contrastive length-matched GRPO reward: softmax prob + reciprocal rank among 31 length-matched distractors x duration guard."""
    if len(xy) < 3:
        return {"reward": 0.0, "prob": 0.0, "rank": float(n_distractors + 1), "dur_pen": 0.0}
    device = next(model.parameters()).device
    target_len = pool_exp_lens[prompt_idx]
    # Select 31 distractors with closest expected sentence length (strictly excluding prompt_idx)
    cands = sorted((abs(pool_exp_lens[j] - target_len), j) for j in range(len(pool_exp_lens)) if j != prompt_idx)
    dist_idxs = [j for _, j in cands[:n_distractors]]
    eval_idxs = [prompt_idx, *dist_idxs]

    tl = min(len(xy), max_frames)
    arr = np.zeros((1, max(tl, 4), 123, 2), dtype=np.float32)
    msk = np.zeros((1, max(tl, 4)), dtype=np.bool_)
    arr[0, :tl] = xy[:tl]
    msk[0, :tl] = True
    mg, ms, sm = model.encode_motion(torch.from_numpy(arr).to(device), torch.from_numpy(msk).to(device))
    sim = model.similarity_matrix(
        mg,
        ms,
        sm,
        pool_t_glob[eval_idxs].to(device),
        pool_t_tok[eval_idxs].to(device),
        pool_tok_mask[eval_idxs].to(device),
    )[0]  # [1 + n_distractors]
    scale = model.logit_scale.exp().clamp(4.0, 40.0)
    probs = torch.softmax(scale * sim, dim=-1)
    p0 = float(probs[0].item())
    rank = 1 + int((sim[1:] > sim[0]).sum().item())
    dp = duration_penalty(len(xy), target_len)
    rew = dp * (0.60 * p0 + 0.40 * (1.0 / rank))
    return {
        "reward": round(float(np.clip(rew, 0.0, 1.0)), 5),
        "prob": round(p0, 5),
        "rank": float(rank),
        "dur_pen": round(dp, 4),
    }
