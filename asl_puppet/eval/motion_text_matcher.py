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
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from asl_puppet.eval.sign_recognizer import canonical_to_stokoe_features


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

        # Motion stem: 532-dim Stokoe features -> stride-4 downsampling (~3.75 Hz sign-segment resolution)
        self.m_stem = nn.Sequential(
            nn.Conv1d(532, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(hidden_dim),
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
        else:
            raise ValueError(f"Unsupported motion_arch: {motion_arch}")

        self.m_attn_pool = nn.Linear(hidden_dim, 1)
        self.m_glob_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, embed_dim))
        self.m_seg_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, embed_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_motion(
        self, xy: torch.Tensor, mask: torch.Tensor | None = None, *, fixed_len: int = 96
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (m_glob [B, D], m_seg [B, T', D], seg_mask [B, T']).

        Computes 532-dim Stokoe features at native 15 FPS (preserving true hand speed), then resamples
        each valid clip to `fixed_len=96` frames so clip duration leaks ZERO bits (constant-pose same-duration
        cheat collapses mathematically to exact chance!), while two-way MaxSim still penalizes padded clips.
        """
        feats = canonical_to_stokoe_features(xy)  # [B, T, 532]
        bsz = feats.shape[0]
        res_list = []
        for i in range(bsz):
            t_valid = int(mask[i].sum().item()) if mask is not None else feats.shape[1]
            t_valid = max(2, min(t_valid, feats.shape[1]))
            fi = feats[i, :t_valid].transpose(0, 1).unsqueeze(0)  # [1, 532, t_valid]
            res_list.append(F.interpolate(fi, size=fixed_len, mode="linear", align_corners=False)[0])
        resampled = torch.stack(res_list, dim=0)

        h = self.m_stem(resampled)  # [B, H, fixed_len // 4 = 24]
        t_out = h.shape[2]
        seg_mask = torch.ones((bsz, t_out), dtype=torch.bool, device=xy.device)

        if self.motion_arch == "transformer":
            ht = h.transpose(1, 2)  # [B, T', H]
            pos = self.m_pos_emb[:, : min(t_out, self.m_pos_emb.shape[1]), :]
            if t_out > self.m_pos_emb.shape[1]:
                pos = F.interpolate(self.m_pos_emb.transpose(1, 2), size=t_out, mode="linear", align_corners=False).transpose(1, 2)
            ht = ht + pos
            ht = self.m_backbone(ht)
        else:
            ht = self.m_backbone(h).transpose(1, 2)  # [B, T', H]

        logits = self.m_attn_pool(ht).squeeze(-1)
        w = torch.softmax(logits, dim=-1).unsqueeze(-1)
        m_glob = F.normalize(self.m_glob_proj((ht * w).sum(dim=1)), dim=-1)
        m_seg = F.normalize(self.m_seg_proj(ht), dim=-1)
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
        t_glob = F.normalize(self.t_glob_proj(mean_h), dim=-1)
        t_tok = F.normalize(self.t_tok_proj(h), dim=-1)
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
    ) -> torch.Tensor:
        m_glob, m_seg, seg_mask = self.encode_motion(xy, xy_mask)
        t_glob, t_tok, tok_mask = self.encode_text(input_ids, attention_mask)
        sim = self.similarity_matrix(m_glob, m_seg, seg_mask, t_glob, t_tok, tok_mask)
        scale = self.logit_scale.exp().clamp(4.0, 40.0)
        logits = scale * sim
        labels = torch.arange(len(xy), device=xy.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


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
        "schema": "asl_puppet.motion_text_matcher.v2",
        "text_model_name": model.text_model_name,
        "motion_arch": model.motion_arch,
        "embed_dim": model.embed_dim,
        "hidden_dim": model.hidden_dim,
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
    # Fixed segment length matching fixed_len=96 // 4 = 24
    seg_len = 24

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
