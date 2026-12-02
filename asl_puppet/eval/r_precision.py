"""Contrastive Text-to-Motion R-Precision evaluator (Guo et al. / MotionGPT / MoMask protocol).

Embeds English sentences and canonical ASL motion sequences into a shared 256-dim L2-normalized
space via symmetric InfoNCE loss. At eval time, checks whether each generated motion matches its
own English prompt better than ``batch_size - 1`` other sentences (Top-1 / Top-2 / Top-3 R-Precision).
Zero external downloads required—runs cleanly inside the public Halo image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from asl_puppet.eval.sign_recognizer import _TemporalResBlock, canonical_to_kinematic_features
from asl_puppet.tokenizer.train_fsq import load_parquet_clips, split_grouped_by_sentence

_TOK_RE = re.compile(r"[a-z0-9']+|\?")


def hash_encode_text(text: str, *, vocab_buckets: int = 8192, max_tokens: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic hash-bucket token IDs (1..vocab_buckets-1; 0 = PAD) with zero external tokenizer."""
    toks = _TOK_RE.findall((text or "").lower())
    if not toks:
        toks = ["<empty>"]
    toks = toks[:max_tokens]
    ids = np.zeros((max_tokens,), dtype=np.int64)
    mask = np.zeros((max_tokens,), dtype=np.bool_)
    for i, tok in enumerate(toks):
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
        ids[i] = 1 + (h % (vocab_buckets - 1))
        mask[i] = True
    return ids, mask


class TextMotionDualEncoder(nn.Module):
    """Symmetric contrastive dual encoder for Text-to-Motion R-Precision."""

    def __init__(self, *, embed_dim: int = 256, hidden_dim: int = 256, vocab_buckets: int = 8192) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.vocab_buckets = vocab_buckets

        # Motion tower
        self.m_stem = nn.Conv1d(484, hidden_dim, kernel_size=3, padding=1)
        self.m_blocks = nn.Sequential(
            _TemporalResBlock(hidden_dim, dropout=0.15),
            _TemporalResBlock(hidden_dim, dropout=0.15),
        )
        self.m_pool = nn.Linear(hidden_dim, 1)
        self.m_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, embed_dim))

        # Text tower
        self.t_emb = nn.Embedding(vocab_buckets, 128, padding_idx=0)
        self.t_gru = nn.GRU(128, hidden_dim // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.t_pool = nn.Linear(hidden_dim, 1)
        self.t_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, embed_dim))

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_motion(self, xy: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        feats = canonical_to_kinematic_features(xy)
        h = self.m_blocks(self.m_stem(feats.transpose(1, 2))).transpose(1, 2)
        logits = self.m_pool(h).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=-1).unsqueeze(-1)
        return F.normalize(self.m_proj((h * w).sum(dim=1)), dim=-1)

    def encode_text(self, token_ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h, _ = self.t_gru(self.t_emb(token_ids))
        logits = self.t_pool(h).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=-1).unsqueeze(-1)
        return F.normalize(self.t_proj((h * w).sum(dim=1)), dim=-1)

    def contrastive_loss(
        self, xy: torch.Tensor, xy_mask: torch.Tensor, tok_ids: torch.Tensor, tok_mask: torch.Tensor
    ) -> torch.Tensor:
        m_emb = self.encode_motion(xy, xy_mask)
        t_emb = self.encode_text(tok_ids, tok_mask)
        scale = self.logit_scale.exp().clamp(5.0, 35.0)
        logits = scale * (m_emb @ t_emb.T)
        labels = torch.arange(len(xy), device=xy.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


@torch.no_grad()
def compute_r_precision(
    model: TextMotionDualEncoder,
    texts: list[str],
    motion_clips: list[np.ndarray],
    *,
    batch_size: int = 32,
    max_frames: int = 180,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Top-1/Top-2/Top-3 R-Precision and mean cosine similarity across fixed-size batches."""
    n = min(len(texts), len(motion_clips))
    if n < 2:
        return {"r_precision_top1": 0.0, "r_precision_top2": 0.0, "r_precision_top3": 0.0, "matching_cosine": 0.0}

    model.eval()
    device = next(model.parameters()).device

    # Encode all items
    m_embs, t_embs = [], []
    for txt, xy in zip(texts[:n], motion_clips[:n], strict=True):
        t_len = min(len(xy), max_frames)
        arr = np.zeros((1, max(t_len, 2), 123, 2), dtype=np.float32)
        mask = np.zeros((1, max(t_len, 2)), dtype=np.bool_)
        arr[0, :t_len] = xy[:t_len]
        mask[0, :t_len] = True
        ids, tmask = hash_encode_text(txt, vocab_buckets=model.vocab_buckets)
        m_embs.append(model.encode_motion(torch.from_numpy(arr).to(device), torch.from_numpy(mask).to(device))[0].cpu())
        t_embs.append(
            model.encode_text(
                torch.from_numpy(ids).unsqueeze(0).to(device),
                torch.from_numpy(tmask).unsqueeze(0).to(device),
            )[0].cpu()
        )

    M = torch.stack(m_embs, dim=0)  # [N, D]
    T = torch.stack(t_embs, dim=0)  # [N, D]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    M = M[perm]
    T = T[perm]

    bs = min(batch_size, n)
    top1 = top2 = top3 = total = 0
    cos_vals: list[float] = []

    for start in range(0, n, bs):
        end = start + bs
        if end > n:
            if start > 0:
                break  # keep exact batch_size for fair R-precision comparability
            end = n
        sim = M[start:end] @ T[start:end].T  # [B, B]
        cos_vals.extend(sim.diag().tolist())
        ranks = torch.argsort(-sim, dim=-1)
        targets = torch.arange(end - start)
        top1 += int((ranks[:, 0] == targets).sum())
        top2 += int((ranks[:, : min(2, end - start)] == targets.unsqueeze(-1)).any(dim=-1).sum())
        top3 += int((ranks[:, : min(3, end - start)] == targets.unsqueeze(-1)).any(dim=-1).sum())
        total += end - start

    return {
        "r_precision_top1": float(top1 / max(total, 1)),
        "r_precision_top2": float(top2 / max(total, 1)),
        "r_precision_top3": float(top3 / max(total, 1)),
        "matching_cosine": float(np.mean(cos_vals)) if cos_vals else 0.0,
        "eval_batch_size": float(bs),
    }


class _PairedTextMotionDataset(Dataset):
    def __init__(self, clips: list[dict[str, Any]], *, max_frames: int = 150, vocab_buckets: int = 8192) -> None:
        self.clips = [c for c in clips if (c.get("english") or "").strip()]
        self.max_frames = max_frames
        self.vocab_buckets = vocab_buckets

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int):
        c = self.clips[idx]
        xy = c["xy"]
        t_len = min(len(xy), self.max_frames)
        arr = np.zeros((self.max_frames, 123, 2), dtype=np.float32)
        mask = np.zeros((self.max_frames,), dtype=np.bool_)
        arr[:t_len] = xy[:t_len]
        mask[:t_len] = True
        ids, tmask = hash_encode_text(c["english"], vocab_buckets=self.vocab_buckets)
        return torch.from_numpy(arr), torch.from_numpy(mask), torch.from_numpy(ids), torch.from_numpy(tmask)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Text-to-Motion R-Precision dual encoder.")
    p.add_argument("--train-parquet", nargs="+", required=True)
    p.add_argument("--val-parquet", nargs="*", default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_clips = load_parquet_clips(args.train_parquet)
    if args.val_parquet:
        val_clips = load_parquet_clips(args.val_parquet)
    else:
        train_clips, val_clips = split_grouped_by_sentence(train_clips, val_frac=0.15, seed=args.seed)

    ds = _PairedTextMotionDataset(train_clips)
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True, drop_last=len(ds) >= args.batch_size)
    model = TextMotionDualEncoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    best_r1 = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xy, xym, ids, tm in loader:
            opt.zero_grad(set_to_none=True)
            loss = model.contrastive_loss(xy.to(device), xym.to(device), ids.to(device), tm.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            res = compute_r_precision(
                model,
                [c["english"] for c in val_clips],
                [c["xy"] for c in val_clips],
                batch_size=min(32, len(val_clips)),
            )
            print(
                f"Epoch {epoch:02d}/{args.epochs} | Real-pose R@1={res['r_precision_top1']:.2%} "
                f"R@3={res['r_precision_top3']:.2%} cos={res['matching_cosine']:.3f}",
                flush=True,
            )
            if res["r_precision_top1"] > best_r1:
                best_r1 = res["r_precision_top1"]
                torch.save(
                    {
                        "embed_dim": model.embed_dim,
                        "hidden_dim": model.hidden_dim,
                        "vocab_buckets": model.vocab_buckets,
                        "state_dict": model.state_dict(),
                        "val_real_r_precision": res,
                    },
                    args.output_dir / "r_precision_encoder.pt",
                )

    (args.output_dir / "r_precision_summary.json").write_text(
        json.dumps({"best_real_r1": round(best_r1, 4), "val_clips": len(val_clips)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
