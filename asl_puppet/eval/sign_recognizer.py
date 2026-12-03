"""Independent ASL-Citizen isolated-sign recognizer (external non-How2Sign handshape/sign judge).

Trained exclusively on ASL Citizen canonical poses (different signers, cameras, and lighting from
How2Sign) so it cannot share How2Sign's interpreter quirks. Used for:
  1. Scoring whether FSQ round-tripped or LLM-generated handshapes/signs are genuinely recognizable
     as their target glosses (defeating the "averaged blurry hand" failure mode).
  2. Sliding-window sign spotting inside continuous generated sentences, verifying that signs listed
     in ``<gloss>...</gloss>`` actually appear in ``<motion>...</motion>``.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from asl_puppet.tokenizer.fsq_tokenizer import split_canonical_parts
from asl_puppet.tokenizer.train_fsq import load_parquet_clips


def canonical_to_kinematic_features(xy: torch.Tensor) -> torch.Tensor:
    """Convert [B, T, 123, 2] -> [B, T, 484] factored local positions + temporal velocities."""
    parts = split_canonical_parts(xy)
    # 18 (torso) + 4 (larm) + 4 (rarm) + 40 (lhand) + 40 (rhand) + 136 (face) = 242 dims
    pos = torch.cat(
        [parts["torso"], parts["larm"], parts["rarm"], parts["lhand"], parts["rhand"], parts["face"]],
        dim=-1,
    )
    vel = torch.zeros_like(pos)
    if pos.shape[1] >= 2:
        vel[:, 1:] = pos[:, 1:] - pos[:, :-1]
    return torch.cat([pos, vel], dim=-1)


class _TemporalResBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return x + h


class ASLCitizenSignRecognizer(nn.Module):
    """Lightweight temporal 1D-CNN + attention-pooling classifier over canonical factored poses."""

    def __init__(self, num_classes: int, *, hidden_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.stem = nn.Conv1d(484, hidden_dim, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(
            _TemporalResBlock(hidden_dim, dropout=dropout),
            _TemporalResBlock(hidden_dim, dropout=dropout),
            _TemporalResBlock(hidden_dim, dropout=dropout),
        )
        self.attn_pool = nn.Linear(hidden_dim, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, xy: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Predict gloss logits [B, num_classes] from canonical poses [B, T, 123, 2]."""
        feats = canonical_to_kinematic_features(xy)  # [B, T, 484]
        h = self.stem(feats.transpose(1, 2))
        h = self.blocks(h).transpose(1, 2)  # [B, T, H]

        attn_logits = self.attn_pool(h).squeeze(-1)  # [B, T]
        if mask is not None:
            attn_logits = attn_logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        pooled = (h * weights).sum(dim=1)
        return self.head(pooled)


@torch.no_grad()
def spot_glosses_in_clip(
    model: ASLCitizenSignRecognizer,
    vocab: list[str],
    xy: np.ndarray,
    target_glosses: list[str],
    *,
    window: int = 24,
    hop: int = 6,
    top_k: int = 5,
) -> dict[str, float]:
    """Scan sliding windows over a continuous clip and measure recall of known ASL-Citizen glosses.

    Only evaluates glosses present in ``vocab``; returns ``covered_glosses`` alongside top-1 / top-k
    spotting accuracy and mean max probability of each target gloss across the clip.
    """
    gloss_to_id = {g.upper(): i for i, g in enumerate(vocab)}
    known_ids = [gloss_to_id[g.upper()] for g in target_glosses if g.upper() in gloss_to_id]
    if not known_ids or len(xy) < 4:
        return {"covered_glosses": 0.0, "spot_top1_recall": 0.0, "spot_topk_recall": 0.0, "mean_target_prob": 0.0}

    model.eval()
    device = next(model.parameters()).device
    t_len = len(xy)
    if t_len <= window:
        windows = [xy]
    else:
        starts = list(range(0, t_len - window + 1, hop))
        if starts[-1] != t_len - window:
            starts.append(t_len - window)
        windows = [xy[s : s + window] for s in starts]

    # Batch all windows together
    max_w = max(len(w) for w in windows)
    batch = np.zeros((len(windows), max_w, 123, 2), dtype=np.float32)
    mask = np.zeros((len(windows), max_w), dtype=np.bool_)
    for i, w in enumerate(windows):
        batch[i, : len(w)] = w
        mask[i, : len(w)] = True

    logits = model(torch.from_numpy(batch).to(device), torch.from_numpy(mask).to(device))
    probs = torch.softmax(logits, dim=-1).cpu().numpy()  # [W, C]

    max_probs = probs.max(axis=0)  # [C]
    top1_preds = set(int(x) for x in probs.argmax(axis=-1))
    topk_preds = set(int(x) for row in np.argsort(-probs, axis=-1)[:, :top_k] for x in row)

    top1_hits = sum(1 for gid in known_ids if gid in top1_preds)
    topk_hits = sum(1 for gid in known_ids if gid in topk_preds)
    mean_p = float(np.mean([max_probs[gid] for gid in known_ids]))

    return {
        "covered_glosses": float(len(known_ids)),
        "spot_top1_recall": float(top1_hits / len(known_ids)),
        "spot_topk_recall": float(topk_hits / len(known_ids)),
        "mean_target_prob": mean_p,
    }


class _IsolatedSignDataset(Dataset):
    def __init__(self, clips: list[dict[str, Any]], gloss_to_id: dict[str, int], *, max_frames: int = 45, train: bool = True) -> None:
        self.items = [(c["xy"], gloss_to_id[c["gloss"].upper()]) for c in clips if c.get("gloss", "").upper() in gloss_to_id]
        self.max_frames = max_frames
        self.train = train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        xy, label = self.items[idx]
        t_len = min(len(xy), self.max_frames)
        out = np.zeros((self.max_frames, 123, 2), dtype=np.float32)
        mask = np.zeros((self.max_frames,), dtype=np.bool_)
        clip = xy[:t_len].copy()
        if self.train:
            # Mild scale & jitter augmentation to generalize across signer proportions
            scale = np.float32(random.uniform(0.92, 1.08))
            clip = clip * scale + np.random.normal(0.0, 0.005, size=clip.shape).astype(np.float32)
        out[:t_len] = clip
        mask[:t_len] = True
        return torch.from_numpy(out), torch.from_numpy(mask), label


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train independent ASL-Citizen isolated-sign recognizer.")
    p.add_argument("--train-parquet", nargs="+", required=True)
    p.add_argument("--val-parquet", nargs="+", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--top-k-glosses", type=int, default=300, help="Keep the top-K most frequent ASL Citizen signs.")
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
    val_clips = load_parquet_clips(args.val_parquet)

    counts = Counter(c["gloss"].upper() for c in train_clips if c.get("gloss"))
    vocab = [g for g, _ in counts.most_common(args.top_k_glosses)]
    gloss_to_id = {g: i for i, g in enumerate(vocab)}

    tr_ds = _IsolatedSignDataset(train_clips, gloss_to_id, train=True)
    va_ds = _IsolatedSignDataset(val_clips, gloss_to_id, train=False)
    tr_loader = DataLoader(tr_ds, batch_size=min(args.batch_size, len(tr_ds)), shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=min(args.batch_size, len(va_ds)), shuffle=False)

    model = ASLCitizenSignRecognizer(num_classes=len(vocab)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    best_top1 = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xy, mask, y in tr_loader:
            xy, mask, y = xy.to(device), mask.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xy, mask), y, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            c1 = c5 = total = 0
            with torch.no_grad():
                for xy, mask, y in va_loader:
                    logits = model(xy.to(device), mask.to(device))
                    y = y.to(device)
                    c1 += int((logits.argmax(dim=-1) == y).sum())
                    k = min(5, logits.shape[-1])
                    top5 = logits.topk(k, dim=-1).indices
                    c5 += int((top5 == y.unsqueeze(-1)).any(dim=-1).sum())
                    total += len(y)
            top1 = c1 / max(total, 1)
            top5 = c5 / max(total, 1)
            print(f"Epoch {epoch:02d}/{args.epochs} | val top-1={top1:.2%} | top-5={top5:.2%} (n={total})", flush=True)
            if top1 > best_top1:
                best_top1 = top1
                torch.save(
                    {"vocab": vocab, "hidden_dim": model.hidden_dim, "state_dict": model.state_dict(), "val_top1": top1, "val_top5": top5},
                    args.output_dir / "asl_citizen_recognizer.pt",
                )

    (args.output_dir / "recognizer_summary.json").write_text(
        json.dumps({"num_classes": len(vocab), "best_val_top1": round(best_top1, 4)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
