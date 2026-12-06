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

from asl_puppet.data.pose_schema import (
    IDX_LWRIST,
    IDX_NOSE,
    IDX_RWRIST,
    SLICE_FACE,
    SLICE_LHAND,
    SLICE_RHAND,
)
from asl_puppet.tokenizer.fsq_tokenizer import split_canonical_parts
from asl_puppet.tokenizer.train_fsq import load_parquet_clips

# Exact left<->right symmetry permutation for 123-pt canonical poses
_BODY_MIRROR_PERM = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11], dtype=np.int64)
_FACE68_MIRROR_PERM = np.array(
    list(range(16, -1, -1))                      # jaw 0..16 reversed
    + [26, 25, 24, 23, 22, 21, 20, 19, 18, 17]   # brows swapped
    + [27, 28, 29, 30, 35, 34, 33, 32, 31]       # nose bridge + nostrils
    + [45, 44, 43, 42, 47, 46, 39, 38, 37, 36, 41, 40]  # eyes swapped
    + [54, 53, 52, 51, 50, 49, 48, 59, 58, 57, 56, 55]  # outer lip
    + [64, 63, 62, 61, 60, 67, 66, 65],          # inner lip
    dtype=np.int64,
)


def mirror_canonical_pose(xy: np.ndarray) -> np.ndarray:
    """Exact horizontal L<->R mirror of canonical [..., 123, 2] pose (makes recognizer handedness-invariant!)."""
    out = xy.copy()
    out[..., 0] = -out[..., 0]
    body = out[..., :13, :][..., _BODY_MIRROR_PERM, :]
    lhand = out[..., SLICE_RHAND, :].copy()
    rhand = out[..., SLICE_LHAND, :].copy()
    face = out[..., SLICE_FACE, :][..., _FACE68_MIRROR_PERM, :]
    return np.concatenate([body, lhand, rhand, face], axis=-2).astype(np.float32)


def canonical_to_stokoe_features(xy: torch.Tensor) -> torch.Tensor:
    """Enriched Stokoe biomechanical features [B, T, 532]: factored pos+vel + location anchors + finger flexion/pinch + palm."""
    base = canonical_to_kinematic_features(xy)  # [B, T, 484]

    # 1. Anatomical location anchor vectors (wrist relative to nose, chin, and inter-wrist vector): 10 dims
    lw = xy[..., IDX_LWRIST, :]
    rw = xy[..., IDX_RWRIST, :]
    nose = xy[..., IDX_NOSE, :]
    chin = xy[..., 55 + 8, :]
    anchors = torch.cat([lw - nose, rw - nose, lw - chin, rw - chin, lw - rw], dim=-1)  # [B, T, 10]
    anchor_dists = torch.stack(
        [
            torch.linalg.norm(lw - nose, dim=-1),
            torch.linalg.norm(rw - nose, dim=-1),
            torch.linalg.norm(lw - chin, dim=-1),
            torch.linalg.norm(rw - chin, dim=-1),
            torch.linalg.norm(lw - rw, dim=-1),
        ],
        dim=-1,
    )  # [B, T, 5]

    # 2. Explicit handshape flexion, pinch, spread & 2D palm normal for both hands: 16 dims x 2 = 32 dims
    def _hand_stokoe(h: torch.Tensor, sign: float) -> torch.Tensor:
        loc = h - h[..., 0:1, :]
        palm = torch.linalg.norm(loc[..., 9, :], dim=-1).clamp_min(1e-3)
        # 5 tip extensions relative to wrist / palm
        tips = [4, 8, 12, 16, 20]
        exts = [torch.linalg.norm(loc[..., ti, :], dim=-1) / palm for ti in tips]
        # 4 thumb-to-finger pinch distances / palm
        pinches = [torch.linalg.norm(loc[..., 4, :] - loc[..., ti, :], dim=-1) / palm for ti in (8, 12, 16, 20)]
        # 3 adjacent fingertip spreads / palm
        spreads = [torch.linalg.norm(loc[..., a, :] - loc[..., b, :], dim=-1) / palm for a, b in ((8, 12), (12, 16), (16, 20))]
        # 3 tip-to-MCP curl ratios (index, middle, ring)
        curls = [torch.linalg.norm(loc[..., t, :] - loc[..., m, :], dim=-1) / palm for t, m in ((8, 5), (12, 9), (16, 13))]
        # 2D palm-facing cross normal
        vi = loc[..., 5, :]
        vp = loc[..., 17, :]
        cross = (vi[..., 0] * vp[..., 1] - vi[..., 1] * vp[..., 0]) / (
            torch.linalg.norm(vi, dim=-1) * torch.linalg.norm(vp, dim=-1) + 1e-5
        )
        pf = torch.clamp(sign * cross, -1.0, 1.0)
        return torch.stack([*exts, *pinches, *spreads, *curls, pf], dim=-1)  # [B, T, 16]

    lh_f = _hand_stokoe(xy[..., SLICE_LHAND, :], sign=-1.0)
    rh_f = _hand_stokoe(xy[..., SLICE_RHAND, :], sign=+1.0)

    # 3. Hand speed scalar ratio (1 dim) -> total extra = 10 + 5 + 32 + 1 = 48 -> 484 + 48 = 532 dims
    w_speed = torch.zeros((*xy.shape[:2], 1), device=xy.device, dtype=xy.dtype)
    if xy.shape[1] >= 2:
        w_speed[:, 1:, 0] = torch.linalg.norm(lw[:, 1:] - lw[:, :-1], dim=-1) + torch.linalg.norm(
            rw[:, 1:] - rw[:, :-1], dim=-1
        )
    return torch.cat([base, anchors, anchor_dists, lh_f, rh_f, w_speed], dim=-1)


class ASLCitizenSignRecognizerV2(nn.Module):
    """High-accuracy Stokoe-feature + Multi-Scale Conv + Transformer Sign Recognizer (linear or cosine head)."""

    def __init__(
        self,
        num_classes: int,
        *,
        hidden_dim: int = 384,
        dropout: float = 0.20,
        use_cosine: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.use_cosine = use_cosine
        self.in_norm = nn.LayerNorm(532)
        self.stem_k3 = nn.Conv1d(532, hidden_dim // 2, kernel_size=3, padding=1)
        self.stem_k5 = nn.Conv1d(532, hidden_dim // 2, kernel_size=5, padding=2)
        self.blocks = nn.Sequential(
            _TemporalResBlock(hidden_dim, dropout=dropout),
            _TemporalResBlock(hidden_dim, dropout=dropout),
            _TemporalResBlock(hidden_dim, dropout=dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=6,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_pool = nn.Linear(hidden_dim, 2)
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        if use_cosine:
            self.weight = nn.Parameter(torch.empty(num_classes, hidden_dim))
            nn.init.xavier_uniform_(self.weight)
            self.logit_scale = nn.Parameter(torch.tensor(16.0))
            self.head = None
        else:
            self.weight = None
            self.logit_scale = None
            self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, xy: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        feats = self.in_norm(canonical_to_stokoe_features(xy))  # [B, T, 532]
        ft = feats.transpose(1, 2)
        h = torch.cat([self.stem_k3(ft), self.stem_k5(ft)], dim=1)
        h = self.blocks(h).transpose(1, 2)  # [B, T, H]
        key_pad = (~mask) if mask is not None else None
        h = self.transformer(h, src_key_padding_mask=key_pad)

        attn_logits = self.attn_pool(h)  # [B, T, 2]
        if mask is not None:
            attn_logits = attn_logits.masked_fill(~mask.unsqueeze(-1), -1e9)
        w = torch.softmax(attn_logits, dim=1)
        p0 = (h * w[..., 0:1]).sum(dim=1)
        p1 = (h * w[..., 1:2]).sum(dim=1)
        raw_emb = self.proj(torch.cat([p0, p1], dim=-1))
        if self.use_cosine and self.weight is not None and self.logit_scale is not None:
            emb = F.normalize(raw_emb, dim=-1)
            w_norm = F.normalize(self.weight, dim=-1)
            scale = self.logit_scale.clamp(4.0, 32.0)
            return scale * (emb @ w_norm.T)
        assert self.head is not None
        return self.head(raw_emb)


class ASLCitizenSignRecognizerV3(nn.Module):
    """Proven 1D-ResNet + Multi-Scale Conv + 532-dim Stokoe Features + Dual Attention Pooling (scales cleanly to 2,731 classes)."""

    def __init__(self, num_classes: int, *, hidden_dim: int = 512, dropout: float = 0.25) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.in_norm = nn.LayerNorm(532)
        self.stem_k3 = nn.Conv1d(532, hidden_dim // 2, kernel_size=3, padding=1)
        self.stem_k5 = nn.Conv1d(532, hidden_dim // 2, kernel_size=5, padding=2)
        self.blocks = nn.Sequential(
            _TemporalResBlock(hidden_dim, dropout=dropout),
            _TemporalResBlock(hidden_dim, dropout=dropout),
            _TemporalResBlock(hidden_dim, dropout=dropout),
            _TemporalResBlock(hidden_dim, dropout=dropout),
        )
        self.attn_pool = nn.Linear(hidden_dim, 2)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, xy: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        feats = self.in_norm(canonical_to_stokoe_features(xy))  # [B, T, 532]
        ft = feats.transpose(1, 2)
        h = torch.cat([self.stem_k3(ft), self.stem_k5(ft)], dim=1)
        h = self.blocks(h).transpose(1, 2)  # [B, T, H]
        attn_logits = self.attn_pool(h)  # [B, T, 2]
        if mask is not None:
            attn_logits = attn_logits.masked_fill(~mask.unsqueeze(-1), -1e9)
        w = torch.softmax(attn_logits, dim=1)
        p0 = (h * w[..., 0:1]).sum(dim=1)
        p1 = (h * w[..., 1:2]).sum(dim=1)
        return self.head(torch.cat([p0, p1], dim=-1))


def load_recognizer_checkpoint(ckpt_path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, list[str], dict[str, Any]]:
    """Load v1, v2, or v3 recognizer checkpoint cleanly."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    vocab: list[str] = ckpt["vocab"]
    arch = ckpt.get("arch", "v1")
    hdim = int(ckpt.get("hidden_dim", 512 if arch == "v3" else (384 if arch == "v2" else 256)))
    if arch == "v3":
        model: nn.Module = ASLCitizenSignRecognizerV3(num_classes=len(vocab), hidden_dim=hdim).to(device).eval()
    elif arch == "v2":
        use_cosine = bool(ckpt.get("use_cosine", "weight" in ckpt["state_dict"]))
        model = ASLCitizenSignRecognizerV2(
            num_classes=len(vocab), hidden_dim=hdim, use_cosine=use_cosine
        ).to(device).eval()
    else:
        model = ASLCitizenSignRecognizer(num_classes=len(vocab), hidden_dim=hdim).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    return model, vocab, ckpt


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
