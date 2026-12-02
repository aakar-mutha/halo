"""Train the factored per-part FSQ motion tokenizer and run Gate-0 Ceiling Test B.

Reads Parquet shards written by ``asl_puppet/data/extract_poses.py``, groups any auto-split by
normalized English text (preventing multi-signer duplicate leakage across train/val), trains
``FactoredASLTokenizer``, logs per-part MPJPE + palm-facing accuracy + facial NMM correlation +
codebook utilization %, and exports paired ``ceiling_b_real.json`` / ``ceiling_b_fsq.json`` bundles
for side-by-side inspection in ``asl_puppet/viewer/index.html``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset

from asl_puppet.data.pose_schema import (
    SLICE_FACE,
    SLICE_LHAND,
    SLICE_RHAND,
    compute_palm_facing,
    extract_facial_nmm,
)
from asl_puppet.tokenizer.fsq_tokenizer import (
    PART_NAMES,
    FSQConfig,
    FactoredASLTokenizer,
    evaluate_roundtrip_metrics,
)

_WS_RE = re.compile(r"\s+")


def _norm_sentence(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


def load_parquet_clips(paths: list[str]) -> list[dict[str, Any]]:
    resolved: list[Path] = []
    for p in paths:
        matches = sorted(glob.glob(p))
        if matches:
            for m in matches:
                mp = Path(m)
                if mp.is_dir():
                    resolved.extend(sorted(mp.glob("*.parquet")))
                else:
                    resolved.append(mp)
        else:
            mp = Path(p)
            if mp.is_dir():
                resolved.extend(sorted(mp.glob("*.parquet")))
            elif mp.exists():
                resolved.append(mp)

    if not resolved:
        raise FileNotFoundError(f"No parquet files found for: {paths}")

    clips: list[dict[str, Any]] = []
    for fp in resolved:
        tbl = pq.read_table(fp)
        for r in tbl.to_pylist():
            shape = tuple(r["xy_shape"])
            xy = np.frombuffer(r["xy_f16"], dtype=np.float16).reshape(shape).astype(np.float32)
            if xy.shape[0] < 6 or not np.isfinite(xy).all():
                continue
            clips.append(
                {
                    "clip_id": r["clip_id"],
                    "english": r.get("english", ""),
                    "gloss": r.get("gloss", ""),
                    "nmm_tag": r.get("nmm_text_hint", "neutral"),
                    "fps": float(r.get("fps", 15.0)),
                    "xy": xy,
                }
            )
    return clips


def split_grouped_by_sentence(
    clips: list[dict[str, Any]], *, val_frac: float = 0.15, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group clips by normalized English sentence so multi-signer duplicates never cross train/val."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for c in clips:
        key = _norm_sentence(c["english"]) or c["clip_id"]
        groups.setdefault(key, []).append(c)

    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_frac)))
    val_keys = set(keys[:n_val])

    train_clips, val_clips = [], []
    for k in keys:
        (val_clips if k in val_keys else train_clips).extend(groups[k])
    return train_clips, val_clips


class PoseWindowDataset(Dataset):
    """Samples fixed-window crops (with padding masks for shorter clips) for fast batched 1D-CNN training."""

    def __init__(self, clips: list[dict[str, Any]], *, window_frames: int = 90, train: bool = True) -> None:
        self.clips = clips
        self.window_frames = window_frames
        self.train = train

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        xy = self.clips[idx]["xy"]
        t_len = xy.shape[0]
        w = self.window_frames

        if t_len >= w:
            start = random.randint(0, t_len - w) if self.train else 0
            crop = xy[start : start + w]
            mask = np.ones((w,), dtype=np.bool_)
        else:
            pad = w - t_len
            crop = np.concatenate([xy, np.repeat(xy[-1:], pad, axis=0)], axis=0)
            mask = np.zeros((w,), dtype=np.bool_)
            mask[:t_len] = True

        return torch.from_numpy(crop.astype(np.float32)), torch.from_numpy(mask)


def _xy_to_viewer_entry(clip_meta: dict[str, Any], xy: np.ndarray, *, source: str, extra_gloss: str = "") -> dict[str, Any]:
    palm = compute_palm_facing(xy[:, SLICE_LHAND], xy[:, SLICE_RHAND])
    nmm = extract_facial_nmm(xy[:, SLICE_FACE])
    return {
        "id": clip_meta["clip_id"],
        "source": source,
        "fps": clip_meta["fps"],
        "english": clip_meta["english"],
        "gloss": extra_gloss or clip_meta["gloss"],
        "nmm_tag": clip_meta["nmm_tag"],
        "stats": {
            "num_frames": int(xy.shape[0]),
            "duration_sec": round(xy.shape[0] / max(clip_meta["fps"], 1.0), 2),
        },
        "xy": np.round(xy, 4).tolist(),
        "palm_facing": np.round(palm, 3).tolist(),
        "nmm": {k: np.round(v, 4).tolist() for k, v in nmm.items()},
    }


@torch.no_grad()
def evaluate_val_clips(
    model: FactoredASLTokenizer, val_clips: list[dict[str, Any]]
) -> tuple[dict[str, float], list[np.ndarray], list[dict[str, np.ndarray]]]:
    model.eval()
    reals, recons, codes_list = [], [], []
    for c in val_clips:
        xy = c["xy"]
        codes = model.encode_clip(xy)
        # Verify ASCII round-trip string serialization too
        ascii_str = model.codes_to_text(codes)
        parsed_codes, _ = model.text_to_codes(ascii_str)
        rec = model.decode_clip(parsed_codes, target_len=len(xy))
        reals.append(xy)
        recons.append(rec)
        codes_list.append(parsed_codes)

    metrics = evaluate_roundtrip_metrics(reals, recons, codes_list, model.config)
    return metrics, recons, codes_list


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FactoredASLTokenizer (FSQ) and run Ceiling Test B.")
    p.add_argument("--train-parquet", nargs="+", required=True, help="Parquet file(s), dir(s), or globs.")
    p.add_argument("--val-parquet", nargs="*", default=None, help="Optional separate val Parquet path(s).")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--window-frames", type=int, default=90, help="Must be a multiple of stride (default 90 = 6s @ 15fps).")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-viewer-clips", type=int, default=30)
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

    print(f"FSQ Tokenizer training on {device}: {len(train_clips)} train clips, {len(val_clips)} val clips", flush=True)

    cfg = FSQConfig(stride=args.stride, hidden_dim=args.hidden_dim)
    model = FactoredASLTokenizer(cfg).to(device)
    model.fit_norm_stats([c["xy"] for c in train_clips])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params / 1e6:.2f}M | Codebooks: " + ", ".join(f"{k}={cfg.codebook_size(k)}" for k in PART_NAMES), flush=True)

    win = (args.window_frames // args.stride) * args.stride
    ds = PoseWindowDataset(train_clips, window_frames=win, train=True)
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True, drop_last=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)

    best_hand_err = math.inf
    best_metrics: dict[str, float] = {}
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for batch_xy, batch_mask in loader:
            batch_xy = batch_xy.to(device)
            batch_mask = batch_mask.to(device)
            opt.zero_grad(set_to_none=True)
            _, tgt_parts, rec_parts, _ = model(batch_xy)
            loss, _ = model.compute_loss(tgt_parts, rec_parts, mask=batch_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.detach().cpu())
            n_steps += 1
        sched.step()

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            metrics, _, _ = evaluate_val_clips(model, val_clips)
            hand_err = 0.5 * (metrics["lhand_local_mpjpe"] + metrics["rhand_local_mpjpe"])
            print(
                f"Epoch {epoch:03d}/{args.epochs} | train_loss={ep_loss / max(n_steps, 1):.4f} "
                f"| body={metrics['body_mpjpe']:.4f} lh={metrics['lhand_local_mpjpe']:.4f} rh={metrics['rhand_local_mpjpe']:.4f} "
                f"face={metrics['face_local_mpjpe']:.4f} | palm_acc={metrics['palm_facing_acc']:.1%} "
                f"| yaw_r={metrics['nmm_head_yaw_corr']:.2f} brow_r={metrics['nmm_brow_raise_corr']:.2f} "
                f"| util(B/L/R/F)={metrics['body_codebook_util']:.0%}/{metrics['lhand_codebook_util']:.0%}/"
                f"{metrics['rhand_codebook_util']:.0%}/{metrics['face_codebook_util']:.0%}",
                flush=True,
            )
            if hand_err < best_hand_err:
                best_hand_err = hand_err
                best_metrics = metrics
                torch.save(
                    {"config": cfg.to_dict(), "state_dict": model.state_dict(), "val_metrics": metrics, "epoch": epoch},
                    args.output_dir / "fsq_tokenizer.pt",
                )

    # Reload best checkpoint and export paired Real vs. FSQ Side-by-Side viewer JSONs
    ckpt = torch.load(args.output_dir / "fsq_tokenizer.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    final_metrics, recons, codes_list = evaluate_val_clips(model, val_clips)

    real_entries, fsq_entries = [], []
    for c, rec, codes in list(zip(val_clips, recons, codes_list, strict=True))[: args.max_viewer_clips]:
        n_tok = len(codes["body"])
        real_entries.append(_xy_to_viewer_entry(c, c["xy"], source="real-how2sign"))
        fsq_entries.append(
            _xy_to_viewer_entry(
                c,
                rec,
                source=f"fsq-roundtrip ({n_tok}x4 codes)",
                extra_gloss=f"{n_tok} steps ({n_tok * 4} ASCII codes): " + model.codes_to_text(codes)[:80] + "...",
            )
        )

    (args.output_dir / "ceiling_b_real.json").write_text(json.dumps({"clips": real_entries}), encoding="utf-8")
    (args.output_dir / "ceiling_b_fsq.json").write_text(json.dumps({"clips": fsq_entries}), encoding="utf-8")
    summary = {
        "best_epoch": ckpt["epoch"],
        "train_clips": len(train_clips),
        "val_clips": len(val_clips),
        "elapsed_sec": round(time.time() - t0, 1),
        "config": cfg.to_dict(),
        "val_metrics": {k: round(float(v), 5) for k, v in final_metrics.items()},
    }
    (args.output_dir / "ceiling_b_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nCeiling Test B Summary:\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
