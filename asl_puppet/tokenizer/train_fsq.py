"""Train the factored 6-part FSQ motion tokenizer and run Gate-0 Ceiling Test B.

Reads Parquet shards written by ``asl_puppet/data/extract_poses.py``, groups any auto-split by
BOTH video session (``video_id``) and normalized English sentence (preventing session or
multi-signer duplicate leakage across train/val), trains ``FactoredASLTokenizer``, logs explicit
wrist position + path-length + per-part MPJPE + palm-facing + NMM correlations against trivial
baselines (static mean, global mean, stride-interp oracle, majority palm), runs pre-registered
Gate-0 numeric checks, and exports paired ``ceiling_b_real.json`` / ``ceiling_b_fsq.json`` bundles
for side-by-side human inspection in ``asl_puppet/viewer/index.html``.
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
    build_gate_table_payload,
    check_ceiling_b_gates,
    compute_trivial_baselines,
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
            # Frame validity mask: exclude long-gap held frames (conf == 0.0) & extreme >1.0sw glitch spikes from loss
            valid_mask = np.ones((xy.shape[0],), dtype=np.bool_)
            if r.get("conf_f16") is not None:
                conf = np.frombuffer(r["conf_f16"], dtype=np.float16).reshape(shape[:2]).astype(np.float32)
                valid_mask &= (conf > 0.01).all(axis=1)
            if xy.shape[0] >= 2:
                jumps = np.linalg.norm(np.diff(xy, axis=0), axis=-1).max(axis=1)
                bad_j = jumps > 1.0
                if bad_j.any():
                    valid_mask[:-1] &= ~bad_j
                    valid_mask[1:] &= ~bad_j
            if not valid_mask.any():
                valid_mask[:] = True

            # Backward-compatible: older val_v2 shards stored How2Sign VIDEO_ID in `signer_id`
            vid = str(r.get("video_id") or r.get("signer_id") or "").strip()
            clips.append(
                {
                    "clip_id": r["clip_id"],
                    "split": r.get("split", ""),
                    "video_id": vid,
                    "english": r.get("english", ""),
                    "gloss": r.get("gloss", ""),
                    "nmm_tag": r.get("nmm_text_hint", "neutral"),
                    "fps": float(r.get("fps", 15.0)),
                    "xy": xy,
                    "valid_mask": valid_mask,
                }
            )
    return clips


def split_grouped_by_session_and_sentence(
    clips: list[dict[str, Any]], *, val_frac: float = 0.15, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group clips by BOTH recording session (video_id) and normalized English sentence via union-find.

    Guarantees zero recording-session overlap and zero duplicate-sentence overlap between train and val.
    """
    n = len(clips)
    if n <= 1:
        return clips, []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    seen_sent: dict[str, int] = {}
    seen_vid: dict[str, int] = {}
    for i, c in enumerate(clips):
        sk = _norm_sentence(c.get("english", ""))
        if sk:
            if sk in seen_sent:
                union(i, seen_sent[sk])
            else:
                seen_sent[sk] = i
        vk = str(c.get("video_id", "")).strip()
        if vk:
            if vk in seen_vid:
                union(i, seen_vid[vk])
            else:
                seen_vid[vk] = i

    components: dict[int, list[dict[str, Any]]] = {}
    for i, c in enumerate(clips):
        components.setdefault(find(i), []).append(c)

    # Sort deterministically by first clip_id in each component, then shuffle
    comp_list = sorted(components.values(), key=lambda grp: grp[0]["clip_id"])
    rng = random.Random(seed)
    rng.shuffle(comp_list)

    target_val = max(1, int(round(n * val_frac)))
    val_clips: list[dict[str, Any]] = []
    train_clips: list[dict[str, Any]] = []
    for grp in comp_list:
        if len(val_clips) < target_val and (len(train_clips) > 0 or len(comp_list) == 1 or len(val_clips) + len(grp) < n):
            val_clips.extend(grp)
        else:
            train_clips.extend(grp)

    # Edge case: if all clips belonged to a single giant connected component, fall back to sentence grouping
    if not train_clips or not val_clips:
        return split_grouped_by_sentence(clips, val_frac=val_frac, seed=seed)
    return train_clips, val_clips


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
        clip = self.clips[idx]
        xy = clip["xy"]
        t_len = xy.shape[0]
        v_mask = clip.get("valid_mask")
        if v_mask is None or len(v_mask) != t_len:
            v_mask = np.ones((t_len,), dtype=np.bool_)
        w = self.window_frames

        if t_len >= w:
            start = random.randint(0, t_len - w) if self.train else 0
            crop = xy[start : start + w]
            mask = v_mask[start : start + w].astype(np.bool_, copy=True)
        else:
            pad = w - t_len
            crop = np.concatenate([xy, np.repeat(xy[-1:], pad, axis=0)], axis=0)
            mask = np.zeros((w,), dtype=np.bool_)
            mask[:t_len] = v_mask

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
        # Verify compact Tekken-aligned ASCII round-trip string serialization too
        ascii_str = model.codes_to_text(codes)
        parsed_codes, syn = model.text_to_codes(ascii_str)
        if syn["valid_tuple_frac"] < 1.0 or syn["in_range_frac"] < 1.0:
            raise RuntimeError(f"ASCII round-trip corruption on {c['clip_id']}: {syn}")
        rec = model.decode_clip(parsed_codes, target_len=len(xy))
        reals.append(xy)
        recons.append(rec)
        codes_list.append(parsed_codes)

    metrics = evaluate_roundtrip_metrics(reals, recons, codes_list, model.config)
    return metrics, recons, codes_list


def format_gate_table_from_payload(payload: dict[str, Any]) -> str:
    """Render the full Ceiling Test B comparison table & gate verdict strictly from ``ceiling_b_gate_table.json``."""
    meta = payload.get("run_meta", {})
    lines = [
        "\n=== Ceiling Test B Gate Table (from ceiling_b_gate_table.json) ===",
        f"Run: best_epoch={meta.get('best_epoch')} | train={meta.get('train_clips')} ({meta.get('train_video_sessions')} vids) "
        f"| val={meta.get('val_clips')} ({meta.get('val_video_sessions')} vids) | prototype={meta.get('is_val_prototype')}",
        f"{'Metric':24s} | {'FSQ v3':>9s} | {'StaticClip':>10s} | {'GlobalMean':>10s} | {'Keep3rdFrm':>10s}",
        "-" * 74,
    ]
    for row in payload["comparison_table"]:
        k = row["metric"]
        if k == "palm_facing_acc":
            maj = row.get("majority_class", row["per_clip_static"])
            lines.append(
                f"{k:24s} | {row['fsq']:8.1%} | {maj:9.1%}* | {row['global_static']:9.1%} | {row['keep_every_3rd_frame']:9.1%}"
            )
        else:
            lines.append(
                f"{k:24s} | {row['fsq']:9.4f} | {row['per_clip_static']:10.4f} | "
                f"{row['global_static']:10.4f} | {row['keep_every_3rd_frame']:10.4f}"
            )
    lines.append("  (* majority-class palm baseline)")
    util = payload.get("codebook_utilization", {})
    if util:
        lines.append("  Codebook util: " + ", ".join(f"{k}={v:.1%}" for k, v in util.items()))

    gates = payload["gates"]
    lines.append(f"\n=== Frozen Pre-Registered Numeric Gates ({gates['passed_count']}/{gates['total_gates']}) ===")
    for name, c in gates["checks"].items():
        status = "PASS" if c["pass"] else "FAIL"
        lines.append(f"  [{status}] {name:22s}: {c['value']:.4f}  (target: {c['rule']})")
    lines.append(f"  Numeric verdict:       {'ALL PASS' if gates['all_numeric_gates_passed'] else 'FAILED'}")
    lines.append(f"  Human visual check:    {gates['human_visual_check_status']}")
    return "\n".join(lines)


def judge_gate_table_file(gate_table_path: Path) -> bool:
    """Load ``ceiling_b_gate_table.json``, print full table + verdicts, and return True iff all numeric gates pass."""
    payload = json.loads(gate_table_path.read_text(encoding="utf-8"))
    if payload.get("schema") != "asl_puppet.ceiling_b_gate_table.v1":
        raise ValueError(f"Unexpected gate table schema in {gate_table_path}: {payload.get('schema')}")
    print(format_gate_table_from_payload(payload), flush=True)
    return bool(payload["gates"]["all_numeric_gates_passed"])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FactoredASLTokenizer (6-part FSQ) and run/judge Ceiling Test B.")
    p.add_argument("--judge", type=Path, default=None, help="Judge an existing ceiling_b_gate_table.json file (no training).")
    p.add_argument("--train-parquet", nargs="+", default=None, help="Parquet file(s), dir(s), or globs.")
    p.add_argument("--val-parquet", nargs="*", default=None, help="Optional separate val Parquet path(s).")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--window-frames", type=int, default=90, help="Must be a multiple of stride (default 90 = 6s @ 15fps).")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-viewer-clips", type=int, default=30)
    p.add_argument("--git-commit", type=str, default="", help="Optional commit SHA override for standalone notebook runs.")
    return p.parse_args()


def _detect_git_commit() -> str:
    import subprocess

    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short=12", "HEAD"],
                cwd=Path(__file__).resolve().parent,
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def main() -> None:
    args = parse_args()
    if args.judge is not None:
        ok = judge_gate_table_file(args.judge)
        raise SystemExit(0 if ok else 1)

    if not args.train_parquet or args.output_dir is None:
        raise SystemExit("Pass --train-parquet and --output-dir for training, or --judge <ceiling_b_gate_table.json>.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_clips = load_parquet_clips(args.train_parquet)
    split_mode = "explicit_train_val"
    if args.val_parquet:
        val_clips = load_parquet_clips(args.val_parquet)
    else:
        split_mode = "auto_grouped_by_video_session_and_sentence"
        train_clips, val_clips = split_grouped_by_session_and_sentence(train_clips, val_frac=0.15, seed=args.seed)

    train_splits_seen = sorted({c.get("split", "") for c in train_clips if c.get("split")})
    is_val_prototype = (not args.val_parquet) and train_splits_seen == ["val"]

    n_train_vids = len({c["video_id"] for c in train_clips if c.get("video_id")})
    n_val_vids = len({c["video_id"] for c in val_clips if c.get("video_id")})
    print(
        f"FSQ v3 (6-part) training on {device}: {len(train_clips)} train clips ({n_train_vids} video sessions), "
        f"{len(val_clips)} val clips ({n_val_vids} video sessions) | mode={split_mode}",
        flush=True,
    )
    if is_val_prototype:
        print(
            "[NOTE] Prototype run on How2Sign val split only; retrain on extracted How2Sign train split "
            "before reporting final val/test numbers.",
            flush=True,
        )

    baselines = compute_trivial_baselines([c["xy"] for c in val_clips], stride=args.stride)
    print(
        f"Val baselines -> static_wrist={baselines['per_clip_static']['wrist_mpjpe']:.4f}, "
        f"static_head={baselines['per_clip_static']['head_mpjpe']:.4f}, "
        f"keep3rd_wrist={baselines['keep_every_3rd_frame']['wrist_mpjpe']:.4f}, "
        f"keep3rd_head={baselines['keep_every_3rd_frame']['head_mpjpe']:.4f}, "
        f"majority_palm={baselines['majority_palm_acc']:.1%}",
        flush=True,
    )

    cfg = FSQConfig(stride=args.stride, hidden_dim=args.hidden_dim)
    model = FactoredASLTokenizer(cfg).to(device)
    model.fit_norm_stats([c["xy"] for c in train_clips])
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model params: {n_params / 1e6:.2f}M | Codebooks: "
        + ", ".join(f"{k}={cfg.codebook_size(k)}" for k in PART_NAMES),
        flush=True,
    )

    win = (args.window_frames // args.stride) * args.stride
    ds = PoseWindowDataset(train_clips, window_frames=win, train=True)
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True, drop_last=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)

    best_score = math.inf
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
            # Composite checkpoint score: wrist + handshape + 1.5x head + 2x face (prevents silent regressions!)
            score = (
                metrics["wrist_mpjpe"]
                + hand_err
                + 1.5 * metrics["head_mpjpe"]
                + 2.0 * metrics["face_local_mpjpe"]
            )
            util_str = "/".join(f"{metrics[f'{k}_codebook_util']:.0%}" for k in PART_NAMES)
            print(
                f"Epoch {epoch:03d}/{args.epochs} | loss={ep_loss / max(n_steps, 1):.4f} "
                f"| wrist={metrics['wrist_mpjpe']:.4f} (path={metrics['wrist_path_ratio']:.2f} r={metrics['wrist_traj_corr']:.2f}) "
                f"| head={metrics['head_mpjpe']:.4f} (path={metrics['head_path_ratio']:.2f} r={metrics['head_traj_corr']:.2f}) "
                f"| lh={metrics['lhand_local_mpjpe']:.4f} rh={metrics['rhand_local_mpjpe']:.4f} face={metrics['face_local_mpjpe']:.4f} "
                f"| palm={metrics['palm_facing_acc']:.1%} yaw={metrics['nmm_head_yaw_corr']:.2f} "
                f"roll={metrics['nmm_head_roll_corr']:.2f} brow={metrics['nmm_brow_raise_corr']:.2f} "
                f"| util={util_str}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                torch.save(
                    {
                        "config": cfg.to_dict(),
                        "state_dict": model.state_dict(),
                        "val_metrics": metrics,
                        "epoch": epoch,
                    },
                    args.output_dir / "fsq_tokenizer.pt",
                )

    # Reload best checkpoint and export paired Real vs. FSQ Side-by-Side viewer JSONs
    ckpt = torch.load(args.output_dir / "fsq_tokenizer.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    final_metrics, recons, codes_list = evaluate_val_clips(model, val_clips)
    gates = check_ceiling_b_gates(final_metrics, baselines)

    real_entries, fsq_entries = [], []
    for c, rec, codes in list(zip(val_clips, recons, codes_list, strict=True))[: args.max_viewer_clips]:
        n_tok = len(codes["torso"])
        real_entries.append(_xy_to_viewer_entry(c, c["xy"], source="real-how2sign"))
        fsq_entries.append(
            _xy_to_viewer_entry(
                c,
                rec,
                source=f"fsq-v3-6part ({n_tok}x6 codes, 55 tok/s)",
                extra_gloss=f"{n_tok} steps (11 Tekken tok/step): " + model.codes_to_text(codes)[:84] + "...",
            )
        )

    (args.output_dir / "ceiling_b_real.json").write_text(json.dumps({"clips": real_entries}), encoding="utf-8")
    (args.output_dir / "ceiling_b_fsq.json").write_text(json.dumps({"clips": fsq_entries}), encoding="utf-8")

    run_meta = {
        "git_commit": args.git_commit.strip() or _detect_git_commit(),
        "best_epoch": ckpt["epoch"],
        "split_mode": split_mode,
        "is_val_prototype": is_val_prototype,
        "train_clips": len(train_clips),
        "val_clips": len(val_clips),
        "train_video_sessions": n_train_vids,
        "val_video_sessions": n_val_vids,
        "elapsed_sec": round(time.time() - t0, 1),
        "config": cfg.to_dict(),
    }
    gate_table_payload = build_gate_table_payload(
        metrics=final_metrics,
        baselines=baselines,
        gates=gates,
        run_meta=run_meta,
    )
    gate_table_path = args.output_dir / "ceiling_b_gate_table.json"
    gate_table_path.write_text(json.dumps(gate_table_payload, indent=2), encoding="utf-8")

    summary = {
        **run_meta,
        "val_metrics": {k: round(float(v), 5) for k, v in final_metrics.items()},
        "baselines": {
            "per_clip_static": {k: round(float(v), 5) for k, v in baselines["per_clip_static"].items()},
            "global_static": {k: round(float(v), 5) for k, v in baselines["global_static"].items()},
            "keep_every_3rd_frame": {k: round(float(v), 5) for k, v in baselines["keep_every_3rd_frame"].items()},
            "majority_palm_acc": round(float(baselines["majority_palm_acc"]), 5),
        },
        "gates": gates,
        "gate_table_file": str(gate_table_path.name),
    }
    (args.output_dir / "ceiling_b_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Judge strictly from the saved ceiling_b_gate_table.json file
    judge_gate_table_file(gate_table_path)


if __name__ == "__main__":
    main()
