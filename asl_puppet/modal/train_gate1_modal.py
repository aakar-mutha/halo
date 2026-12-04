"""Modal Gate-1 training app (deployed on ``am13480``):
1. Final FSQ v5 tokenizer trained on ALL 30,949 How2Sign ``train_v2`` clips (strictly deduped
   against ``val_v2`` and ``test_v2``), evaluated with the 13 frozen numeric gates on both
   ``val_v2`` and ``test_v2``, uploaded to ``iamaakar/asl/tokenizer/fsq_v5_full``.
2. Contrastive Text-to-Motion R-Precision dual encoder trained on deduped ``train_v2`` +
   ``test_v2`` Retrieval Floor baseline, uploaded to ``iamaakar/asl/eval/``.

Deploy & spawn (survives laptop sleep):
  modal deploy asl_puppet/modal/train_gate1_modal.py
  python -c "import modal; print(modal.Function.from_name('asl-puppet-gate1-train', 'train_fsq_full').spawn().object_id)"
  python -c "import modal; print(modal.Function.from_name('asl-puppet-gate1-train', 'train_r_precision_and_baselines').spawn().object_id)"
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-gate1-train"
DEFAULT_HF_REPO = "iamaakar/asl"

app = modal.App(APP_NAME)
hf_secret = modal.Secret.from_name("huggingface-secret")
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "scipy",
        "pyarrow",
        "huggingface_hub",
    )
    .env({"PYTHONPATH": "/root"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

_WS_RE = re.compile(r"\s+")


def _norm_en(text: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9\s\?']", "", (text or "").lower())).strip()


def _get_hf_token() -> str:
    tok = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or ""
    ).strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")
    return tok


def _download_splits(repo_id: str, splits: tuple[str, ...]) -> dict[str, Path]:
    from huggingface_hub import snapshot_download

    patterns = [f"how2sign/{sp}/*.parquet" for sp in splits]
    t0 = time.time()
    root = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=patterns,
            token=_get_hf_token(),
        )
    )
    print(f"[hf] Downloaded {splits} from {repo_id} in {time.time() - t0:.1f}s -> {root}", flush=True)
    return {sp: root / "how2sign" / sp for sp in splits}


def _dedup_train_against_eval(
    train_clips: list[dict[str, Any]],
    val_clips: list[dict[str, Any]],
    test_clips: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Remove any train clip whose normalized English sentence or video_id overlaps val/test."""
    eval_sents = {_norm_en(c.get("english", "")) for c in val_clips + test_clips if _norm_en(c.get("english", ""))}
    eval_vids = {c.get("video_id", "") for c in val_clips + test_clips if c.get("video_id", "")}
    clean = []
    dropped = 0
    for c in train_clips:
        s = _norm_en(c.get("english", ""))
        v = c.get("video_id", "")
        if (s and s in eval_sents) or (v and v in eval_vids):
            dropped += 1
            continue
        clean.append(c)
    return clean, dropped


@app.function(
    image=train_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=10800,
    secrets=[hf_secret],
)
def train_fsq_full(
    repo_id: str = DEFAULT_HF_REPO,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 3e-4,
    seed: int = 42,
    git_commit: str = "2c0ea197b2c8",
    repo_subdir: str = "tokenizer/fsq_v5_full",
) -> dict[str, Any]:
    """Train final 6-part FSQ v5 on full deduped How2Sign train_v2 and judge on val_v2 + test_v2."""
    import math
    import random

    import numpy as np
    import torch
    from huggingface_hub import HfApi
    from torch.utils.data import DataLoader

    from asl_puppet.tokenizer.fsq_tokenizer import (
        PART_NAMES,
        FSQConfig,
        FactoredASLTokenizer,
        build_gate_table_payload,
        check_ceiling_b_gates,
        compute_trivial_baselines,
    )
    from asl_puppet.tokenizer.train_fsq import (
        PoseWindowDataset,
        _xy_to_viewer_entry,
        evaluate_val_clips,
        judge_gate_table_file,
        load_parquet_clips,
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")

    dirs = _download_splits(repo_id, ("train_v2", "val_v2", "test_v2"))
    train_raw = load_parquet_clips([str(dirs["train_v2"])])
    val_clips = load_parquet_clips([str(dirs["val_v2"])])
    test_clips = load_parquet_clips([str(dirs["test_v2"])])
    train_clips, n_dropped = _dedup_train_against_eval(train_raw, val_clips, test_clips)

    n_train_vids = len({c["video_id"] for c in train_clips if c.get("video_id")})
    n_val_vids = len({c["video_id"] for c in val_clips if c.get("video_id")})
    n_test_vids = len({c["video_id"] for c in test_clips if c.get("video_id")})
    print(
        f"[fsq_v5_full] train={len(train_clips)} (dropped {n_dropped} eval-overlap clips, {n_train_vids} sessions) | "
        f"val={len(val_clips)} ({n_val_vids} sessions) | test={len(test_clips)} ({n_test_vids} sessions)",
        flush=True,
    )

    val_baselines = compute_trivial_baselines([c["xy"] for c in val_clips], stride=3)
    test_baselines = compute_trivial_baselines([c["xy"] for c in test_clips], stride=3)

    cfg = FSQConfig(stride=3, hidden_dim=192)
    model = FactoredASLTokenizer(cfg).to(device)
    model.fit_norm_stats([c["xy"] for c in train_clips])

    out_dir = Path("/tmp/fsq_v5_full")
    out_dir.mkdir(parents=True, exist_ok=True)

    win = 48
    ds = PoseWindowDataset(train_clips, window_frames=win, train=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

    best_score = math.inf
    best_epoch = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for batch_xy, batch_mask in loader:
            batch_xy = batch_xy.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            _, tgt_parts, rec_parts, _ = model(batch_xy)
            loss, _ = model.compute_loss(tgt_parts, rec_parts, mask=batch_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.detach().cpu())
            n_steps += 1
        sched.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            metrics, _, _ = evaluate_val_clips(model, val_clips)
            hand_err = 0.5 * (metrics["lhand_local_mpjpe"] + metrics["rhand_local_mpjpe"])
            score = (
                metrics["wrist_mpjpe"]
                + hand_err
                + 1.5 * metrics["head_mpjpe"]
                + 2.0 * metrics["face_local_mpjpe"]
            )
            util_str = "/".join(f"{metrics[f'{k}_codebook_util']:.0%}" for k in PART_NAMES)
            print(
                f"Epoch {epoch:03d}/{epochs} ({time.time() - t0:.0f}s) | loss={ep_loss / max(n_steps, 1):.4f} "
                f"| wrist={metrics['wrist_mpjpe']:.4f} (path={metrics['wrist_path_ratio']:.2f} r={metrics['wrist_traj_corr']:.2f}) "
                f"| head={metrics['head_mpjpe']:.4f} (r={metrics['head_traj_corr']:.2f}) "
                f"| lh={metrics['lhand_local_mpjpe']:.4f} rh={metrics['rhand_local_mpjpe']:.4f} face={metrics['face_local_mpjpe']:.4f} "
                f"| palm={metrics['palm_facing_acc']:.1%} yaw={metrics['nmm_head_yaw_corr']:.2f} "
                f"roll={metrics['nmm_head_roll_corr']:.2f} brow={metrics['nmm_brow_raise_corr']:.2f} "
                f"| util={util_str}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_epoch = epoch
                torch.save(
                    {
                        "config": cfg.to_dict(),
                        "state_dict": model.state_dict(),
                        "val_metrics": metrics,
                        "epoch": epoch,
                    },
                    out_dir / "fsq_tokenizer.pt",
                )

    ckpt = torch.load(out_dir / "fsq_tokenizer.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    val_metrics, val_recons, val_codes = evaluate_val_clips(model, val_clips)
    val_gates = check_ceiling_b_gates(val_metrics, val_baselines)
    test_metrics, test_recons, test_codes = evaluate_val_clips(model, test_clips)
    test_gates = check_ceiling_b_gates(test_metrics, test_baselines)

    # Export 30 unseen test_v2 clips for side-by-side D3 viewer inspection
    real_entries, fsq_entries = [], []
    for c, rec, codes in list(zip(test_clips, test_recons, test_codes, strict=True))[:30]:
        n_tok = len(codes["torso"])
        real_entries.append(_xy_to_viewer_entry(c, c["xy"], source="real-how2sign-test"))
        fsq_entries.append(
            _xy_to_viewer_entry(
                c,
                rec,
                source=f"fsq-v5-full ({n_tok}x6 codes, 55 tok/s)",
                extra_gloss=f"{n_tok} steps (11 Tekken tok/step): " + model.codes_to_text(codes)[:84] + "...",
            )
        )
    (out_dir / "ceiling_b_real_test30.json").write_text(json.dumps({"clips": real_entries}), encoding="utf-8")
    (out_dir / "ceiling_b_fsq_test30.json").write_text(json.dumps({"clips": fsq_entries}), encoding="utf-8")

    elapsed = round(time.time() - t0, 1)
    val_meta = {
        "git_commit": git_commit,
        "best_epoch": best_epoch,
        "split_mode": "explicit_train_val_deduped",
        "is_val_prototype": False,
        "train_clips": len(train_clips),
        "train_dropped_overlap": n_dropped,
        "val_clips": len(val_clips),
        "train_video_sessions": n_train_vids,
        "val_video_sessions": n_val_vids,
        "elapsed_sec": elapsed,
        "config": cfg.to_dict(),
    }
    test_meta = {
        **val_meta,
        "eval_split": "test_v2",
        "val_clips": len(test_clips),
        "val_video_sessions": n_test_vids,
    }

    val_table = build_gate_table_payload(metrics=val_metrics, baselines=val_baselines, gates=val_gates, run_meta=val_meta)
    test_table = build_gate_table_payload(metrics=test_metrics, baselines=test_baselines, gates=test_gates, run_meta=test_meta)
    val_table_path = out_dir / "ceiling_b_gate_table.json"
    test_table_path = out_dir / "ceiling_b_gate_table_test.json"
    val_table_path.write_text(json.dumps(val_table, indent=2), encoding="utf-8")
    test_table_path.write_text(json.dumps(test_table, indent=2), encoding="utf-8")

    val_pass = judge_gate_table_file(val_table_path)
    test_pass = judge_gate_table_file(test_table_path)

    summary = {
        "best_epoch": best_epoch,
        "elapsed_sec": elapsed,
        "train_clips": len(train_clips),
        "train_dropped_overlap": n_dropped,
        "val_clips": len(val_clips),
        "test_clips": len(test_clips),
        "val_all_pass": val_pass,
        "test_all_pass": test_pass,
        "val_metrics": {k: round(float(v), 5) for k, v in val_metrics.items()},
        "test_metrics": {k: round(float(v), 5) for k, v in test_metrics.items()},
    }
    (out_dir / "ceiling_b_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    api = HfApi(token=_get_hf_token())
    api.upload_folder(
        folder_path=str(out_dir),
        path_in_repo=repo_subdir,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Upload final FSQ v5 trained on {len(train_clips)} train_v2 clips (val_pass={val_pass}, test_pass={test_pass})",
    )
    print(f"[fsq_v5_full] Uploaded to {repo_id}/{repo_subdir} | val_pass={val_pass} test_pass={test_pass}", flush=True)
    return summary


@app.function(
    image=train_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=10800,
    secrets=[hf_secret],
)
def train_r_precision_and_baselines(
    repo_id: str = DEFAULT_HF_REPO,
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
    retrieval_eval_clips: int = 500,
) -> dict[str, Any]:
    """Train contrastive Text-to-Motion R-Precision dual encoder & record test_v2 Retrieval Floor."""
    import random

    import numpy as np
    import torch
    from huggingface_hub import HfApi
    from torch.utils.data import DataLoader

    from asl_puppet.eval.metrics import aggregate_metrics, compute_clip_pose_metrics
    from asl_puppet.eval.r_precision import TextMotionDualEncoder, _PairedTextMotionDataset, compute_r_precision
    from asl_puppet.eval.retrieval_baseline import RetrievalFloor
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")

    dirs = _download_splits(repo_id, ("train_v2", "val_v2", "test_v2"))
    train_raw = load_parquet_clips([str(dirs["train_v2"])])
    val_clips = load_parquet_clips([str(dirs["val_v2"])])
    test_clips = load_parquet_clips([str(dirs["test_v2"])])
    train_clips, n_dropped = _dedup_train_against_eval(train_raw, val_clips, test_clips)
    print(
        f"[r_precision] train={len(train_clips)} (dropped {n_dropped}) | val={len(val_clips)} | test={len(test_clips)}",
        flush=True,
    )

    out_dir = Path("/tmp/eval_gate1")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train R-Precision dual encoder
    ds = _PairedTextMotionDataset(train_clips)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    model = TextMotionDualEncoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_r1 = -1.0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for xy, xym, ids, tm in loader:
            opt.zero_grad(set_to_none=True)
            loss = model.contrastive_loss(
                xy.to(device, non_blocking=True),
                xym.to(device, non_blocking=True),
                ids.to(device, non_blocking=True),
                tm.to(device, non_blocking=True),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            res = compute_r_precision(
                model,
                [c["english"] for c in val_clips],
                [c["xy"] for c in val_clips],
                batch_size=32,
            )
            print(
                f"[r_precision] Epoch {epoch:02d}/{epochs} ({time.time() - t0:.0f}s) | "
                f"val R@1={res['r_precision_top1']:.2%} R@3={res['r_precision_top3']:.2%} cos={res['matching_cosine']:.3f}",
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
                        "train_clips": len(train_clips),
                        "epoch": epoch,
                    },
                    out_dir / "r_precision_encoder.pt",
                )

    ckpt = torch.load(out_dir / "r_precision_encoder.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_real_rp = compute_r_precision(
        model,
        [c["english"] for c in test_clips],
        [c["xy"] for c in test_clips],
        batch_size=32,
    )
    print(f"[r_precision] TEST REAL: {test_real_rp}", flush=True)

    # 2. Retrieval Floor baseline on test_v2 (deterministic subset or full)
    rf = RetrievalFloor().fit(train_clips)
    eval_subset = test_clips[:retrieval_eval_clips] if retrieval_eval_clips > 0 else test_clips
    ret_xys = []
    ret_sims = []
    per_clip = []
    for c in eval_subset:
        nn_clip, sim = rf.retrieve(c["english"], exclude_clip_id=c["clip_id"])
        ret_xys.append(nn_clip["xy"])
        ret_sims.append(sim)
        per_clip.append(
            compute_clip_pose_metrics(
                nn_clip["xy"],
                c["xy"],
                fps=float(c.get("fps", 15.0)),
                nmm_hint=str(c.get("nmm_text_hint", "neutral")),
            )
        )
    ret_pose = aggregate_metrics(per_clip)
    ret_rp = compute_r_precision(
        model,
        [c["english"] for c in eval_subset],
        ret_xys,
        batch_size=32,
    )
    print(f"[retrieval_floor] TEST ({len(eval_subset)} clips): pose={ret_pose} rp={ret_rp}", flush=True)

    summary = {
        "train_clips": len(train_clips),
        "train_dropped_overlap": n_dropped,
        "val_clips": len(val_clips),
        "test_clips": len(test_clips),
        "val_real_r_precision": ckpt["val_real_r_precision"],
        "test_real_r_precision": test_real_rp,
        "retrieval_floor_eval_clips": len(eval_subset),
        "retrieval_floor_mean_tfidf_sim": round(float(np.mean(ret_sims)), 4),
        "retrieval_floor_pose_metrics": {k: round(float(v), 5) for k, v in ret_pose.items()},
        "retrieval_floor_r_precision": ret_rp,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "gate1_eval_baselines.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    api = HfApi(token=_get_hf_token())
    api.upload_folder(
        folder_path=str(out_dir),
        path_in_repo="eval/gate1_v1",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload Gate-1 R-Precision dual encoder and test_v2 Retrieval Floor baselines",
    )
    print(f"[r_precision] Uploaded to {repo_id}/eval/gate1_v1", flush=True)
    return summary
