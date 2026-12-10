"""Train Multi-Corpus Native-RTMPose Axis-Aligned FSQ v7 Tokenizer (`fsq_v7_multicorpus`) on Modal.

Trained jointly across ALL 8 unified native-RTMPose 133-pt ASL corpora (~300k+ clips, 500+ signers):
  - Continuous: How2Sign `train_v2`, OpenASL `train`, YouTube-ASL `train`, YouTube-SL-25 `train`, ASL STEM Wiki `train`
  - Isolated:   Native-RTMPose ASL-Citizen `train`, WLASL-2000 `train`, ASL Signbank `train`

Fixes the zero-shot domain gap measured in `mogloss_calibration_report.json` where `fsq_v6_full`
(trained only on How2Sign + MediaPipe ASL-Citizen) failed 7/13 gates on OpenASL and 8/13 gates on
WLASL-2000 & native-RTMPose ASL-Citizen (`lhand_local_mpjpe = 0.093`).

Keeps the exact Tekken-aligned 11-token/step axis-aligned codebook layout so downstream SFT/GRPO
token budgets stay identical, while scaling encoder/decoder width (`hidden_dim=256`) and adding
50% L<->R mirror augmentation for handedness symmetry.

Evaluates ALL 13 frozen Ceiling Test B numeric gates independently on:
  - `how2sign/val_v2` & `how2sign/test_v2`
  - `mogloss/openasl/val`
  - `mogloss/youtube_asl/val`
  - `mogloss/wlasl2000_annotation_cut/val`
  - `mogloss/asl_citizen/val` (native RTMPose)

Usage (from `halo-private` root):
  modal run --detach asl_puppet/modal/train_fsq_v7_modal.py
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-fsq-v7"
VOLUME_NAME = "asl-puppet-data"
VOL_MOUNT = "/vol"
DATA_REPO = "iamaakar/asl"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "scipy", "pyarrow", "huggingface_hub")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/tmp/hf"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)


def _get_hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")
    return tok


def _load_capped_clips(dir_path: Path, max_clips: int, seed: int = 42) -> list[dict[str, Any]]:
    """Load up to `max_clips` canonical clips from a directory of parquet shards without OOMing."""
    import numpy as np
    import pyarrow.parquet as pq

    if not dir_path.exists():
        return []
    files = sorted(dir_path.glob("*.parquet"))
    if not files:
        return []
    rng = random.Random(seed)
    rng.shuffle(files)

    clips: list[dict[str, Any]] = []
    for fp in files:
        tbl = pq.read_table(fp, columns=["clip_id", "xy_f16", "xy_shape", "conf_f16"])
        rows = tbl.to_pylist()
        rng.shuffle(rows)
        for r in rows:
            shape = tuple(r["xy_shape"])
            xy = np.frombuffer(r["xy_f16"], dtype=np.float16).reshape(shape).astype(np.float32)
            if xy.shape[0] < 6 or not np.isfinite(xy).all():
                continue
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
            clips.append({"clip_id": r["clip_id"], "xy": xy, "valid_mask": valid_mask})
            if len(clips) >= max_clips:
                return clips
    return clips


@app.function(
    image=gpu_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=4 * 3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def train_fsq_v7(
    stride: int = 3,
    hidden_dim: int = 256,
    epochs: int = 45,
    batch_size: int = 512,
    lr: float = 2.5e-3,
    crop_frames: int = 96,
    max_per_cont_corpus: int = 35000,
    hand_geom_weight: float = 0.0,
    hand_part_mult: float = 1.5,
    iso_repeat: int = 1,
    hand_4d_500: bool = False,
    clean_corpora_only: bool = False,
    resume: bool = False,
    seed: int = 42,
    tag: str = "fsq_v7_multicorpus",
) -> dict[str, Any]:
    """Train balanced multi-corpus native-RTMPose FSQ v7 (GPU-vectorized mirror + BF16) and verify 13/13 gates."""
    import math
    import numpy as np
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from torch.utils.data import DataLoader, Dataset

    from asl_puppet.eval.sign_recognizer import _BODY_MIRROR_PERM, _FACE68_MIRROR_PERM
    from asl_puppet.tokenizer.fsq_tokenizer import (
        PART_NAMES,
        FSQConfig,
        FactoredASLTokenizer,
        build_gate_table_payload,
        check_ceiling_b_gates,
        compute_trivial_baselines,
        evaluate_roundtrip_metrics,
    )
    from asl_puppet.tokenizer.train_fsq import _norm_sentence, load_parquet_clips

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    vol.reload()
    tok = _get_hf_token()

    # 1. Load How2Sign train/val/test (strictly deduped against val_v2 & test_v2)
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=["how2sign/train_v2/*.parquet", "how2sign/val_v2/*.parquet", "how2sign/test_v2/*.parquet"],
            token=tok,
        )
    )
    h2s_train = load_parquet_clips([str(snap / "how2sign" / "train_v2")])
    h2s_val = load_parquet_clips([str(snap / "how2sign" / "val_v2")])
    h2s_test = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    forbidden = {_norm_sentence(c["english"]) for c in (h2s_val + h2s_test) if c.get("english")}
    h2s_train_clean = [c for c in h2s_train if _norm_sentence(c.get("english", "")) not in forbidden]

    # 2. Load balanced native-RTMPose MoGloss train corpora + held-out val splits
    mg_root = Path(VOL_MOUNT) / "mogloss"
    if clean_corpora_only:
        corpus_caps = [
            ("openasl", max_per_cont_corpus),
            ("asl_citizen", 45000),
            ("wlasl2000_annotation_cut", 20000),
            ("asl_signbank", 5000),
        ]
    else:
        corpus_caps = [
            ("openasl", max_per_cont_corpus),
            ("youtube_asl", max_per_cont_corpus),
            ("youtube_sl25_ase", max_per_cont_corpus // 2),
            ("asl_stem_wiki", max_per_cont_corpus // 2),
            ("asl_citizen", 45000),
            ("wlasl2000_annotation_cut", 20000),
            ("asl_signbank", 5000),
        ]
    train_by_corpus: dict[str, list[dict[str, Any]]] = {"how2sign": h2s_train_clean}
    for name, cap in corpus_caps:
        clips = _load_capped_clips(mg_root / name / "train", max_clips=cap, seed=seed)
        if clips:
            train_by_corpus[name] = clips
        print(f"[fsq_v7] Loaded train {name:26s}: {len(clips):6d} clips", flush=True)

    # Validation slices across all major corpora (never seen during training!)
    val_sets: dict[str, list[dict[str, Any]]] = {
        "how2sign_val": h2s_val,
        "how2sign_test": h2s_test,
    }
    for vname, vdir, vcap in (
        ("openasl_val", mg_root / "openasl" / "val", 500),
        ("youtube_asl_val", mg_root / "youtube_asl" / "val", 500),
        ("wlasl2000_val", mg_root / "wlasl2000_annotation_cut" / "val", 600),
        ("asl_citizen_val", mg_root / "asl_citizen" / "val", 500),
    ):
        vclips = _load_capped_clips(vdir, max_clips=vcap, seed=seed + 1)
        if vclips:
            val_sets[vname] = vclips
            print(f"[fsq_v7] Loaded eval  {vname:26s}: {len(vclips):6d} clips", flush=True)

    combined_train: list[dict[str, Any]] = []
    for cname, clist in train_by_corpus.items():
        reps = iso_repeat if cname in ("asl_citizen", "wlasl2000_annotation_cut", "asl_signbank") else 1
        for _ in range(max(1, reps)):
            combined_train.extend(clist)
    print(f"[fsq_v7] Total balanced native-RTMPose train pool: {len(combined_train):,} clips (iso_repeat={iso_repeat})", flush=True)

    # 3. Build axis-aligned FSQ (v7: 392-code 3D hands; v8: 500-code 4D hands + 490 arms + 480 face — still exact 11 Tekken tok/step!)
    cfg = FSQConfig(
        stride=stride,
        hidden_dim=hidden_dim,
        torso_levels=(4, 4, 3),
        larm_levels=(10, 7, 7) if hand_4d_500 else (8, 7, 7),
        rarm_levels=(10, 7, 7) if hand_4d_500 else (8, 7, 7),
        lhand_levels=(10, 5, 5, 2) if hand_4d_500 else (8, 7, 7),
        rhand_levels=(10, 5, 5, 2) if hand_4d_500 else (8, 7, 7),
        face_levels=(10, 4, 4, 3) if hand_4d_500 else (8, 4, 4, 3),
        encoding_mode="axis_aligned",
    )
    model = FactoredASLTokenizer(cfg).to(device)

    # Fit per-part norm stats evenly across ALL corpora
    rng = random.Random(seed)
    stat_pool: list[np.ndarray] = []
    for clist in train_by_corpus.values():
        take = rng.sample(clist, min(1000, len(clist)))
        stat_pool.extend(c["xy"] for c in take)
    model.fit_norm_stats(stat_pool)

    # Build single GPU index permutation for instant vectorized 50% L<->R mirroring (0 CPU overhead!)
    full_mirror_idx = np.concatenate(
        [
            _BODY_MIRROR_PERM,
            np.arange(34, 55, dtype=np.int64),  # right hand -> left hand slot
            np.arange(13, 34, dtype=np.int64),  # left hand -> right hand slot
            55 + _FACE68_MIRROR_PERM,
        ]
    )
    mirror_idx_t = torch.from_numpy(full_mirror_idx).to(device)

    def _gpu_random_mirror(xy_b: torch.Tensor) -> torch.Tensor:
        flip = torch.rand((xy_b.shape[0],), device=xy_b.device) < 0.50
        if not flip.any():
            return xy_b
        out = xy_b.clone()
        mir = out[flip][:, :, mirror_idx_t, :]
        mir[..., 0] = -mir[..., 0]
        out[flip] = mir
        return out

    class _MultiCorpusClipDS(Dataset):
        def __init__(self, clips: list[dict[str, Any]], max_len: int) -> None:
            self.clips = clips
            self.max_len = max_len

        def __len__(self) -> int:
            return len(self.clips)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            c = self.clips[idx]
            xy = c["xy"]
            vm = c["valid_mask"]
            t_len = len(xy)
            if t_len > self.max_len:
                st = random.randint(0, t_len - self.max_len)
                xy = xy[st : st + self.max_len]
                vm = vm[st : st + self.max_len]
                t_len = self.max_len
            out = np.zeros((self.max_len, 123, 2), dtype=np.float32)
            mask = np.zeros((self.max_len,), dtype=np.bool_)
            out[:t_len] = xy
            mask[:t_len] = vm
            return torch.from_numpy(out), torch.from_numpy(mask)

    tr_loader = DataLoader(
        _MultiCorpusClipDS(combined_train, crop_frames),
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        prefetch_factor=4,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup_ep = 3

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep)
        prog = float(ep_idx - warmup_ep) / float(max(1, epochs - warmup_ep))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    val_baselines = {k: compute_trivial_baselines([c["xy"] for c in v], stride=stride) for k, v in val_sets.items()}

    out_dir = Path(VOL_MOUNT) / "tokenizer" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "fsq_tokenizer.pt"

    start_ep = 1
    if resume and ckpt_path.exists():
        prev = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(prev["state_dict"])
        start_ep = int(prev.get("best_epoch", 1)) + 1
        for _ in range(start_ep - 1):
            sched.step()
        print(f"[fsq_v7] Resumed {tag} from {ckpt_path} at epoch {start_ep}/{epochs} (lr={sched.get_last_lr()[0]:.2e})", flush=True)

    @torch.no_grad()
    def _eval_split(clips: list[dict[str, Any]], baselines: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
        model.eval()
        recons, codes_list = [], []
        for c in clips:
            codes = model.encode_clip(c["xy"])
            rec = model.decode_clip(codes, target_len=len(c["xy"]))
            recons.append(rec)
            codes_list.append(codes)
        metrics = evaluate_roundtrip_metrics([c["xy"] for c in clips], recons, codes_list, cfg)
        gates = check_ceiling_b_gates(metrics, baselines)
        return metrics, gates

    best_score = 1e9
    best_ep = max(0, start_ep - 1)
    for ep in range(start_ep, epochs + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum = 0.0
        n_b = 0
        for xy, mask in tr_loader:
            xy = _gpu_random_mirror(xy.to(device, non_blocking=True))
            mask = mask.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, tgt_p, rec_p, _ = model(xy)
            # Compute FSQ reconstruction, facial NMM, & Stokoe handshape geometry losses in FP32
            loss, _ = model.compute_loss(
                {k: v.float() for k, v in tgt_p.items()},
                {k: v.float() for k, v in rec_p.items()},
                mask=mask,
                hand_geom_weight=hand_geom_weight,
                hand_part_mult=hand_part_mult,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        ep_dt = time.time() - ep_t0

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            # Joint model selection score across How2Sign + OpenASL + ASL-Citizen val (never touches test!)
            ep_scores: list[float] = []
            parts_log: list[str] = []
            for vk in ("how2sign_val", "openasl_val", "asl_citizen_val"):
                if vk not in val_sets:
                    continue
                sub = val_sets[vk][:250]
                sub_b = compute_trivial_baselines([c["xy"] for c in sub], stride=stride)
                vm, vg = _eval_split(sub, sub_b)
                hand_avg = 0.5 * (vm["lhand_local_mpjpe"] + vm["rhand_local_mpjpe"])
                ep_scores.append(vm["wrist_mpjpe"] + hand_avg + 0.04 * (1.0 - vm["nmm_brow_raise_corr"]))
                parts_log.append(f"{vk[:4]}={vg['passed_count']}/{vg['total_gates']}(w={vm['wrist_mpjpe']:.3f},h={hand_avg:.3f})")
            mean_score = float(np.mean(ep_scores))
            print(
                f"Epoch {ep:02d}/{epochs} ({ep_dt:.1f}s) | loss={loss_sum/max(n_b,1):.4f} | " + " | ".join(parts_log),
                flush=True,
            )
            if mean_score < best_score:
                best_score = mean_score
                best_ep = ep
                torch.save(
                    {"config": cfg.to_dict(), "state_dict": model.state_dict(), "best_epoch": best_ep},
                    ckpt_path,
                )
                vol.commit()
        else:
            print(f"Epoch {ep:02d}/{epochs} ({ep_dt:.1f}s) | loss={loss_sum/max(n_b,1):.4f}", flush=True)

    # Full multi-corpus evaluation at best checkpoint
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()

    # Axis-aligned serialization round-trip assert
    sample_codes = model.encode_clip(h2s_test[0]["xy"])
    sample_txt = model.codes_to_text(sample_codes)
    parsed_codes, _ = model.text_to_codes(sample_txt)
    for name in PART_NAMES:
        assert np.array_equal(sample_codes[name], parsed_codes[name]), f"Roundtrip mismatch on {name}!"

    eval_summary: dict[str, Any] = {}
    for vk, vclips in val_sets.items():
        vm, vg = _eval_split(vclips, val_baselines[vk])
        failed = [k for k, g in vg.get("checks", {}).items() if not g.get("pass")]
        eval_summary[vk] = {
            "n_clips": len(vclips),
            "gates_passed": f"{vg['passed_count']}/{vg['total_gates']}",
            "failed_gates": failed,
            "metrics": {k: round(float(v), 5) for k, v in vm.items()},
        }
        print(
            f"[fsq_v7] FINAL {vk:18s}: gates={vg['passed_count']}/{vg['total_gates']} failed={failed} "
            f"wrist={vm['wrist_mpjpe']:.4f} hand={0.5*(vm['lhand_local_mpjpe']+vm['rhand_local_mpjpe']):.4f} "
            f"palm={vm['palm_facing_acc']:.3f} brow={vm['nmm_brow_raise_corr']:.3f}",
            flush=True,
        )
        if vk in ("how2sign_val", "how2sign_test"):
            payload = build_gate_table_payload(
                metrics=vm,
                baselines=val_baselines[vk],
                gates=vg,
                run_meta={"tag": tag, "best_epoch": best_ep, "eval_split": vk, "config": cfg.to_dict()},
            )
            fname = "ceiling_b_gate_table.json" if vk == "how2sign_val" else "ceiling_b_gate_table_test.json"
            (out_dir / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary = {
        "tag": tag,
        "best_epoch": best_ep,
        "train_counts": {k: len(v) for k, v in train_by_corpus.items()},
        "total_train_clips": len(combined_train),
        "eval_by_corpus": eval_summary,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "fsq_v7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()

    HfApi(token=tok).upload_folder(
        folder_path=str(out_dir),
        path_in_repo=f"tokenizer/{tag}",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload Multi-Corpus Native-RTMPose FSQ v7 ({tag}, {len(combined_train)} clips across {len(train_by_corpus)} corpora)",
    )
    return summary


@app.local_entrypoint()
def main(
    stride: int = 3,
    hidden_dim: int = 256,
    epochs: int = 40,
    hand_geom_weight: float = 0.0,
    hand_part_mult: float = 1.5,
    iso_repeat: int = 1,
    hand_4d_500: bool = False,
    clean_corpora_only: bool = False,
    resume: bool = False,
    tag: str = "fsq_v7_multicorpus",
) -> None:
    res = train_fsq_v7.remote(
        stride=stride,
        hidden_dim=hidden_dim,
        epochs=epochs,
        hand_geom_weight=hand_geom_weight,
        hand_part_mult=hand_part_mult,
        iso_repeat=iso_repeat,
        hand_4d_500=hand_4d_500,
        clean_corpora_only=clean_corpora_only,
        resume=resume,
        tag=tag,
    )
    print(json.dumps(res, indent=2), flush=True)
