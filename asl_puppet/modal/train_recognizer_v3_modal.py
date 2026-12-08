"""Train Strictly Disjoint Native-RTMPose Multi-Corpus Sign Recognizers (V3) on Modal (`1x L40S`).

Eliminates the MediaPipe-vs-RTMPose domain gap by training directly on native-RTMPose 133-pt
isolated signs from `/vol/mogloss/{asl_citizen,wlasl2000_annotation_cut,asl_signbank}`:

  - `role="rl_reward"` (`eval/rtmpose_recognizer_v3_rl`):
      Trained on native-RTMPose `asl_citizen/train` (40k, 35 signers) + `wlasl2000/train` (14.3k) +
      `asl_signbank/train` (2.8k) = ~57k native-RTMPose signs.
      Selected on internal 10% signer-disjoint dev split; evaluated on completely untouched
      `asl_citizen/val` (6 signers, 10.3k clips) AND `wlasl2000/val` (3.9k clips).
  - `role="eval_judge"` (`eval/rtmpose_recognizer_v3_eval_judge`):
      Strictly disjoint Eval-Only Judge trained ONLY on native-RTMPose `asl_citizen/test`
      (9 judge-train / 2 judge-val signers — 0% overlap with `train` OR `val`!) +
      `wlasl2000/test` (2.9k clips). Leaves ALL 6 `asl_citizen/val` signers AND `wlasl2000/val`
      100% untouched for leak-free final evaluation!

Uses `ASLCitizenSignRecognizerV3` (Stokoe biomechanical features + multi-scale 1D-ResNet +
50% exact L<->R mirror augmentation + mirror TTA at eval) in the exact checkpoint format expected
by `asl_puppet.eval.sign_recognizer.load_recognizer_checkpoint`.

Deploy & spawn both roles in parallel:
  modal deploy asl_puppet/modal/train_recognizer_v3_modal.py
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-recognizer-v3"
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


def _clean_gloss(g: str) -> str:
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key

    return normalize_gloss_key(g or "")


@app.function(
    image=gpu_image,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=3 * 3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def train_recognizer_v3(
    role: str = "rl_reward",
    top_k_glosses: int = 2731,
    epochs: int = 55,
    batch_size: int = 192,
    lr: float = 1.4e-3,
    hidden_dim: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Train native-RTMPose multi-corpus `ASLCitizenSignRecognizerV3` for `rl_reward` or `eval_judge`."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi
    from torch.utils.data import DataLoader, Dataset

    from asl_puppet.eval.sign_recognizer import ASLCitizenSignRecognizerV3, mirror_canonical_pose
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    vol.reload()

    mg = Path(VOL_MOUNT) / "mogloss"
    cit_val = load_parquet_clips([str(mg / "asl_citizen" / "val")])
    wlasl_val = load_parquet_clips([str(mg / "wlasl2000_annotation_cut" / "val")])

    if role == "eval_judge":
        # Strictly disjoint Eval-Only Judge: ONLY asl_citizen/test (9 train / 2 dev signers) + wlasl2000/test!
        # Leaves asl_citizen/val (6 unseen signers) AND wlasl2000/val 100% untouched!
        all_cit_test = load_parquet_clips([str(mg / "asl_citizen" / "test")])
        signers = sorted({c["video_id"] for c in all_cit_test})
        dev_signers = set(signers[-2:])
        tr_cit = [c for c in all_cit_test if c["video_id"] not in dev_signers]
        dev_clips = [c for c in all_cit_test if c["video_id"] in dev_signers]
        wlasl_test = load_parquet_clips([str(mg / "wlasl2000_annotation_cut" / "test")])
        tr_clips = tr_cit + wlasl_test
        subdir = f"rtmpose_eval_judge_v3_k{top_k_glosses}"
        print(
            f"[recog_v3:eval_judge] train={len(tr_cit)} cit_test(9s) + {len(wlasl_test)} wlasl_test = {len(tr_clips)} | "
            f"dev={len(dev_clips)} cit_test(2s) | untouched_val={len(cit_val)} cit + {len(wlasl_val)} wlasl",
            flush=True,
        )
    elif role == "rl_reward":
        # RL / SFT Listener: asl_citizen/train (35 signers, split 31 train / 4 internal dev) + wlasl/train + signbank!
        all_cit_train = load_parquet_clips([str(mg / "asl_citizen" / "train")])
        signers = sorted({c["video_id"] for c in all_cit_train})
        dev_signers = set(signers[-4:])
        tr_cit = [c for c in all_cit_train if c["video_id"] not in dev_signers]
        dev_clips = [c for c in all_cit_train if c["video_id"] in dev_signers]
        wlasl_tr = load_parquet_clips([str(mg / "wlasl2000_annotation_cut" / "train")])
        sb_tr = load_parquet_clips([str(mg / "asl_signbank" / "train")])
        tr_clips = tr_cit + wlasl_tr + sb_tr
        subdir = f"rtmpose_recognizer_v3_rl_k{top_k_glosses}"
        print(
            f"[recog_v3:rl_reward] train={len(tr_cit)} cit_tr(31s) + {len(wlasl_tr)} wlasl_tr + {len(sb_tr)} signbank = {len(tr_clips)} | "
            f"dev={len(dev_clips)} cit_tr(4s) | untouched_val={len(cit_val)} cit + {len(wlasl_val)} wlasl",
            flush=True,
        )
    else:
        raise ValueError(f"role must be 'rl_reward' or 'eval_judge', got {role}")

    # Build canonical gloss vocabulary (preserve ASL-Citizen gloss keys + top WLASL glosses up to top_k_glosses)
    counts = Counter(_clean_gloss(c.get("gloss", "")) for c in tr_clips if _clean_gloss(c.get("gloss", "")))
    vocab = [g for g, _ in counts.most_common(top_k_glosses)]
    gloss_to_id = {g: i for i, g in enumerate(vocab)}
    print(f"[recog_v3:{role}] Vocab size={len(vocab)} (total unique glosses={len(counts)})", flush=True)

    class _SignDS(Dataset):
        def __init__(self, clips: list[dict[str, Any]], max_frames: int = 48, train: bool = True) -> None:
            self.items: list[tuple[np.ndarray, int]] = []
            for c in clips:
                g = _clean_gloss(c.get("gloss", ""))
                if g in gloss_to_id:
                    self.items.append((c["xy"], gloss_to_id[g]))
            self.max_frames = max_frames
            self.train = train

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
            xy, label = self.items[idx]
            clip = xy.copy()
            if self.train:
                if random.random() < 0.5:
                    clip = mirror_canonical_pose(clip)
                if random.random() < 0.7 and len(clip) >= 8:
                    new_t = max(6, int(round(len(clip) * random.uniform(0.80, 1.25))))
                    grid = np.linspace(0, len(clip) - 1, new_t)
                    lo = np.floor(grid).astype(np.int64)
                    hi = np.minimum(lo + 1, len(clip) - 1)
                    a = (grid - lo)[:, None, None].astype(np.float32)
                    clip = (1.0 - a) * clip[lo] + a * clip[hi]
                scale = np.float32(random.uniform(0.90, 1.10))
                shift = np.random.uniform(-0.04, 0.04, size=(1, 1, 2)).astype(np.float32)
                clip = clip * scale + shift + np.random.normal(0.0, 0.005, size=clip.shape).astype(np.float32)

            t_len = min(len(clip), self.max_frames)
            out = np.zeros((self.max_frames, 123, 2), dtype=np.float32)
            mask = np.zeros((self.max_frames,), dtype=np.bool_)
            out[:t_len] = clip[:t_len]
            mask[:t_len] = True
            return torch.from_numpy(out), torch.from_numpy(mask), label

    tr_loader = DataLoader(_SignDS(tr_clips, train=True), batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    dev_loader = DataLoader(_SignDS(dev_clips, train=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    cit_val_loader = DataLoader(_SignDS(cit_val, train=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    wlasl_val_loader = DataLoader(_SignDS(wlasl_val, train=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    model = ASLCitizenSignRecognizerV3(num_classes=len(vocab), hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    @torch.no_grad()
    def _eval_loader(loader: DataLoader, tta_mirror: bool = True) -> dict[str, Any]:
        model.eval()
        c1 = c5 = c10 = total = 0
        for xy, mask, y in loader:
            xy_d = xy.to(device, non_blocking=True)
            m_d = mask.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xy_d, m_d).float()
                if tta_mirror:
                    xy_m = torch.from_numpy(mirror_canonical_pose(xy.numpy())).to(device, non_blocking=True)
                    logits = 0.5 * (logits + model(xy_m, m_d).float())
            y = y.to(device, non_blocking=True)
            c1 += int((logits.argmax(dim=-1) == y).sum())
            c5 += int((logits.topk(min(5, len(vocab)), dim=-1).indices == y.unsqueeze(-1)).any(dim=-1).sum())
            c10 += int((logits.topk(min(10, len(vocab)), dim=-1).indices == y.unsqueeze(-1)).any(dim=-1).sum())
            total += len(y)
        return {
            "top1": round(c1 / max(total, 1), 4),
            "top5": round(c5 / max(total, 1), 4),
            "top10": round(c10 / max(total, 1), 4),
            "n": total,
        }

    out_dir = Path(VOL_MOUNT) / "eval" / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "asl_citizen_recognizer.pt"

    best_dev_top1 = -1.0
    best_dev_stats: dict[str, Any] = {}
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for xy, mask, y in tr_loader:
            xy = xy.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xy, mask), y, label_smoothing=0.08)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach().cpu())
            n_b += 1
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            ds = _eval_loader(dev_loader, tta_mirror=True)
            print(
                f"[recog_v3:{role}] Ep {ep:02d}/{epochs} | loss={loss_sum/max(n_b,1):.3f} | "
                f"dev top1={ds['top1']:.2%} top5={ds['top5']:.2%} top10={ds['top10']:.2%}",
                flush=True,
            )
            if ds["top1"] > best_dev_top1:
                best_dev_top1 = ds["top1"]
                best_dev_stats = ds
                torch.save(
                    {
                        "arch": "v3",
                        "role": role,
                        "pose_source": "native_rtmpose_mogloss",
                        "vocab": vocab,
                        "hidden_dim": hidden_dim,
                        "state_dict": model.state_dict(),
                        "dev_metrics": ds,
                    },
                    ckpt_path,
                )

    best = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best["state_dict"])
    cit_val_stats = _eval_loader(cit_val_loader, tta_mirror=True)
    wlasl_val_stats = _eval_loader(wlasl_val_loader, tta_mirror=True)
    print(f"[recog_v3:{role}] UNTOUCHED ASL-Citizen val (6 signers): {cit_val_stats}", flush=True)
    print(f"[recog_v3:{role}] UNTOUCHED WLASL-2000 val: {wlasl_val_stats}", flush=True)

    summary = {
        "role": role,
        "arch": "v3_stokoe_1d_resnet_native_rtmpose",
        "num_classes": len(vocab),
        "n_train": len(tr_clips),
        "dev_metrics_tta": best_dev_stats,
        "untouched_asl_citizen_val_tta": cit_val_stats,
        "untouched_wlasl2000_val_tta": wlasl_val_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "recognizer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()

    HfApi(token=_get_hf_token()).upload_folder(
        folder_path=str(out_dir),
        path_in_repo=f"eval/{subdir}",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=(
            f"Upload Native-RTMPose Recognizer V3 ({role}, K={len(vocab)}, "
            f"cit_val={cit_val_stats['top1']:.3f}, wlasl_val={wlasl_val_stats['top1']:.3f})"
        ),
    )
    return summary


@app.function(
    image=gpu_image,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=3 * 3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def train_recognizer_v4(
    role: str = "rl_reward",
    arch: str = "v4",
    top_k_glosses: int = 2731,
    epochs: int = 80,
    warmup_epochs: int = 6,
    batch_size: int = 192,
    lr: float = 3.5e-4,
    hidden_dim: int = 512,
    num_layers: int = 4,
    mixup_alpha: float = 0.0,
    ema_decay: float = 0.992,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Scale-Invariant Stokoe V4 Conformer (`arch='v4'`) or independent Dilated SE-ResNet (`arch='v4_resnet'`)."""
    import copy
    import math
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi
    from torch.utils.data import DataLoader, Dataset

    from asl_puppet.eval.sign_recognizer import (
        ASLCitizenSignRecognizerV4,
        ASLCitizenSignRecognizerV4ResNet,
        mirror_canonical_pose,
    )
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    vol.reload()

    mg = Path(VOL_MOUNT) / "mogloss"
    cit_val = load_parquet_clips([str(mg / "asl_citizen" / "val")])
    wlasl_val = load_parquet_clips([str(mg / "wlasl2000_annotation_cut" / "val")])

    if role == "eval_judge":
        all_cit_test = load_parquet_clips([str(mg / "asl_citizen" / "test")])
        signers = sorted({c["video_id"] for c in all_cit_test})
        dev_signers = set(signers[-2:])
        tr_cit = [c for c in all_cit_test if c["video_id"] not in dev_signers]
        dev_clips = [c for c in all_cit_test if c["video_id"] in dev_signers]
        wlasl_test = load_parquet_clips([str(mg / "wlasl2000_annotation_cut" / "test")])
        tr_clips = tr_cit + wlasl_test
        suffix = "_resnet" if arch == "v4_resnet" else ""
        subdir = f"rtmpose_eval_judge_v4{suffix}_k{top_k_glosses}"
    elif role == "rl_reward":
        all_cit_train = load_parquet_clips([str(mg / "asl_citizen" / "train")])
        signers = sorted({c["video_id"] for c in all_cit_train})
        # Use 33 of 35 train signers for training, 2 for internal checkpoint selection
        dev_signers = set(signers[-2:])
        tr_cit = [c for c in all_cit_train if c["video_id"] not in dev_signers]
        dev_clips = [c for c in all_cit_train if c["video_id"] in dev_signers]
        wlasl_tr = load_parquet_clips([str(mg / "wlasl2000_annotation_cut" / "train")])
        sb_tr = load_parquet_clips([str(mg / "asl_signbank" / "train")])
        tr_clips = tr_cit + wlasl_tr + sb_tr
        suffix = "_resnet" if arch == "v4_resnet" else ""
        subdir = f"rtmpose_recognizer_v4{suffix}_rl_k{top_k_glosses}"
    else:
        raise ValueError(f"role must be 'rl_reward' or 'eval_judge', got {role}")

    counts = Counter(_clean_gloss(c.get("gloss", "")) for c in tr_clips if _clean_gloss(c.get("gloss", "")))
    vocab = [g for g, _ in counts.most_common(top_k_glosses)]
    gloss_to_id = {g: i for i, g in enumerate(vocab)}
    print(f"[recog_v4:{role}] train={len(tr_clips):,} dev={len(dev_clips):,} vocab={len(vocab)}", flush=True)

    def _resample_np(clip: np.ndarray, factor: float) -> np.ndarray:
        if len(clip) < 6 or abs(factor - 1.0) < 1e-3:
            return clip
        new_t = max(6, int(round(len(clip) * factor)))
        grid = np.linspace(0, len(clip) - 1, new_t)
        lo = np.floor(grid).astype(np.int64)
        hi = np.minimum(lo + 1, len(clip) - 1)
        a = (grid - lo)[:, None, None].astype(np.float32)
        return ((1.0 - a) * clip[lo] + a * clip[hi]).astype(np.float32)

    class _SignDSV4(Dataset):
        def __init__(self, clips: list[dict[str, Any]], max_frames: int = 64, train: bool = True) -> None:
            self.items: list[tuple[np.ndarray, int]] = []
            for c in clips:
                g = _clean_gloss(c.get("gloss", ""))
                if g in gloss_to_id:
                    self.items.append((c["xy"], gloss_to_id[g]))
            self.max_frames = max_frames
            self.train = train

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
            xy, label = self.items[idx]
            clip = xy.copy()
            if self.train:
                if random.random() < 0.5:
                    clip = mirror_canonical_pose(clip)
                if random.random() < 0.75 and len(clip) >= 8:
                    clip = _resample_np(clip, random.uniform(0.78, 1.25))
                # Mild 2D in-plane rotation (+-10 deg) + anisotropic scale + shift + Gaussian jitter
                if random.random() < 0.6:
                    ang = math.radians(random.uniform(-10.0, 10.0))
                    ca, sa = math.cos(ang), math.sin(ang)
                    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
                    clip = clip @ rot.T
                sx = np.float32(random.uniform(0.90, 1.10))
                sy = np.float32(random.uniform(0.90, 1.10))
                clip[..., 0] *= sx
                clip[..., 1] *= sy
                clip = clip + np.random.uniform(-0.04, 0.04, size=(1, 1, 2)).astype(np.float32)
                clip = clip + np.random.normal(0.0, 0.005, size=clip.shape).astype(np.float32)
                # Random temporal crop / edge trim (up to 10%)
                if len(clip) >= 16 and random.random() < 0.4:
                    cut_l = random.randint(0, max(1, len(clip) // 10))
                    cut_r = random.randint(0, max(1, len(clip) // 10))
                    if len(clip) - cut_l - cut_r >= 8:
                        clip = clip[cut_l : len(clip) - cut_r]

            if len(clip) > self.max_frames:
                # Uniformly subsample to preserve full start->end sign choreography!
                idx_g = np.linspace(0, len(clip) - 1, self.max_frames).round().astype(np.int64)
                clip = clip[idx_g]

            t_len = len(clip)
            out = np.zeros((self.max_frames, 123, 2), dtype=np.float32)
            mask = np.zeros((self.max_frames,), dtype=np.bool_)
            out[:t_len] = clip
            mask[:t_len] = True
            return torch.from_numpy(out), torch.from_numpy(mask), label

    tr_loader = DataLoader(_SignDSV4(tr_clips, train=True), batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
    dev_loader = DataLoader(_SignDSV4(dev_clips, train=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    cit_val_loader = DataLoader(_SignDSV4(cit_val, train=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    wlasl_val_loader = DataLoader(_SignDSV4(wlasl_val, train=False), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    if arch == "v4_resnet":
        model: torch.nn.Module = ASLCitizenSignRecognizerV4ResNet(
            num_classes=len(vocab), hidden_dim=hidden_dim, dropout=0.25
        ).to(device)
    else:
        model = ASLCitizenSignRecognizerV4(
            num_classes=len(vocab), hidden_dim=hidden_dim, num_layers=num_layers, dropout=0.25
        ).to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(max(1, warmup_epochs))
        prog = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    @torch.no_grad()
    def _eval_loader(eval_m: torch.nn.Module, loader: DataLoader, multi_tta: bool = True) -> dict[str, Any]:
        eval_m.eval()
        c1 = c5 = c10 = total = 0
        for xy, mask, y in loader:
            xy_d = xy.to(device, non_blocking=True)
            m_d = mask.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = eval_m(xy_d, m_d).float()
                if multi_tta:
                    xy_m = torch.from_numpy(mirror_canonical_pose(xy.numpy())).to(device, non_blocking=True)
                    logits = logits + eval_m(xy_m, m_d).float()
                    # Mild scale TTA (0.95x and 1.05x) to neutralize signer distance variance
                    logits = logits + 0.5 * eval_m(xy_d * 0.95, m_d).float()
                    logits = logits + 0.5 * eval_m(xy_d * 1.05, m_d).float()
                    logits = logits / 3.0
            y = y.to(device, non_blocking=True)
            c1 += int((logits.argmax(dim=-1) == y).sum())
            c5 += int((logits.topk(min(5, len(vocab)), dim=-1).indices == y.unsqueeze(-1)).any(dim=-1).sum())
            c10 += int((logits.topk(min(10, len(vocab)), dim=-1).indices == y.unsqueeze(-1)).any(dim=-1).sum())
            total += len(y)
        return {
            "top1": round(c1 / max(total, 1), 4),
            "top5": round(c5 / max(total, 1), 4),
            "top10": round(c10 / max(total, 1), 4),
            "n": total,
        }

    out_dir = Path(VOL_MOUNT) / "eval" / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "asl_citizen_recognizer.pt"

    best_dev_top1 = -1.0
    best_dev_stats: dict[str, Any] = {}
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for xy, mask, y in tr_loader:
            xy = xy.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            # Input Mixup on 40% of batches (only during first 80% of epochs; turn off for final fine-tuning!)
            use_mix = (mixup_alpha > 0.0) and (ep <= int(epochs * 0.80)) and (random.random() < 0.40)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_mix:
                    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                    perm = torch.randperm(xy.size(0), device=device)
                    xy_mix = lam * xy + (1.0 - lam) * xy[perm]
                    m_mix = mask | mask[perm]
                    logits = model(xy_mix, m_mix)
                    loss = lam * F.cross_entropy(logits, y, label_smoothing=0.10) + (1.0 - lam) * F.cross_entropy(
                        logits, y[perm], label_smoothing=0.10
                    )
                else:
                    loss = F.cross_entropy(model(xy, mask).float(), y, label_smoothing=0.10)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()

            # EMA update
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
                    p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)

            loss_sum += float(loss.detach().cpu())
            n_b += 1
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            ds_raw = _eval_loader(model, dev_loader, multi_tta=True)
            ds_ema = _eval_loader(ema_model, dev_loader, multi_tta=True)
            pick_ema = ds_ema["top1"] >= ds_raw["top1"]
            ds = ds_ema if pick_ema else ds_raw
            print(
                f"[recog_v4:{role}] Ep {ep:02d}/{epochs} | loss={loss_sum/max(n_b,1):.3f} | "
                f"dev_raw={ds_raw['top1']:.2%} dev_ema={ds_ema['top1']:.2%} (top5={ds['top5']:.2%})",
                flush=True,
            )
            if ds["top1"] > best_dev_top1:
                best_dev_top1 = ds["top1"]
                best_dev_stats = ds
                best_m = ema_model if pick_ema else model
                torch.save(
                    {
                        "arch": arch,
                        "role": role,
                        "pose_source": "native_rtmpose_mogloss",
                        "vocab": vocab,
                        "hidden_dim": hidden_dim,
                        "num_layers": num_layers,
                        "state_dict": best_m.state_dict(),
                        "dev_metrics": ds,
                    },
                    ckpt_path,
                )

    best = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best["state_dict"])
    cit_val_stats = _eval_loader(model, cit_val_loader, multi_tta=True)
    wlasl_val_stats = _eval_loader(model, wlasl_val_loader, multi_tta=True)
    print(f"[recog_v4:{role}] UNTOUCHED ASL-Citizen val (6 signers): {cit_val_stats}", flush=True)
    print(f"[recog_v4:{role}] UNTOUCHED WLASL-2000 val: {wlasl_val_stats}", flush=True)

    summary = {
        "role": role,
        "arch": "v4_stokoe_conformer_cosine_ema_mixup",
        "num_classes": len(vocab),
        "n_train": len(tr_clips),
        "dev_metrics_tta": best_dev_stats,
        "untouched_asl_citizen_val_tta": cit_val_stats,
        "untouched_wlasl2000_val_tta": wlasl_val_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "recognizer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()

    HfApi(token=_get_hf_token()).upload_folder(
        folder_path=str(out_dir),
        path_in_repo=f"eval/{subdir}",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=(
            f"Upload Native-RTMPose Conformer Recognizer V4 ({role}, K={len(vocab)}, "
            f"cit_val={cit_val_stats['top1']:.3f}, wlasl_val={wlasl_val_stats['top1']:.3f})"
        ),
    )
    return summary


@app.local_entrypoint()
def main(role: str = "rl_reward", top_k: int = 2731, epochs: int = 55) -> None:
    res = train_recognizer_v3.remote(role=role, top_k_glosses=top_k, epochs=epochs)
    print(json.dumps(res, indent=2), flush=True)
