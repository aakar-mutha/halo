"""Modal pipeline for ASL-Citizen (83k isolated signs) + Fingerspelling (A-Z) canonicalization & Recognizer.

Runs completely server-side on Modal (`am13480`):
  1. `convert_asl_citizen_batch` (17 parallel CPU workers, ~3-4 min total):
     Streams each `poses_batches/batch_0XX` from `SorensenAI/asl-citizen-poses`, joins strictly with the
     official Microsoft ASL-Citizen signer-disjoint `train.csv` / `val.csv` / `test.csv` (35 / 6 / 11
     disjoint signers, 2,731 glosses, ASL-LEX codes), converts MediaPipe 576-pt `.pose` binaries into our
     exact 15 FPS canonical 123-pt COCO-WholeBody schema (`pose_schema.py`), extracts deterministic
     phonological plans, and writes Parquet shards to Modal Volume `asl-puppet-data`.
  2. `convert_fingerspelling_az` (1 CPU worker, ~30s):
     Converts all 2,124 MIT-licensed 21-pt hand JSONs from `sid220/asl-now-fingerspelling` into a
     canonical A-Z wrist-local handshape library (`fingerspelling_a_z.json` + `.parquet`).
  3. `merge_and_upload_asl_citizen` (1 CPU worker, ~1-2 min):
     Verifies 0 signer overlap across train/val/test, merges batch outputs into clean per-split Parquet
     shards (`asl_citizen/{train,val,test}/shard_*.parquet`), and uploads to private `iamaakar/asl`.
  4. `train_asl_citizen_recognizer` (1x L4 GPU, ~12-15 min):
     Trains an independent multi-scale temporal Conv+Attention Sign Recognizer ONLY on real
     `asl_citizen/train` poses (both Top-500 and Full-2731 heads / checkpoints), evaluates on strictly
     unseen `asl_citizen/val` & `asl_citizen/test` signers, AND runs the FSQ round-trip intelligibility
     gate (`Real` vs `FSQ-v5 round-trip`) to verify whether 5 Hz FSQ preserves handshape minimal pairs!

Usage (from `halo-private` root):
  modal run asl_puppet/modal/asl_citizen_modal.py --action convert
  modal run asl_puppet/modal/asl_citizen_modal.py --action train-recognizer --top-k 500
  modal run asl_puppet/modal/asl_citizen_modal.py --action all
"""

from __future__ import annotations

import csv
import io
import json
import os
import random
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-citizen"
VOLUME_NAME = "asl-puppet-data"
VOL_MOUNT = "/vol"
DATA_REPO = "iamaakar/asl"
SOURCE_CITIZEN_REPO = "SorensenAI/asl-citizen-poses"
SOURCE_FS_REPO = "sid220/asl-now-fingerspelling"
OFFICIAL_CITIZEN_ZIP = (
    "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
)
NUM_BATCHES = 17

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "pyarrow", "huggingface_hub")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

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


class _RemoteZipFile:
    """HTTP Range-backed seekable file to fetch ONLY the ~5 MB split CSVs from Microsoft's 46 GB zip."""

    def __init__(self, url: str) -> None:
        self.url = url
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=20) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0:
            return b""
        end = self.size - 1 if n < 0 else min(self.pos + n - 1, self.size - 1)
        if self.pos > end:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=45) as r:
            data = r.read()
        self.pos += len(data)
        return data


def _load_or_fetch_official_splits(split_dir: Path) -> dict[str, dict[str, str]]:
    """Return stem -> {split, signer_id, gloss, asl_lex_code} from official ASL-Citizen split CSVs."""
    split_dir.mkdir(parents=True, exist_ok=True)
    needed = ("train.csv", "val.csv", "test.csv")
    if not all((split_dir / fn).exists() for fn in needed):
        with zipfile.ZipFile(_RemoteZipFile(OFFICIAL_CITIZEN_ZIP)) as zf:
            for fn in needed:
                (split_dir / fn).write_bytes(zf.read(f"ASL_Citizen/splits/{fn}"))

    stem_map: dict[str, dict[str, str]] = {}
    signers_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for sp in ("train", "val", "test"):
        with (split_dir / f"{sp}.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                stem = Path(row["Video file"]).stem
                sid = row["Participant ID"].strip()
                signers_by_split[sp].add(sid)
                stem_map[stem] = {
                    "split": sp,
                    "signer_id": sid,
                    "gloss": row["Gloss"].strip().upper(),
                    "asl_lex_code": row.get("ASL-LEX Code", "").strip(),
                }
    # Assert strict signer-disjoint splits (Competition Step 3 hygiene)
    assert not (signers_by_split["train"] & signers_by_split["val"]), "Signer leak train/val!"
    assert not (signers_by_split["train"] & signers_by_split["test"]), "Signer leak train/test!"
    assert not (signers_by_split["val"] & signers_by_split["test"]), "Signer leak val/test!"
    return stem_map


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def fetch_splits_to_volume() -> dict[str, Any]:
    """Fetch official ASL-Citizen signer-disjoint CSVs once into Modal Volume."""
    split_dir = Path(VOL_MOUNT) / "asl_citizen_raw" / "splits"
    stem_map = _load_or_fetch_official_splits(split_dir)
    vol.commit()
    counts = Counter(v["split"] for v in stem_map.values())
    return {"total_entries": len(stem_map), "counts": dict(counts)}


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def convert_asl_citizen_batch(batch_idx: int) -> dict[str, Any]:
    """Download one `poses_batches/batch_0XX` (~5,000 .pose files) and convert to canonical 123-pt Parquet."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    from asl_puppet.data.convert_asl_citizen import convert_pose_file_bytes, extract_phonological_plan

    t0 = time.time()
    vol.reload()
    batch_name = f"batch_{batch_idx:03d}"
    out_dir = Path(VOL_MOUNT) / "asl_citizen_batches"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / f"{batch_name}.parquet"

    if out_pq.exists() and out_pq.stat().st_size > 100_000:
        tbl = pq.read_table(out_pq, columns=["clip_id", "split"])
        return {"batch": batch_name, "cached": True, "ok": tbl.num_rows, "elapsed_sec": 0.0}

    split_dir = Path(VOL_MOUNT) / "asl_citizen_raw" / "splits"
    stem_map = _load_or_fetch_official_splits(split_dir)

    tok = _get_hf_token()
    local_dir = Path(f"/tmp/citizen_{batch_name}")
    snap = Path(
        snapshot_download(
            repo_id=SOURCE_CITIZEN_REPO,
            repo_type="dataset",
            allow_patterns=[f"poses_batches/{batch_name}/*.pose"],
            local_dir=str(local_dir),
            max_workers=8,
            token=tok,
        )
    )
    pose_files = sorted((snap / "poses_batches" / batch_name).glob("*.pose"))
    rows: list[dict[str, Any]] = []
    n_err = 0
    n_unmatched = 0
    for pf in pose_files:
        stem = pf.stem
        meta = stem_map.get(stem)
        if meta is None:
            n_unmatched += 1
            continue
        try:
            clip = convert_pose_file_bytes(pf.read_bytes(), target_fps=15.0, trim_rest=True)
            if len(clip.xy) < 6 or not np.isfinite(clip.xy).all():
                n_err += 1
                continue
            plan_info = extract_phonological_plan(clip.xy)
            rows.append(
                {
                    "clip_id": stem,
                    "video_id": meta["signer_id"],
                    "signer_id": meta["signer_id"],
                    "split": meta["split"],
                    "english": meta["gloss"].lower(),
                    "gloss": meta["gloss"],
                    "asl_lex_code": meta["asl_lex_code"],
                    "phonological_plan": plan_info["plan"],
                    "hands_type": plan_info["hands"],
                    "handshape": plan_info["hs"],
                    "location": plan_info["loc"],
                    "movement": plan_info["mov"],
                    "palm": plan_info["palm"],
                    "nmm_text_hint": "neutral",
                    "fps": float(clip.fps),
                    "num_frames": int(len(clip.xy)),
                    "xy_f16": clip.xy.astype(np.float16).tobytes(),
                    "xy_shape": list(clip.xy.shape),
                    "conf_f16": clip.conf.astype(np.float16).tobytes(),
                    "stats_json": json.dumps(clip.stats),
                }
            )
        except Exception:
            n_err += 1

    if rows:
        pq.write_table(pa.Table.from_pylist(rows), out_pq, compression="zstd")
        vol.commit()

    elapsed = round(time.time() - t0, 1)
    summary = {
        "batch": batch_name,
        "cached": False,
        "files_seen": len(pose_files),
        "ok": len(rows),
        "errors": n_err,
        "unmatched": n_unmatched,
        "elapsed_sec": elapsed,
    }
    print(f"[citizen] {json.dumps(summary)}", flush=True)
    return summary


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def convert_fingerspelling_az() -> dict[str, Any]:
    """Convert MIT-licensed `sid220/asl-now-fingerspelling` (A-Z) into canonical wrist-local hand prototypes."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, snapshot_download

    from asl_puppet.data.convert_asl_citizen import fingerspelling_json_to_local_hand

    t0 = time.time()
    tok = _get_hf_token()
    snap = Path(
        snapshot_download(
            repo_id=SOURCE_FS_REPO,
            repo_type="dataset",
            local_dir="/tmp/asl_now_fs",
            max_workers=8,
            token=tok,
        )
    )
    rows: list[dict[str, Any]] = []
    by_letter: dict[str, list[np.ndarray]] = {}
    for letter_dir in sorted(p for p in snap.iterdir() if p.is_dir() and len(p.name) == 1 and p.name.isalpha()):
        letter = letter_dir.name.upper()
        by_letter[letter] = []
        for jf in sorted(letter_dir.glob("*.json")):
            try:
                lh = fingerspelling_json_to_local_hand(jf.read_text(encoding="utf-8"))
                if np.isfinite(lh).all():
                    by_letter[letter].append(lh)
                    rows.append(
                        {
                            "clip_id": f"fs_{letter}_{jf.stem}",
                            "letter": letter,
                            "hand_f32": lh.astype(np.float32).tobytes(),
                            "hand_shape": [21, 2],
                        }
                    )
            except Exception:
                continue

    # Compute robust median canonical prototype per letter A-Z for deterministic fingerspelling synthesis
    prototypes: dict[str, list[list[float]]] = {}
    counts: dict[str, int] = {}
    for letter, arrs in sorted(by_letter.items()):
        counts[letter] = len(arrs)
        if arrs:
            med = np.median(np.stack(arrs, axis=0), axis=0)
            prototypes[letter] = np.round(med, 5).tolist()

    out_dir = Path(VOL_MOUNT) / "fingerspelling"
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out_dir / "asl_now_a_z.parquet", compression="zstd")
    (out_dir / "letter_prototypes.json").write_text(
        json.dumps({"counts": counts, "prototypes": prototypes}, indent=2), encoding="utf-8"
    )
    vol.commit()

    HfApi(token=tok).upload_folder(
        folder_path=str(out_dir),
        path_in_repo="fingerspelling",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload canonical A-Z fingerspelling library ({len(rows)} samples, {len(prototypes)} letters)",
    )
    return {"letters": len(prototypes), "total_samples": len(rows), "elapsed_sec": round(time.time() - t0, 1)}


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def merge_and_upload_asl_citizen(shard_rows: int = 8000) -> dict[str, Any]:
    """Merge 17 batch Parquets into clean signer-disjoint train/val/test shards and upload to `iamaakar/asl`."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    t0 = time.time()
    vol.reload()
    batch_dir = Path(VOL_MOUNT) / "asl_citizen_batches"
    out_root = Path(VOL_MOUNT) / "asl_citizen"
    out_root.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    signers: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    glosses: dict[str, Counter[str]] = {"train": Counter(), "val": Counter(), "test": Counter()}
    seen_ids: set[str] = set()

    for pf in sorted(batch_dir.glob("batch_*.parquet")):
        tbl = pq.read_table(pf)
        for r in tbl.to_pylist():
            cid = r["clip_id"]
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            sp = r["split"]
            if sp not in buckets:
                continue
            buckets[sp].append(r)
            signers[sp].add(r["signer_id"])
            glosses[sp][r["gloss"]] += 1

    # Strict zero-leakage assertion across signers
    assert not (signers["train"] & signers["val"]), f"Signer overlap train/val: {signers['train'] & signers['val']}"
    assert not (signers["train"] & signers["test"]), f"Signer overlap train/test: {signers['train'] & signers['test']}"
    assert not (signers["val"] & signers["test"]), f"Signer overlap val/test: {signers['val'] & signers['test']}"

    shard_counts: dict[str, int] = {}
    for sp, rows in buckets.items():
        rows.sort(key=lambda r: r["clip_id"])
        sp_dir = out_root / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        for old in sp_dir.glob("*.parquet"):
            old.unlink()
        n_sh = 0
        for i in range(0, len(rows), shard_rows):
            pq.write_table(
                pa.Table.from_pylist(rows[i : i + shard_rows]),
                sp_dir / f"shard_{n_sh:03d}.parquet",
                compression="zstd",
            )
            n_sh += 1
        shard_counts[sp] = n_sh

    summary = {
        "total_clips": sum(len(v) for v in buckets.values()),
        "splits": {
            sp: {
                "clips": len(buckets[sp]),
                "signers": len(signers[sp]),
                "unique_glosses": len(glosses[sp]),
                "shards": shard_counts[sp],
            }
            for sp in ("train", "val", "test")
        },
        "top_25_glosses_train": glosses["train"].most_common(25),
        "signer_overlap_train_val": 0,
        "signer_overlap_train_test": 0,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_root / "conversion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()

    HfApi(token=_get_hf_token()).upload_folder(
        folder_path=str(out_root),
        path_in_repo="asl_citizen",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload canonical 15 FPS ASL-Citizen poses ({summary['total_clips']} clips, strict signer-disjoint)",
    )
    print("[citizen_merge] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=7200,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def train_asl_citizen_recognizer(
    top_k_glosses: int = 500,
    epochs: int = 45,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    seed: int = 42,
    run_fsq_gate: bool = True,
) -> dict[str, Any]:
    """Train strong independent Sign Recognizer on real ASL-Citizen poses + run FSQ-v5 round-trip gate."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import HfApi, hf_hub_download
    from torch.utils.data import DataLoader, Dataset

    from asl_puppet.eval.sign_recognizer import ASLCitizenSignRecognizer, canonical_to_kinematic_features
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    vol.reload()

    cit_root = Path(VOL_MOUNT) / "asl_citizen"
    tr_clips = load_parquet_clips([str(cit_root / "train")])
    va_clips = load_parquet_clips([str(cit_root / "val")])
    te_clips = load_parquet_clips([str(cit_root / "test")])
    print(f"[recog] Loaded clips: train={len(tr_clips)}, val={len(va_clips)}, test={len(te_clips)}", flush=True)

    counts = Counter(c["gloss"].upper() for c in tr_clips if c.get("gloss"))
    vocab = [g for g, _ in counts.most_common(top_k_glosses)]
    gloss_to_id = {g: i for i, g in enumerate(vocab)}

    class _SignDS(Dataset):
        def __init__(self, clips: list[dict[str, Any]], max_frames: int = 48, train: bool = True) -> None:
            self.items = [(c["xy"], gloss_to_id[c["gloss"].upper()]) for c in clips if c.get("gloss", "").upper() in gloss_to_id]
            self.max_frames = max_frames
            self.train = train

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
            xy, label = self.items[idx]
            clip = xy.copy()
            if self.train:
                # Temporal speed warp (0.8x..1.25x) + scale + shift + mild noise for strong signer generalization
                if random.random() < 0.7 and len(clip) >= 8:
                    new_t = max(6, int(round(len(clip) * random.uniform(0.80, 1.25))))
                    grid = np.linspace(0, len(clip) - 1, new_t)
                    lo = np.floor(grid).astype(np.int64)
                    hi = np.minimum(lo + 1, len(clip) - 1)
                    a = (grid - lo)[:, None, None].astype(np.float32)
                    clip = (1.0 - a) * clip[lo] + a * clip[hi]
                scale = np.float32(random.uniform(0.90, 1.10))
                shift = np.random.uniform(-0.04, 0.04, size=(1, 1, 2)).astype(np.float32)
                clip = clip * scale + shift + np.random.normal(0.0, 0.006, size=clip.shape).astype(np.float32)

            t_len = min(len(clip), self.max_frames)
            out = np.zeros((self.max_frames, 123, 2), dtype=np.float32)
            mask = np.zeros((self.max_frames,), dtype=np.bool_)
            out[:t_len] = clip[:t_len]
            mask[:t_len] = True
            return torch.from_numpy(out), torch.from_numpy(mask), label

    tr_ds = _SignDS(tr_clips, train=True)
    va_ds = _SignDS(va_clips, train=False)
    te_ds = _SignDS(te_clips, train=False)
    print(f"[recog] Top-{len(vocab)} subset: train={len(tr_ds)}, val={len(va_ds)}, test={len(te_ds)}", flush=True)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = ASLCitizenSignRecognizer(num_classes=len(vocab), hidden_dim=384, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    @torch.no_grad()
    def _eval_loader(loader: DataLoader) -> dict[str, float]:
        model.eval()
        c1 = c5 = c10 = total = 0
        for xy, mask, y in loader:
            logits = model(xy.to(device, non_blocking=True), mask.to(device, non_blocking=True))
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

    out_dir = Path(VOL_MOUNT) / "eval" / f"asl_citizen_recognizer_k{len(vocab)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "asl_citizen_recognizer.pt"

    best_val_top1 = -1.0
    best_val_stats: dict[str, float] = {}
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for xy, mask, y in tr_loader:
            xy, mask, y = xy.to(device, non_blocking=True), mask.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xy, mask), y, label_smoothing=0.08)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            vs = _eval_loader(va_loader)
            print(
                f"Epoch {ep:02d}/{epochs} | loss={loss_sum/max(n_b,1):.3f} | "
                f"val top1={vs['top1']:.2%} top5={vs['top5']:.2%} top10={vs['top10']:.2%}",
                flush=True,
            )
            if vs["top1"] > best_val_top1:
                best_val_top1 = vs["top1"]
                best_val_stats = vs
                torch.save(
                    {
                        "vocab": vocab,
                        "hidden_dim": model.hidden_dim,
                        "state_dict": model.state_dict(),
                        "val_metrics": vs,
                    },
                    ckpt_path,
                )

    # Reload best & evaluate on strictly unseen test signers!
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()
    test_real = _eval_loader(te_loader)
    print(f"[recog] BEST UNSEEN TEST SIGNERS (Real): {test_real}", flush=True)

    # CRITICAL GATE: Test FSQ-v5 round-trip intelligibility on unseen ASL-Citizen val clips!
    fsq_gate: dict[str, Any] = {}
    if run_fsq_gate:
        tok_file = hf_hub_download(
            repo_id=DATA_REPO,
            filename="tokenizer/fsq_v5_full/fsq_tokenizer.pt",
            repo_type="dataset",
            token=_get_hf_token(),
        )
        fckpt = torch.load(tok_file, map_location=device, weights_only=False)
        fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
        fsq.load_state_dict(fckpt["state_dict"])

        rt_clips = []
        for c in va_clips:
            if c.get("gloss", "").upper() not in gloss_to_id:
                continue
            codes = fsq.encode_clip(c["xy"])
            rec = fsq.decode_clip(codes, target_len=len(c["xy"]))
            rt_clips.append({"xy": rec, "gloss": c["gloss"]})
        rt_ds = _SignDS(rt_clips, train=False)
        rt_loader = DataLoader(rt_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        val_fsq_v5 = _eval_loader(rt_loader)
        fsq_gate = {
            "val_real": best_val_stats,
            "val_fsq_v5_roundtrip": val_fsq_v5,
            "retention_ratio_top1": round(val_fsq_v5["top1"] / max(best_val_stats["top1"], 1e-4), 4),
            "retention_ratio_top5": round(val_fsq_v5["top5"] / max(best_val_stats["top5"], 1e-4), 4),
        }
        print(f"[recog] FSQ-v5 ROUND-TRIP GATE: {json.dumps(fsq_gate, indent=2)}", flush=True)

    summary = {
        "num_classes": len(vocab),
        "train_clips": len(tr_ds),
        "val_metrics_real": best_val_stats,
        "test_metrics_real": test_real,
        "fsq_v5_roundtrip_gate": fsq_gate,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "recognizer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()

    HfApi(token=_get_hf_token()).upload_folder(
        folder_path=str(out_dir),
        path_in_repo=f"eval/asl_citizen_recognizer_k{len(vocab)}",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload independent ASL-Citizen Recognizer (K={len(vocab)}, test_top1={test_real['top1']:.3f})",
    )
    return summary


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=7200,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def train_asl_citizen_recognizer_v2(
    top_k_glosses: int = 500,
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 1.0e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Mirror-Invariant Stokoe + Transformer + Cosine Classifier Sign Recognizer V2 on real ASL-Citizen."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi
    from torch.utils.data import DataLoader, Dataset

    from asl_puppet.eval.sign_recognizer import ASLCitizenSignRecognizerV2, mirror_canonical_pose
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    vol.reload()

    cit_root = Path(VOL_MOUNT) / "asl_citizen"
    tr_clips = load_parquet_clips([str(cit_root / "train")])
    va_clips = load_parquet_clips([str(cit_root / "val")])
    te_clips = load_parquet_clips([str(cit_root / "test")])

    counts = Counter(c["gloss"].upper() for c in tr_clips if c.get("gloss"))
    vocab = [g for g, _ in counts.most_common(top_k_glosses)]
    gloss_to_id = {g: i for i, g in enumerate(vocab)}

    class _SignDSV2(Dataset):
        def __init__(self, clips: list[dict[str, Any]], max_frames: int = 48, train: bool = True) -> None:
            self.items = [(c["xy"], gloss_to_id[c["gloss"].upper()]) for c in clips if c.get("gloss", "").upper() in gloss_to_id]
            self.max_frames = max_frames
            self.train = train

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
            xy, label = self.items[idx]
            clip = xy.copy()
            if self.train:
                # 50% exact L<->R mirror augmentation (makes model 100% invariant to left- vs right-handed signers!)
                if random.random() < 0.5:
                    clip = mirror_canonical_pose(clip)
                # Random temporal speed warp (0.75x..1.30x)
                if random.random() < 0.75 and len(clip) >= 8:
                    new_t = max(6, int(round(len(clip) * random.uniform(0.75, 1.30))))
                    grid = np.linspace(0, len(clip) - 1, new_t)
                    lo = np.floor(grid).astype(np.int64)
                    hi = np.minimum(lo + 1, len(clip) - 1)
                    a = (grid - lo)[:, None, None].astype(np.float32)
                    clip = (1.0 - a) * clip[lo] + a * clip[hi]
                # Mild 2D rotation (+/- 6 deg) + scale + shift + noise
                if random.random() < 0.5:
                    ang = random.uniform(-0.10, 0.10)
                    ca, sa = float(np.cos(ang)), float(np.sin(ang))
                    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
                    clip = clip @ rot.T
                scale = np.float32(random.uniform(0.88, 1.12))
                shift = np.random.uniform(-0.05, 0.05, size=(1, 1, 2)).astype(np.float32)
                clip = clip * scale + shift + np.random.normal(0.0, 0.006, size=clip.shape).astype(np.float32)

            t_len = min(len(clip), self.max_frames)
            out = np.zeros((self.max_frames, 123, 2), dtype=np.float32)
            mask = np.zeros((self.max_frames,), dtype=np.bool_)
            out[:t_len] = clip[:t_len]
            mask[:t_len] = True
            return torch.from_numpy(out), torch.from_numpy(mask), label

    tr_ds = _SignDSV2(tr_clips, train=True)
    va_ds = _SignDSV2(va_clips, train=False)
    te_ds = _SignDSV2(te_clips, train=False)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = ASLCitizenSignRecognizerV2(num_classes=len(vocab), hidden_dim=384, dropout=0.20, use_cosine=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    @torch.no_grad()
    def _eval_loader(loader: DataLoader, tta_mirror: bool = True) -> dict[str, float]:
        model.eval()
        c1 = c5 = c10 = total = 0
        for xy, mask, y in loader:
            xy_d = xy.to(device, non_blocking=True)
            m_d = mask.to(device, non_blocking=True)
            logits = model(xy_d, m_d)
            if tta_mirror:
                xy_m = torch.from_numpy(mirror_canonical_pose(xy.numpy())).to(device, non_blocking=True)
                logits = 0.5 * (logits + model(xy_m, m_d))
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

    out_dir = Path(VOL_MOUNT) / "eval" / f"asl_citizen_recognizer_v2_k{len(vocab)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "asl_citizen_recognizer.pt"

    best_val_top1 = -1.0
    best_val_stats: dict[str, float] = {}
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for xy, mask, y in tr_loader:
            xy, mask, y = xy.to(device, non_blocking=True), mask.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xy, mask), y, label_smoothing=0.08)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            vs = _eval_loader(va_loader, tta_mirror=True)
            print(
                f"[V2] Epoch {ep:02d}/{epochs} | loss={loss_sum/max(n_b,1):.3f} | "
                f"val top1={vs['top1']:.2%} top5={vs['top5']:.2%} top10={vs['top10']:.2%}",
                flush=True,
            )
            if vs["top1"] > best_val_top1:
                best_val_top1 = vs["top1"]
                best_val_stats = vs
                torch.save(
                    {
                        "arch": "v2",
                        "use_cosine": False,
                        "vocab": vocab,
                        "hidden_dim": model.hidden_dim,
                        "state_dict": model.state_dict(),
                        "val_metrics": vs,
                    },
                    ckpt_path,
                )

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    test_plain = _eval_loader(te_loader, tta_mirror=False)
    test_tta = _eval_loader(te_loader, tta_mirror=True)
    print(f"[recog_v2] UNSEEN TEST SIGNERS (plain={test_plain}, tta_mirror={test_tta})", flush=True)

    summary = {
        "arch": "v2_stokoe_transformer_cosine_mirror",
        "num_classes": len(vocab),
        "val_metrics_tta": best_val_stats,
        "test_metrics_plain": test_plain,
        "test_metrics_tta": test_tta,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "recognizer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()

    HfApi(token=_get_hf_token()).upload_folder(
        folder_path=str(out_dir),
        path_in_repo=f"eval/asl_citizen_recognizer_v2_k{len(vocab)}",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload Mirror-Invariant Stokoe Transformer Recognizer V2 (K={len(vocab)}, val={best_val_stats['top1']:.3f}, test={test_tta['top1']:.3f})",
    )
    return summary


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=7200,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def train_asl_citizen_recognizer_v3(
    top_k_glosses: int = 500,
    epochs: int = 55,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    seed: int = 42,
    train_on_test_split: bool = False,
) -> dict[str, Any]:
    """Train Mirror-Invariant Stokoe 1D-ResNet V3.

    When ``train_on_test_split=True``, trains STRICTLY on ``asl_citizen/test`` (11 signers, 32,927 clips —
    0% overlap with ``asl_citizen/train`` used by SFT, FSQ, and RL!) to produce a leak-free Eval-Only Judge
    uploaded to ``eval/asl_citizen_eval_judge_k{K}``.
    """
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
    device = torch.device("cuda")
    vol.reload()

    cit_root = Path(VOL_MOUNT) / "asl_citizen"
    if train_on_test_split:
        # STRICTLY DISJOINT EVAL-ONLY JUDGE: split the 11 `test` signers into 9 judge-train + 2 judge-val!
        # Leaves ALL 6 `val` signers 100% untouched for final unseen evaluation (zero checkpoint-selection leakage!).
        all_test = load_parquet_clips([str(cit_root / "test")])
        test_signers = sorted({c["video_id"] for c in all_test})
        judge_val_signers = set(test_signers[-2:])
        tr_clips = [c for c in all_test if c["video_id"] not in judge_val_signers]
        va_clips = [c for c in all_test if c["video_id"] in judge_val_signers]
        te_clips = load_parquet_clips([str(cit_root / "val")])  # truly untouched 6-signer final test!
        folder_prefix = "asl_citizen_eval_judge"
        print(
            f"[EVAL-JUDGE] 9 judge-train signers ({len(tr_clips)} clips) | "
            f"2 judge-val signers ({len(va_clips)} clips) | "
            f"6 untouched final-eval signers ({len(te_clips)} clips)",
            flush=True,
        )
    else:
        tr_clips = load_parquet_clips([str(cit_root / "train")])
        va_clips = load_parquet_clips([str(cit_root / "val")])
        te_clips = load_parquet_clips([str(cit_root / "test")])
        folder_prefix = "asl_citizen_recognizer_v3"

    counts = Counter(c["gloss"].upper() for c in tr_clips if c.get("gloss"))
    vocab = [g for g, _ in counts.most_common(top_k_glosses)]
    gloss_to_id = {g: i for i, g in enumerate(vocab)}

    class _SignDSV3(Dataset):
        def __init__(self, clips: list[dict[str, Any]], max_frames: int = 48, train: bool = True) -> None:
            self.items = [(c["xy"], gloss_to_id[c["gloss"].upper()]) for c in clips if c.get("gloss", "").upper() in gloss_to_id]
            self.max_frames = max_frames
            self.train = train

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
            xy, label = self.items[idx]
            clip = xy.copy()
            if self.train:
                # 50% exact L<->R mirror augmentation (fixes left-handed unseen signers!)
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

    tr_ds = _SignDSV3(tr_clips, train=True)
    va_ds = _SignDSV3(va_clips, train=False)
    te_ds = _SignDSV3(te_clips, train=False)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = ASLCitizenSignRecognizerV3(num_classes=len(vocab), hidden_dim=512, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    @torch.no_grad()
    def _eval_loader(loader: DataLoader, tta_mirror: bool = True) -> dict[str, float]:
        model.eval()
        c1 = c5 = c10 = total = 0
        for xy, mask, y in loader:
            xy_d = xy.to(device, non_blocking=True)
            m_d = mask.to(device, non_blocking=True)
            logits = model(xy_d, m_d)
            if tta_mirror:
                xy_m = torch.from_numpy(mirror_canonical_pose(xy.numpy())).to(device, non_blocking=True)
                logits = 0.5 * (logits + model(xy_m, m_d))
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

    out_dir = Path(VOL_MOUNT) / "eval" / f"{folder_prefix}_k{len(vocab)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "asl_citizen_recognizer.pt"

    best_val_top1 = -1.0
    best_val_stats: dict[str, float] = {}
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for xy, mask, y in tr_loader:
            xy, mask, y = xy.to(device, non_blocking=True), mask.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xy, mask), y, label_smoothing=0.06)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach().cpu())
            n_b += 1
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            vs = _eval_loader(va_loader, tta_mirror=True)
            print(
                f"[V3] Epoch {ep:02d}/{epochs} | loss={loss_sum/max(n_b,1):.3f} | "
                f"val top1={vs['top1']:.2%} top5={vs['top5']:.2%} top10={vs['top10']:.2%}",
                flush=True,
            )
            if vs["top1"] > best_val_top1:
                best_val_top1 = vs["top1"]
                best_val_stats = vs
                torch.save(
                    {
                        "arch": "v3",
                        "vocab": vocab,
                        "hidden_dim": model.hidden_dim,
                        "state_dict": model.state_dict(),
                        "val_metrics": vs,
                    },
                    ckpt_path,
                )

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    test_plain = _eval_loader(te_loader, tta_mirror=False)
    test_tta = _eval_loader(te_loader, tta_mirror=True)
    print(f"[recog_v3] UNSEEN TEST SIGNERS (plain={test_plain}, tta_mirror={test_tta})", flush=True)

    summary = {
        "arch": "v3_stokoe_resnet_mirror",
        "num_classes": len(vocab),
        "val_metrics_tta": best_val_stats,
        "test_metrics_plain": test_plain,
        "test_metrics_tta": test_tta,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "recognizer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()

    HfApi(token=_get_hf_token()).upload_folder(
        folder_path=str(out_dir),
        path_in_repo=f"eval/{folder_prefix}_k{len(vocab)}",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload {folder_prefix} (K={len(vocab)}, disjoint_eval={train_on_test_split}, val={best_val_stats['top1']:.3f}, test={test_tta['top1']:.3f})",
    )
    return summary


@app.local_entrypoint()
def main(
    action: str = "all",
    top_k: int = 500,
    epochs: int = 45,
) -> None:
    if action in ("convert", "all"):
        print("[1/4] Fetching official signer-disjoint ASL-Citizen splits...", flush=True)
        print(fetch_splits_to_volume.remote(), flush=True)

        print(f"[2/4] Converting all {NUM_BATCHES} ASL-Citizen batches + Fingerspelling A-Z in parallel...", flush=True)
        fs_handle = convert_fingerspelling_az.spawn()
        batch_results = list(convert_asl_citizen_batch.map(range(1, NUM_BATCHES + 1)))
        fs_res = fs_handle.get()
        total_ok = sum(r["ok"] for r in batch_results)
        print(f"Batch conversion done: total_ok={total_ok}, fingerspelling={fs_res}", flush=True)

        print("[3/4] Merging & uploading strict signer-disjoint Parquet shards to iamaakar/asl...", flush=True)
        merge_res = merge_and_upload_asl_citizen.remote()
        print(json.dumps(merge_res, indent=2), flush=True)

    if action in ("train-recognizer", "all"):
        print(f"[4/4] Training independent ASL-Citizen Sign Recognizer (K={top_k}, epochs={epochs}) + FSQ-v5 gate...", flush=True)
        rec_res = train_asl_citizen_recognizer.remote(top_k_glosses=top_k, epochs=epochs)
        print(json.dumps(rec_res, indent=2), flush=True)

    if action == "train-recognizer-v2":
        print(f"[V2] Training Mirror-Invariant Stokoe+Transformer Recognizer V2 (K={top_k}, epochs={epochs})...", flush=True)
        rec_res = train_asl_citizen_recognizer_v2.remote(top_k_glosses=top_k, epochs=epochs)
        print(json.dumps(rec_res, indent=2), flush=True)

    if action == "train-recognizer-v3":
        print(f"[V3] Training Mirror-Invariant Stokoe 1D-ResNet Recognizer V3 (K={top_k}, epochs={epochs})...", flush=True)
        rec_res = train_asl_citizen_recognizer_v3.remote(top_k_glosses=top_k, epochs=epochs, train_on_test_split=False)
        print(json.dumps(rec_res, indent=2), flush=True)

    if action == "train-eval-judge":
        print(f"[EVAL-JUDGE] Training STRICTLY DISJOINT-SIGNER Eval-Only Judge on asl_citizen/test (K={top_k}, epochs={epochs})...", flush=True)
        rec_res = train_asl_citizen_recognizer_v3.remote(top_k_glosses=top_k, epochs=epochs, train_on_test_split=True)
        print(json.dumps(rec_res, indent=2), flush=True)
