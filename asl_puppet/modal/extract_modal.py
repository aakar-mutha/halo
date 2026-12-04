"""Modal distributed pose extraction & benchmark app for ASL Puppet (Gate 1).

Streams pre-sharded official How2Sign frontal RGB ``.tar`` archives directly from Hugging Face
(``bdanko/how2sign-rgb-front-clips``, 3 test shards / 32 train shards, ~1 GB each — zero Google Drive
rate limits and zero 31 GB pre-downloads!), runs DWPose/RTMW WholeBody on up to 10 parallel Modal
T4 or L4 containers, saves resumable Parquet shards to the persistent ``asl-puppet-data`` Volume,
and uploads all Parquet shards to ``iamaakar/asl`` in a single CPU commit.

Usage (from ``halo-private`` root):
  # 1. Run 2-min benchmark: --det-every 1 vs 15 on BOTH T4 and L4 in parallel (on test-0000.tar)
  modal run asl_puppet/modal/extract_modal.py --action benchmark --split test --n-clips 20

  # 2. Extract ALL How2Sign test (3 tar shards, 2,343 clips) + upload to iamaakar/asl/how2sign/test_v2
  modal run asl_puppet/modal/extract_modal.py --action extract --split test --gpu L4 --det-every 15

  # 3. Extract How2Sign train shards (e.g., first 16 shards ~15.5k clips, or all 32 shards ~31k clips)
  modal run asl_puppet/modal/extract_modal.py --action extract --split train --gpu L4 --shard-start 0 --shard-end 16 --det-every 15
  modal run asl_puppet/modal/extract_modal.py --action extract --split train --gpu L4 --shard-start 16 --shard-end 32 --det-every 15
"""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-extract"
VOLUME_NAME = "asl-puppet-data"
VOL_MOUNT = "/vol"
DEFAULT_HF_REPO = "iamaakar/asl"
SOURCE_TAR_REPO = "bdanko/how2sign-rgb-front-clips"
SOURCE_CSV_REPO = "aipieces/How2Sign"
MAX_GPU_CONTAINERS = 10

SPLIT_TAR_COUNTS: dict[str, int] = {
    "val": 2,    # val-0000.tar .. val-0001.tar (1,739 clips)
    "test": 3,   # test-0000.tar .. test-0002.tar (2,343 clips)
    "train": 32, # train-0000.tar .. train-0031.tar (31,047 clips)
}

SPLIT_REPO_SUBDIR: dict[str, str] = {
    "val": "how2sign/val_v2",
    "test": "how2sign/test_v2",
    "train": "how2sign/train_v2",
}

# Modal hourly rates (USD/hr, approximate including 4 vCPU + 8 GiB RAM overhead)
GPU_HOURLY_USD = {
    "T4": 0.54 + 0.09,
    "L4": 0.74 + 0.09,
}

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

# Keep image definitions identical to cached Modal layers so code edits rebuild in <2s
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("gdown", "huggingface_hub", "pyarrow", "numpy")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install(
        "numpy",
        "opencv-python-headless",
        "pyarrow",
        "huggingface_hub",
        "rtmlib",
    )
    .run_commands(
        "pip uninstall -y onnxruntime onnxruntime-gpu || true",
        "pip install --no-cache-dir 'onnxruntime-gpu==1.22.0'",
        "python -c \"from rtmlib import Wholebody; Wholebody(to_openpose=False, mode='balanced', backend='onnxruntime', device='cpu')\"",
    )
    .env({"PYTHONPATH": "/root"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)


def _get_hf_token(required: bool = True) -> str | None:
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or ""
    ).strip()
    if required and not token:
        raise RuntimeError(
            "No HF token found in environment (expected HF_TOKEN or HUGGING_FACE_HUB_TOKEN from huggingface-secret)."
        )
    return token or None


def _tar_filename(split: str, shard_idx: int) -> str:
    return f"{split}-{shard_idx:04d}.tar"


def _load_realigned_csv(split: str, tmp_root: Path) -> dict[str, dict[str, str]]:
    from huggingface_hub import hf_hub_download

    from asl_puppet.data.extract_poses import load_how2sign_metadata

    csv_name = f"how2sign_realigned_{split}.csv"
    csv_path = Path(
        hf_hub_download(
            repo_id=SOURCE_CSV_REPO,
            filename=csv_name,
            repo_type="dataset",
            local_dir=str(tmp_root),
            token=_get_hf_token(required=False),
        )
    )
    return load_how2sign_metadata(csv_path)


def _download_tar_shard(split: str, shard_idx: int, tmp_root: Path) -> Path:
    from huggingface_hub import hf_hub_download

    tar_name = _tar_filename(split, shard_idx)
    t0 = time.time()
    p = Path(
        hf_hub_download(
            repo_id=SOURCE_TAR_REPO,
            filename=tar_name,
            repo_type="dataset",
            local_dir=str(tmp_root),
            token=_get_hf_token(required=False),
        )
    )
    print(f"[hf] Downloaded {tar_name} ({p.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return p


def _iter_tar_clips(
    tar_path: Path,
    split: str,
    csv_meta: dict[str, dict[str, str]],
    *,
    max_clips: int | None = None,
    sub_start: int = 0,
    sub_end: int | None = None,
):
    """Yield (ClipSpec, mp4_bytes) pairs from a WebDataset .tar shard in deterministic order."""
    from asl_puppet.data.extract_poses import ClipSpec

    # First pass over tar headers (fast sequential scan) to pair .mp4 and .json metadata
    json_meta: dict[str, dict[str, Any]] = {}
    mp4_members: list[tarfile.TarInfo] = []
    with tarfile.open(tar_path, "r:") as tf:
        for member in tf:
            if not member.isfile():
                continue
            if member.name.endswith(".json"):
                stem = Path(member.name).stem
                fobj = tf.extractfile(member)
                if fobj is not None:
                    try:
                        json_meta[stem] = json.loads(fobj.read().decode("utf-8", errors="replace"))
                    except Exception:
                        pass
            elif member.name.lower().endswith(".mp4"):
                mp4_members.append(member)

    mp4_members.sort(key=lambda m: m.name)
    if sub_start > 0 or sub_end is not None:
        mp4_members = mp4_members[max(sub_start, 0) : sub_end]
    if max_clips is not None:
        mp4_members = mp4_members[:max_clips]

    wanted = {m.name for m in mp4_members}
    with tarfile.open(tar_path, "r:") as tf:
        for member in tf:
            if member.name not in wanted:
                continue
            stem = Path(member.name).stem
            c_meta = csv_meta.get(stem, {})
            j_meta = json_meta.get(stem, {})
            english = (c_meta.get("english") or j_meta.get("SENTENCE") or "").strip()
            video_id = (c_meta.get("video_id") or j_meta.get("VIDEO_ID") or "").strip()
            spec = ClipSpec(
                clip_id=stem,
                source_path=member.name,
                dataset="how2sign",
                split=split,
                english=english,
                video_id=video_id,
            )
            fobj = tf.extractfile(member)
            if fobj is not None:
                yield spec, fobj.read()


def _run_benchmark_body(split: str, n_clips: int, gpu_label: str) -> dict[str, Any]:
    """Compare --det-every 1 vs --det-every 15 on the exact same N clips on one GPU."""
    import numpy as np

    from asl_puppet.data.extract_poses import RTMLibWholeBodyExtractor, sample_video_frames
    from asl_puppet.data.pose_schema import (
        IDX_LWRIST,
        IDX_RWRIST,
        SLICE_FACE,
        SLICE_LHAND,
        SLICE_RHAND,
        canonicalize_wholebody_clip,
    )

    with tempfile.TemporaryDirectory(prefix="asl_bench_") as td:
        td_path = Path(td)
        csv_meta = _load_realigned_csv(split, td_path)
        tar_path = _download_tar_shard(split, 0, td_path)

        decoded: list[tuple[str, list[np.ndarray], float]] = []
        for spec, mp4_bytes in _iter_tar_clips(tar_path, split, csv_meta, max_clips=n_clips):
            tmp_vid = td_path / f"{spec.clip_id}.mp4"
            tmp_vid.write_bytes(mp4_bytes)
            frames, fps = sample_video_frames(tmp_vid, target_fps=15.0)
            tmp_vid.unlink(missing_ok=True)
            if len(frames) >= 4:
                decoded.append((spec.clip_id, frames, fps))

    total_frames = sum(len(fr) for _, fr, _ in decoded)

    ext1 = RTMLibWholeBodyExtractor(mode="balanced", device="cuda", det_every=1)
    ext1.extract_frames(decoded[0][1][:4])

    t0 = time.time()
    clips_d1 = []
    for _, frames, fps in decoded:
        kps, scs = ext1.extract_frames(frames)
        clips_d1.append(canonicalize_wholebody_clip(kps, scs, fps=fps, conf_thresh=0.55, enforce_bone_lengths=False))
    t_d1 = time.time() - t0

    ext15 = RTMLibWholeBodyExtractor(mode="balanced", device="cuda", det_every=15)
    ext15.extract_frames(decoded[0][1][:4])

    t0 = time.time()
    clips_d15 = []
    for _, frames, fps in decoded:
        kps, scs = ext15.extract_frames(frames)
        clips_d15.append(canonicalize_wholebody_clip(kps, scs, fps=fps, conf_thresh=0.55, enforce_bone_lengths=False))
    t_d15 = time.time() - t0

    wrist_errs = []
    hand_local_errs = []
    face_local_errs = []
    brow_corrs = []
    for c1, c15 in zip(clips_d1, clips_d15):
        for w_idx in (IDX_LWRIST, IDX_RWRIST):
            mask = (c1.conf[:, w_idx] > 0.01) & (c15.conf[:, w_idx] > 0.01)
            if mask.any():
                wrist_errs.append(np.linalg.norm(c1.xy[mask, w_idx] - c15.xy[mask, w_idx], axis=-1))
        for sl, w_idx in ((SLICE_LHAND, IDX_LWRIST), (SLICE_RHAND, IDX_RWRIST)):
            h1 = c1.xy[:, sl] - c1.xy[:, w_idx : w_idx + 1]
            h15 = c15.xy[:, sl] - c15.xy[:, w_idx : w_idx + 1]
            mask = (c1.conf[:, sl] > 0.01) & (c15.conf[:, sl] > 0.01)
            if mask.any():
                hand_local_errs.append(np.linalg.norm(h1 - h15, axis=-1)[mask])
        f1 = c1.xy[:, SLICE_FACE] - c1.xy[:, SLICE_FACE].mean(axis=1, keepdims=True)
        f15 = c15.xy[:, SLICE_FACE] - c15.xy[:, SLICE_FACE].mean(axis=1, keepdims=True)
        face_local_errs.append(np.linalg.norm(f1 - f15, axis=-1).reshape(-1))
        b1, b15 = c1.nmm["brow_raise"], c15.nmm["brow_raise"]
        if np.std(b1) > 1e-6 and np.std(b15) > 1e-6:
            brow_corrs.append(float(np.corrcoef(b1, b15)[0, 1]))

    w_all = np.concatenate(wrist_errs) if wrist_errs else np.array([0.0])
    h_all = np.concatenate(hand_local_errs) if hand_local_errs else np.array([0.0])
    f_all = np.concatenate(face_local_errs) if face_local_errs else np.array([0.0])

    fps_d1 = total_frames / max(t_d1, 1e-6)
    fps_d15 = total_frames / max(t_d15, 1e-6)
    avg_frames = total_frames / max(len(decoded), 1)
    rate = GPU_HOURLY_USD.get(gpu_label, 0.70)

    def _est_usd(n_total_clips: int, fps_val: float) -> float:
        # Use How2Sign measured 91.3 avg frames/clip for full-dataset cost projection
        hrs = (n_total_clips * 91.3) / max(fps_val, 1e-6) / 3600.0
        return round(hrs * rate, 2)

    return {
        "gpu": gpu_label,
        "split": split,
        "n_clips": len(decoded),
        "total_frames": total_frames,
        "avg_frames_sample": round(avg_frames, 1),
        "det1_fps": round(fps_d1, 2),
        "det15_fps": round(fps_d15, 2),
        "speedup_d15_vs_d1": round(fps_d15 / max(fps_d1, 1e-6), 2),
        "wrist_diff_mean": round(float(w_all.mean()), 5),
        "wrist_diff_p95": round(float(np.percentile(w_all, 95)), 5),
        "hand_local_diff_mean": round(float(h_all.mean()), 5),
        "hand_local_diff_p95": round(float(np.percentile(h_all, 95)), 5),
        "face_local_diff_mean": round(float(f_all.mean()), 5),
        "brow_raise_corr_d1_vs_d15": round(float(np.mean(brow_corrs)) if brow_corrs else 0.0, 4),
        "est_usd_test_2343_d15": _est_usd(2343, fps_d15),
        "est_usd_train_15k_d15": _est_usd(15000, fps_d15),
        "est_usd_train_31k_d15": _est_usd(31047, fps_d15),
        "est_usd_train_15k_d1": _est_usd(15000, fps_d1),
    }


@app.function(
    image=gpu_image,
    gpu="T4",
    cpu=4,
    memory=8192,
    timeout=900,
    secrets=[hf_secret],
)
def benchmark_t4(split: str = "test", n_clips: int = 20) -> dict[str, Any]:
    return _run_benchmark_body(split, n_clips, "T4")


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=4,
    memory=8192,
    timeout=900,
    secrets=[hf_secret],
)
def benchmark_l4(split: str = "test", n_clips: int = 20) -> dict[str, Any]:
    return _run_benchmark_body(split, n_clips, "L4")


def _extract_tar_shard_body(
    split: str,
    shard_idx: int,
    det_every: int,
    target_fps: float,
    conf_thresh: float,
    force: bool,
) -> dict[str, Any]:
    """Download one ~1 GB .tar shard from HF, extract poses on GPU, persist Parquet to /vol."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from asl_puppet.data.extract_poses import (
        RTMLibWholeBodyExtractor,
        canonical_clip_to_parquet_row,
        sample_video_frames,
    )
    from asl_puppet.data.pose_schema import canonicalize_wholebody_clip

    shard_tag = f"{split}_{shard_idx:04d}"
    out_dir = Path(VOL_MOUNT) / "poses" / split / shard_tag
    done_marker = out_dir / "DONE.json"

    vol.reload()
    if done_marker.exists() and not force:
        prev = json.loads(done_marker.read_text(encoding="utf-8"))
        print(
            f"[{shard_tag}] Already DONE ({prev.get('ok')} ok, {prev.get('frames')} frames); skipping.",
            flush=True,
        )
        return prev

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.parquet"):
        stale.unlink(missing_ok=True)

    t0 = time.time()
    extractor = RTMLibWholeBodyExtractor(mode="balanced", device="cuda", det_every=det_every)
    rows_buf: list[dict[str, Any]] = []
    part_idx = 0
    ok_count = 0
    fail_count = 0
    total_frames = 0

    def _flush() -> None:
        nonlocal part_idx, rows_buf
        if not rows_buf:
            return
        out_file = out_dir / f"poses_{shard_tag}_p{part_idx:02d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows_buf), out_file, compression="zstd")
        rows_buf = []
        part_idx += 1

    with tempfile.TemporaryDirectory(prefix=f"asl_{shard_tag}_") as td:
        td_path = Path(td)
        csv_meta = _load_realigned_csv(split, td_path)
        tar_path = _download_tar_shard(split, shard_idx, td_path)

        t_proc = time.time()
        for idx, (spec, mp4_bytes) in enumerate(_iter_tar_clips(tar_path, split, csv_meta), start=1):
            tmp_vid = td_path / f"cur_{idx}.mp4"
            try:
                tmp_vid.write_bytes(mp4_bytes)
                frames, actual_fps = sample_video_frames(tmp_vid, target_fps=target_fps)
                if len(frames) < 4:
                    fail_count += 1
                    continue
                kps, scs = extractor.extract_frames(frames)
                clip = canonicalize_wholebody_clip(
                    kps,
                    scs,
                    fps=actual_fps,
                    conf_thresh=conf_thresh,
                    enforce_bone_lengths=False,
                )
                rows_buf.append(canonical_clip_to_parquet_row(spec, clip))
                ok_count += 1
                total_frames += len(frames)
                if len(rows_buf) >= 500:
                    _flush()
            except Exception as exc:
                fail_count += 1
                if fail_count <= 5:
                    print(f"[{shard_tag}] Clip {spec.clip_id} failed: {exc}", flush=True)
            finally:
                tmp_vid.unlink(missing_ok=True)

            if idx % 100 == 0:
                dt = max(time.time() - t_proc, 1e-6)
                print(
                    f"[{shard_tag}] {idx} clips | ok={ok_count} fail={fail_count} | {total_frames / dt:.1f} FPS",
                    flush=True,
                )

    _flush()
    elapsed = time.time() - t0
    proc_elapsed = time.time() - t_proc
    res = {
        "shard_tag": shard_tag,
        "split": split,
        "shard_idx": shard_idx,
        "det_every": det_every,
        "ok": ok_count,
        "fail": fail_count,
        "frames": total_frames,
        "parts_written": part_idx,
        "elapsed_sec": round(elapsed, 1),
        "proc_fps": round(total_frames / max(proc_elapsed, 1e-6), 2),
    }
    done_marker.write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[{shard_tag}] DONE: {res}", flush=True)
    return res


@app.function(
    image=gpu_image,
    gpu="T4",
    cpu=4,
    memory=8192,
    max_containers=MAX_GPU_CONTAINERS,
    timeout=7200,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def extract_tar_t4(
    split: str,
    shard_idx: int,
    det_every: int = 15,
    target_fps: float = 15.0,
    conf_thresh: float = 0.55,
    force: bool = False,
) -> dict[str, Any]:
    return _extract_tar_shard_body(split, shard_idx, det_every, target_fps, conf_thresh, force)


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=4,
    memory=8192,
    max_containers=MAX_GPU_CONTAINERS,
    timeout=7200,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def extract_tar_l4(
    split: str,
    shard_idx: int,
    det_every: int = 15,
    target_fps: float = 15.0,
    conf_thresh: float = 0.55,
    force: bool = False,
) -> dict[str, Any]:
    return _extract_tar_shard_body(split, shard_idx, det_every, target_fps, conf_thresh, force)


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def upload_split_to_hf(
    split: str,
    repo_id: str = DEFAULT_HF_REPO,
    repo_subdir: str | None = None,
) -> dict[str, Any]:
    """Consolidate all completed shard Parquets for a split and upload to Hugging Face in ONE commit."""
    from huggingface_hub import HfApi

    vol.reload()
    subdir = repo_subdir or SPLIT_REPO_SUBDIR[split]
    poses_root = Path(VOL_MOUNT) / "poses" / split
    if not poses_root.exists():
        raise FileNotFoundError(f"No extracted poses found at {poses_root}")

    token = _get_hf_token(required=True)
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)

    shard_summaries = []
    parquet_files: list[Path] = []
    for shard_dir in sorted(poses_root.glob(f"{split}_*")):
        done_file = shard_dir / "DONE.json"
        if done_file.exists():
            shard_summaries.append(json.loads(done_file.read_text(encoding="utf-8")))
        parquet_files.extend(sorted(shard_dir.glob("*.parquet")))

    if not parquet_files:
        raise RuntimeError(f"Found 0 .parquet files under {poses_root}")

    total_ok = sum(s.get("ok", 0) for s in shard_summaries)
    total_fail = sum(s.get("fail", 0) for s in shard_summaries)
    total_frames = sum(s.get("frames", 0) for s in shard_summaries)
    total_mb = sum(p.stat().st_size for p in parquet_files) / 1e6

    summary = {
        "dataset": "how2sign",
        "split": split,
        "source_repo": SOURCE_TAR_REPO,
        "repo_subdir": subdir,
        "total_ok": total_ok,
        "total_fail": total_fail,
        "total_frames": total_frames,
        "num_parquet_files": len(parquet_files),
        "total_mb": round(total_mb, 2),
        "shards": shard_summaries,
    }

    with tempfile.TemporaryDirectory() as stage_dir:
        stage = Path(stage_dir)
        for pf in parquet_files:
            shutil.copy2(pf, stage / pf.name)
        (stage / "extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        t0 = time.time()
        api.upload_folder(
            folder_path=str(stage),
            path_in_repo=subdir,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload Modal extracted {split} ({total_ok} clips, {len(parquet_files)} parquet files)",
        )
        upload_sec = round(time.time() - t0, 1)

    summary["upload_sec"] = upload_sec
    print(f"[upload] Uploaded {len(parquet_files)} files ({total_mb:.1f} MB) to {repo_id}/{subdir} in {upload_sec}s", flush=True)
    return summary


@app.function(
    image=cpu_image,
    cpu=2,
    memory=2048,
    timeout=14400,
    secrets=[hf_secret],
)
def orchestrate_extract(
    split: str,
    gpu: str = "L4",
    shard_start: int = 0,
    shard_end: int = 0,
    det_every: int = 15,
    repo_id: str = DEFAULT_HF_REPO,
    upload_hf: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Server-side orchestrator safe for ``modal run --detach`` (survives laptop sleep/disconnects)."""
    n_total = SPLIT_TAR_COUNTS[split]
    s0 = max(0, shard_start)
    s1 = min(n_total, shard_end) if shard_end > 0 else n_total
    if s1 <= s0:
        raise ValueError(f"Empty shard range [{s0}:{s1}] (split {split} has {n_total} tar shards)")

    tasks = [(split, idx, det_every, 15.0, 0.55, force) for idx in range(s0, s1)]
    print(
        f"[orchestrate] Fanning out {len(tasks)} tar shards ({split}-{s0:04d}..{s1 - 1:04d}) on Modal {gpu} "
        f"(max {MAX_GPU_CONTAINERS} concurrent, det_every={det_every})...",
        flush=True,
    )
    worker_fn = extract_tar_l4 if gpu.upper() == "L4" else extract_tar_t4
    t0 = time.time()
    results = list(worker_fn.starmap(tasks))
    wall_sec = round(time.time() - t0, 1)

    total_ok = sum(r["ok"] for r in results)
    total_fail = sum(r["fail"] for r in results)
    total_frames = sum(r["frames"] for r in results)
    print(
        f"[orchestrate] EXTRACTION COMPLETE for {split}[{s0}:{s1}] in {wall_sec}s wall-clock: "
        f"{total_ok} ok, {total_fail} fail, {total_frames} frames ({total_frames / max(wall_sec, 1e-6):.1f} eff FPS)",
        flush=True,
    )

    upload_summary = None
    if upload_hf:
        upload_summary = upload_split_to_hf.remote(split=split, repo_id=repo_id)
        print(f"[orchestrate] HF UPLOAD DONE: {upload_summary.get('num_parquet_files')} files, {upload_summary.get('total_ok')} clips", flush=True)

    return {
        "split": split,
        "shard_start": s0,
        "shard_end": s1,
        "gpu": gpu,
        "det_every": det_every,
        "wall_sec": wall_sec,
        "total_ok": total_ok,
        "total_fail": total_fail,
        "total_frames": total_frames,
        "shards": results,
        "upload": upload_summary,
    }


@app.function(
    image=cpu_image,
    cpu=2,
    memory=2048,
    timeout=21600,
    secrets=[hf_secret],
)
def orchestrate_all(
    gpu: str = "L4",
    det_every: int = 15,
    repo_id: str = DEFAULT_HF_REPO,
    force: bool = False,
) -> dict[str, Any]:
    """Server-side full pipeline safe for ``modal run --detach``: test -> train[0:16] -> train[16:32]."""
    out: dict[str, Any] = {}
    out["test"] = orchestrate_extract.remote(
        split="test", gpu=gpu, shard_start=0, shard_end=3, det_every=det_every, repo_id=repo_id, upload_hf=True, force=force
    )
    out["train_part1"] = orchestrate_extract.remote(
        split="train", gpu=gpu, shard_start=0, shard_end=16, det_every=det_every, repo_id=repo_id, upload_hf=True, force=force
    )
    out["train_part2"] = orchestrate_extract.remote(
        split="train", gpu=gpu, shard_start=16, shard_end=32, det_every=det_every, repo_id=repo_id, upload_hf=True, force=force
    )
    return out


@app.local_entrypoint()
def main(
    action: str = "benchmark",
    split: str = "test",
    gpu: str = "L4",
    shard_start: int = 0,
    shard_end: int = 0,
    det_every: int = 15,
    n_clips: int = 20,
    repo_id: str = DEFAULT_HF_REPO,
    upload_hf: bool = True,
    force: bool = False,
) -> None:
    """Orchestrate T4 vs L4 benchmark, 10-GPU sharded extraction from HF tars, and HF upload."""
    if action == "extract_all":
        summary = orchestrate_all.remote(gpu=gpu, det_every=det_every, repo_id=repo_id, force=force)
        print("\n=== FULL PIPELINE SUMMARY ===")
        print(json.dumps({k: {"ok": v["total_ok"], "fail": v["total_fail"], "wall_sec": v["wall_sec"]} for k, v in summary.items()}, indent=2))
        return

    if split not in SPLIT_TAR_COUNTS:
        raise ValueError(f"Unsupported split={split!r}; expected one of {list(SPLIT_TAR_COUNTS)}")

    if action == "benchmark":
        print(f"Launching T4 + L4 parallel benchmark ({n_clips} clips from {split}-0000.tar, det_every=1 vs 15)...")
        f_t4 = benchmark_t4.spawn(split=split, n_clips=n_clips)
        f_l4 = benchmark_l4.spawn(split=split, n_clips=n_clips)
        res_t4 = f_t4.get()
        res_l4 = f_l4.get()
        print("\n=== T4 vs L4 & --det-every 1 vs 15 BENCHMARK ===")
        print(json.dumps({"T4": res_t4, "L4": res_l4}, indent=2))
        return

    if action == "extract":
        summary = orchestrate_extract.remote(
            split=split,
            gpu=gpu,
            shard_start=shard_start,
            shard_end=shard_end,
            det_every=det_every,
            repo_id=repo_id,
            upload_hf=upload_hf,
            force=force,
        )
        print("\n=== ORCHESTRATED EXTRACTION SUMMARY ===")
        print(json.dumps(summary, indent=2))
        return

    if action == "upload":
        up = upload_split_to_hf.remote(split=split, repo_id=repo_id)
        print(json.dumps(up, indent=2))
        return

    raise ValueError(f"Unknown action={action!r}; choose benchmark | extract | upload")
