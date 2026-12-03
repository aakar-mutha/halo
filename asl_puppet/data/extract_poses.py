"""Zip-streaming, multi-GPU WholeBody pose extractor for How2Sign and ASL Citizen.

Designed to run smoothly on Kaggle T4x2 (73 GB /kaggle/tmp disk cap), Modal, or local CPU/GPU:
- Streams clips directly out of large .zip archives (e.g. train_rgb_front_clips.zip, ASL_Citizen.zip)
  without unzipping the full archive to disk.
- Uses ``rtmlib`` (DWPose / RTMPose WholeBody 133 keypoints on ONNXRuntime GPU/CPU) with zero MMPose build.
- Outputs compact Parquet shards (float16 canonical poses + NMM signals + quality stats) AND an optional
  JSON bundle for immediate Ceiling Test A inspection in ``asl_puppet/viewer/index.html``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import multiprocessing as mp
import os
import re
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from asl_puppet.data.pose_schema import CanonicalClip, canonicalize_wholebody_clip, clip_to_viewer_dict

logger = logging.getLogger(__name__)

_WH_WORDS = re.compile(r"\b(who|what|where|when|why|how|which|whose)\b", re.IGNORECASE)
_NEG_WORDS = re.compile(r"\b(no|not|never|none|nothing|nobody|neither|nor|don't|doesn't|didn't|won't|wouldn't|can't|cannot|isn't|aren't|wasn't|weren't|haven't|hasn't)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ClipSpec:
    clip_id: str
    source_path: str  # filesystem path OR member path inside zip
    dataset: str  # "how2sign" or "asl_citizen"
    split: str
    english: str = ""
    gloss: str = ""
    video_id: str = ""   # recording session (How2Sign VIDEO_ID)
    signer_id: str = ""  # true signer ID when provided (ASL Citizen Participant ID; empty for How2Sign)
    asl_lex_code: str = ""


def infer_linguistic_nmm_hint(english: str) -> str:
    """Lightweight text-side hint for slicing Questions & Negation clips during Gate 0 inspection."""
    text = (english or "").strip()
    if not text:
        return "neutral"
    tags: list[str] = []
    if "?" in text:
        tags.append("wh-q" if _WH_WORDS.search(text) else "yn-q")
    if _NEG_WORDS.search(text):
        tags.append("neg")
    return "+".join(tags) if tags else "neutral"


def load_how2sign_metadata(csv_path: Path) -> dict[str, dict[str, str]]:
    """Parse ``how2sign_realigned_{train,val,test}.csv`` (tab-delimited) keyed by SENTENCE_NAME."""
    meta: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        sample = f.read(2048)
        f.seek(0)
        delimiter = "\t" if "\t" in sample else ","
        reader = csv.DictReader(f, delimiter=delimiter)
        for row in reader:
            name = (row.get("SENTENCE_NAME") or row.get("sentence_name") or "").strip()
            if not name:
                continue
            meta[name] = {
                "english": (row.get("SENTENCE") or row.get("sentence") or "").strip(),
                "video_id": (row.get("VIDEO_ID") or "").strip(),
            }
    return meta


def load_asl_citizen_metadata(csv_path: Path) -> dict[str, dict[str, str]]:
    """Parse ASL Citizen split CSV (Participant ID, Video file, Gloss, ASL-LEX Code) keyed by stem."""
    meta: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vfile = (row.get("Video file") or row.get("video_file") or "").strip()
            if not vfile:
                continue
            stem = Path(vfile).stem
            meta[stem] = {
                "gloss": (row.get("Gloss") or row.get("gloss") or "").strip().upper(),
                "signer_id": (row.get("Participant ID") or row.get("participant_id") or "").strip(),
                "asl_lex_code": (row.get("ASL-LEX Code") or "").strip(),
            }
    return meta


def discover_clips(
    *,
    video_dir: Path | None,
    zip_path: Path | None,
    dataset: str,
    split: str,
    csv_path: Path | None,
    max_clips: int | None,
    clip_start: int = 0,
    clip_end: int | None = None,
    filter_nmm_slice: bool = False,
) -> list[ClipSpec]:
    """Discover clips from a directory or inside a zip archive without extracting the archive."""
    if bool(video_dir) == bool(zip_path):
        raise ValueError("Pass exactly one of --video-dir or --zip-path.")

    metadata: dict[str, dict[str, str]] = {}
    if csv_path is not None:
        if dataset == "how2sign":
            metadata = load_how2sign_metadata(csv_path)
        elif dataset == "asl_citizen":
            metadata = load_asl_citizen_metadata(csv_path)
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

    raw_entries: list[tuple[str, str]] = []
    video_exts = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
    if video_dir is not None:
        for p in sorted(video_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in video_exts:
                raw_entries.append((p.stem, str(p)))
    else:
        assert zip_path is not None
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or "__MACOSX" in member:
                    continue
                p = Path(member)
                if p.suffix.lower() in video_exts:
                    raw_entries.append((p.stem, member))

    specs: list[ClipSpec] = []
    for clip_id, source_path in raw_entries:
        info = metadata.get(clip_id, {})
        if metadata and not info:
            # Skip videos not belonging to the requested CSV split
            continue
        english = info.get("english", "")
        if filter_nmm_slice and infer_linguistic_nmm_hint(english) == "neutral":
            continue
        specs.append(
            ClipSpec(
                clip_id=clip_id,
                source_path=source_path,
                dataset=dataset,
                split=split,
                english=english,
                gloss=info.get("gloss", ""),
                video_id=info.get("video_id", ""),
                signer_id=info.get("signer_id", ""),
                asl_lex_code=info.get("asl_lex_code", ""),
            )
        )

    if clip_start > 0 or clip_end is not None:
        specs = specs[max(clip_start, 0) : clip_end]
    if max_clips is not None and max_clips > 0:
        specs = specs[:max_clips]
    return specs


def _select_primary_person(keypoints: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select the primary signer when a detector returns N >= 1 people for a single frame."""
    if keypoints is None or len(keypoints) == 0:
        return np.zeros((133, 2), dtype=np.float32), np.zeros((133,), dtype=np.float32)
    if len(keypoints) == 1:
        return np.asarray(keypoints[0, :133, :2], dtype=np.float32), np.asarray(scores[0, :133], dtype=np.float32)

    # Pick the person with the highest upper-body confidence * shoulder span
    best_i = 0
    best_rank = -1.0
    for i in range(len(keypoints)):
        kp = keypoints[i]
        sc = scores[i]
        upper_conf = float(np.mean(sc[:13]))
        span = float(np.linalg.norm(kp[5, :2] - kp[6, :2]))
        rank = upper_conf * (span + 1.0)
        if rank > best_rank:
            best_rank = rank
            best_i = i
    return np.asarray(keypoints[best_i, :133, :2], dtype=np.float32), np.asarray(scores[best_i, :133], dtype=np.float32)


def sample_video_frames(video_path: Path, target_fps: float, max_frames: int | None = None) -> tuple[list[np.ndarray], float]:
    """Decode BGR frames from ``video_path`` uniformly downsampled to ``target_fps``."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 1.0 or src_fps > 240.0:
        src_fps = 25.0

    step = max(src_fps / target_fps, 1.0)
    eff_fps = src_fps / step

    frames: list[np.ndarray] = []
    frame_idx = 0
    next_keep = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx + 1e-6 >= next_keep:
                frames.append(frame)
                next_keep += step
                if max_frames is not None and len(frames) >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()

    return frames, eff_fps


class RTMLibWholeBodyExtractor:
    """Thin wrapper over ``rtmlib.Wholebody`` pinned to one GPU (or CPU), with optional bbox caching."""

    def __init__(
        self,
        *,
        mode: str = "balanced",
        device: str = "cuda",
        backend: str = "onnxruntime",
        det_every: int = 15,
    ) -> None:
        self.det_every = max(int(det_every), 1)
        if device == "cuda" and backend == "onnxruntime":
            import onnxruntime as ort

            # onnxruntime-gpu >= 1.21 needs preload_dlls() on Kaggle/Colab so it finds pip-installed cuDNN/cuBLAS
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception as exc:
                    logger.warning("onnxruntime.preload_dlls() failed: %s", exc)
            providers = ort.get_available_providers()
            if "CUDAExecutionProvider" not in providers:
                raise RuntimeError(
                    f"Requested device='cuda', but CUDAExecutionProvider is unavailable (got {providers}). "
                    f"Run `pip uninstall -y onnxruntime && pip install --force-reinstall onnxruntime-gpu` "
                    f"and ensure CUDA/cuDNN libs are on LD_LIBRARY_PATH."
                )

        from rtmlib import Wholebody

        self.model = Wholebody(
            to_openpose=False,
            mode=mode,
            backend=backend,
            device=device,
        )
        if device == "cuda" and backend == "onnxruntime":
            # Verify neither det nor pose silently fell back to CPUExecutionProvider
            for sub_name in ("det_model", "pose_model"):
                sub = getattr(self.model, sub_name, None)
                sess = getattr(sub, "session", None)
                if sess is not None:
                    active = sess.get_providers()
                    if "CUDAExecutionProvider" not in active:
                        raise RuntimeError(
                            f"rtmlib.{sub_name} silently fell back to {active} instead of CUDAExecutionProvider. "
                            f"Check LD_LIBRARY_PATH for libcudnn.so.9 / libcublasLt.so.12."
                        )

    def _expand_bboxes(
        self,
        bboxes: np.ndarray,
        h: int,
        w: int,
        *,
        pad_side: float = 0.12,
        pad_top: float = 0.14,
        pad_bottom: float = 0.06,
    ) -> np.ndarray:
        """Asymmetrically pad cached detector bboxes (more top/side room for signing arms without shrinking hands)."""
        if bboxes is None or len(bboxes) == 0:
            return bboxes
        out = np.asarray(bboxes, dtype=np.float32).copy()
        bw = out[:, 2] - out[:, 0]
        bh = out[:, 3] - out[:, 1]
        out[:, 0] = np.clip(out[:, 0] - bw * pad_side, 0.0, float(w - 1))
        out[:, 1] = np.clip(out[:, 1] - bh * pad_top, 0.0, float(h - 1))
        out[:, 2] = np.clip(out[:, 2] + bw * pad_side, 0.0, float(w - 1))
        out[:, 3] = np.clip(out[:, 3] + bh * pad_bottom, 0.0, float(h - 1))
        return out

    def extract_frames(self, frames_bgr: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        t_len = len(frames_bgr)
        kps = np.zeros((t_len, 133, 2), dtype=np.float32)
        scs = np.zeros((t_len, 133), dtype=np.float32)

        det_model = getattr(self.model, "det_model", None)
        pose_model = getattr(self.model, "pose_model", None)
        use_cached_det = self.det_every > 1 and det_model is not None and pose_model is not None
        cached_bboxes = None

        for t, frame in enumerate(frames_bgr):
            if use_cached_det:
                if cached_bboxes is None or (t % self.det_every == 0):
                    raw_bboxes = det_model(frame)
                    if raw_bboxes is not None and len(raw_bboxes) > 0:
                        cached_bboxes = self._expand_bboxes(raw_bboxes, frame.shape[0], frame.shape[1])
                    else:
                        cached_bboxes = [[0.0, 0.0, float(frame.shape[1]), float(frame.shape[0])]]
                raw_kps, raw_scs = pose_model(frame, bboxes=cached_bboxes)
            else:
                raw_kps, raw_scs = self.model(frame)
            kp, sc = _select_primary_person(raw_kps, raw_scs)
            kps[t] = kp
            scs[t] = sc
        return kps, scs


def canonical_clip_to_parquet_row(spec: ClipSpec, clip: CanonicalClip) -> dict[str, Any]:
    """Pack a CanonicalClip into a compact, Arrow-friendly dict (float16 binary blobs)."""
    xy_f16 = clip.xy.astype(np.float16)
    conf_f16 = clip.conf.astype(np.float16)
    palm_f16 = clip.palm_facing.astype(np.float16)
    return {
        "clip_id": spec.clip_id,
        "dataset": spec.dataset,
        "split": spec.split,
        "english": spec.english,
        "gloss": spec.gloss,
        "video_id": spec.video_id,
        "signer_id": spec.signer_id,
        "asl_lex_code": spec.asl_lex_code,
        "nmm_text_hint": infer_linguistic_nmm_hint(spec.english),
        "fps": float(clip.fps),
        "num_frames": int(clip.xy.shape[0]),
        "xy_f16": xy_f16.tobytes(),
        "xy_shape": list(xy_f16.shape),
        "conf_f16": conf_f16.tobytes(),
        "palm_f16": palm_f16.tobytes(),
        "nmm_brow_raise": clip.nmm["brow_raise"].astype(np.float32).tolist(),
        "nmm_brow_furrow": clip.nmm["brow_furrow"].astype(np.float32).tolist(),
        "nmm_eye_open": clip.nmm["eye_open"].astype(np.float32).tolist(),
        "nmm_mouth_open": clip.nmm["mouth_open"].astype(np.float32).tolist(),
        "nmm_head_yaw": clip.nmm["head_yaw"].astype(np.float32).tolist(),
        "nmm_head_roll": clip.nmm["head_roll"].astype(np.float32).tolist(),
        "raw_lhand_valid_frac": float(clip.stats["raw_lhand_valid_frac"]),
        "raw_rhand_valid_frac": float(clip.stats["raw_rhand_valid_frac"]),
        "raw_face_valid_frac": float(clip.stats["raw_face_valid_frac"]),
        "raw_lhand_conf_p10": float(clip.stats.get("raw_lhand_conf_p10", 0.0)),
        "raw_rhand_conf_p10": float(clip.stats.get("raw_rhand_conf_p10", 0.0)),
        "raw_face_conf_p10": float(clip.stats.get("raw_face_conf_p10", 0.0)),
        "brow_raise_delta_p95": float(clip.stats["brow_raise_delta_p95"]),
        "brow_furrow_delta_p95": float(clip.stats["brow_furrow_delta_p95"]),
        "headshake_score": float(clip.stats["headshake_score"]),
        "wrist_jerk": float(clip.stats["wrist_jerk"]),
    }


def _worker_run(
    worker_id: int,
    gpu_id: str | None,
    specs: list[ClipSpec],
    zip_path: Path | None,
    output_dir: Path,
    *,
    target_fps: float,
    max_frames: int | None,
    rtmlib_mode: str,
    det_every: int,
    conf_thresh: float,
    shard_size: int,
    enforce_bone_lengths: bool,
    viewer_limit: int,
) -> dict[str, Any]:
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        device = "cuda"
    else:
        device = "cpu"

    import pyarrow as pa
    import pyarrow.parquet as pq

    extractor = RTMLibWholeBodyExtractor(mode=rtmlib_mode, device=device, det_every=det_every)
    zf = zipfile.ZipFile(zip_path, "r") if zip_path is not None else None

    rows_buf: list[dict[str, Any]] = []
    viewer_clips: list[dict[str, Any]] = []
    shard_idx = 0
    ok_count = 0
    fail_count = 0
    total_frames = 0
    t0 = time.time()

    def _flush_shard() -> None:
        nonlocal shard_idx, rows_buf
        if not rows_buf:
            return
        out_file = output_dir / f"poses_w{worker_id:02d}_s{shard_idx:04d}.parquet"
        table = pa.Table.from_pylist(rows_buf)
        pq.write_table(table, out_file, compression="zstd")
        rows_buf = []
        shard_idx += 1

    try:
        with tempfile.TemporaryDirectory(prefix=f"asl_w{worker_id}_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            for idx, spec in enumerate(specs, start=1):
                tmp_video: Path | None = None
                try:
                    if zf is not None:
                        suffix = Path(spec.source_path).suffix or ".mp4"
                        tmp_video = tmp_root / f"clip_{idx}{suffix}"
                        with zf.open(spec.source_path, "r") as src, tmp_video.open("wb") as dst:
                            dst.write(src.read())
                        video_file = tmp_video
                    else:
                        video_file = Path(spec.source_path)

                    frames, eff_fps = sample_video_frames(video_file, target_fps=target_fps, max_frames=max_frames)
                    if len(frames) < 4:
                        fail_count += 1
                        continue

                    kps, scs = extractor.extract_frames(frames)
                    clip = canonicalize_wholebody_clip(
                        kps,
                        scs,
                        fps=eff_fps,
                        conf_thresh=conf_thresh,
                        enforce_bone_lengths=enforce_bone_lengths,
                    )
                    rows_buf.append(canonical_clip_to_parquet_row(spec, clip))
                    ok_count += 1
                    total_frames += len(frames)

                    if len(viewer_clips) < viewer_limit:
                        viewer_clips.append(
                            clip_to_viewer_dict(
                                clip,
                                clip_id=spec.clip_id,
                                english=spec.english,
                                gloss=spec.gloss,
                                nmm_tag=infer_linguistic_nmm_hint(spec.english),
                                source=f"real-{spec.dataset}",
                            )
                        )

                    if len(rows_buf) >= shard_size:
                        _flush_shard()

                    if idx % 25 == 0 or idx == len(specs):
                        elapsed = max(time.time() - t0, 1e-3)
                        print(
                            f"[worker {worker_id} gpu={gpu_id}] {idx}/{len(specs)} clips "
                            f"ok={ok_count} fail={fail_count} ({total_frames / elapsed:.1f} frames/s)",
                            flush=True,
                        )
                except Exception as exc:
                    fail_count += 1
                    logger.warning("[worker %d] failed on %s: %s", worker_id, spec.clip_id, exc)
                finally:
                    if tmp_video is not None and tmp_video.exists():
                        tmp_video.unlink(missing_ok=True)
            _flush_shard()
    finally:
        if zf is not None:
            zf.close()

    if viewer_clips:
        vfile = output_dir / f"viewer_w{worker_id:02d}.json"
        vfile.write_text(json.dumps({"clips": viewer_clips}), encoding="utf-8")

    return {
        "worker_id": worker_id,
        "ok": ok_count,
        "fail": fail_count,
        "frames": total_frames,
        "seconds": round(time.time() - t0, 2),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract canonical WholeBody ASL poses (Kaggle T4x2 / Modal / local).")
    p.add_argument("--video-dir", type=Path, default=None, help="Directory of video clips.")
    p.add_argument("--zip-path", type=Path, default=None, help="Zip archive to stream clips from (no full unzip).")
    p.add_argument("--csv-path", type=Path, default=None, help="How2Sign realigned CSV or ASL Citizen split CSV.")
    p.add_argument("--dataset", choices=["how2sign", "asl_citizen"], default="how2sign")
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory to write Parquet shards and summary.")
    p.add_argument("--target-fps", type=float, default=15.0)
    p.add_argument("--max-frames", type=int, default=300, help="Hard cap on extracted frames per clip (20s @ 15fps).")
    p.add_argument("--max-clips", type=int, default=None, help="Optional cap for Gate-0 sample runs (e.g. 100).")
    p.add_argument("--clip-start", type=int, default=0, help="Start index (inclusive) for sharded extraction.")
    p.add_argument("--clip-end", type=int, default=None, help="End index (exclusive) for sharded extraction.")
    p.add_argument("--filter-nmm-slice", action="store_true", help="Keep only question/negation sentences.")
    p.add_argument("--rtmlib-mode", choices=["lightweight", "balanced", "performance"], default="balanced")
    p.add_argument("--det-every", type=int, default=15, help="Run YOLOX person detector every N frames (15 = 1 Hz; ~2-3x speedup on fixed cameras).")
    p.add_argument("--conf-thresh", type=float, default=0.55, help="RTMW SimCC keypoint validity threshold.")
    p.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs (e.g. '0,1' on Kaggle T4x2) or 'cpu'.")
    p.add_argument("--shard-size", type=int, default=500, help="Clips per Parquet shard.")
    p.add_argument("--fixed-bones", action="store_true", help="Force fixed 2D arm lengths (off by default to preserve 3D foreshortening & ASL location).")
    p.add_argument("--export-viewer-json", type=Path, default=None, help="Path to write merged Gate-0 D3 viewer JSON.")
    p.add_argument("--max-viewer-clips", type=int, default=50, help="Max clips included in the viewer JSON bundle.")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    specs = discover_clips(
        video_dir=args.video_dir,
        zip_path=args.zip_path,
        dataset=args.dataset,
        split=args.split,
        csv_path=args.csv_path,
        max_clips=args.max_clips,
        clip_start=args.clip_start,
        clip_end=args.clip_end,
        filter_nmm_slice=args.filter_nmm_slice,
    )
    if not specs:
        raise SystemExit("No clips discovered. Check --video-dir / --zip-path and --csv-path.")

    gpu_list: list[str | None] = [None] if args.gpus.strip().lower() == "cpu" else [g.strip() for g in args.gpus.split(",") if g.strip()]
    n_workers = min(len(gpu_list), len(specs))
    shards = [specs[i::n_workers] for i in range(n_workers)]
    per_worker_viewer = max(1, (args.max_viewer_clips + n_workers - 1) // n_workers) if args.export_viewer_json else 0

    print(
        f"Extracting {len(specs)} {args.dataset}/{args.split} clips across {n_workers} worker(s) "
        f"(gpus={gpu_list[:n_workers]}, target_fps={args.target_fps}, mode={args.rtmlib_mode}, "
        f"det_every={args.det_every}, fixed_bones={args.fixed_bones}, conf_thresh={args.conf_thresh})",
        flush=True,
    )

    if n_workers == 1:
        summaries = [
            _worker_run(
                0,
                gpu_list[0],
                shards[0],
                args.zip_path,
                args.output_dir,
                target_fps=args.target_fps,
                max_frames=args.max_frames,
                rtmlib_mode=args.rtmlib_mode,
                det_every=args.det_every,
                conf_thresh=args.conf_thresh,
                shard_size=args.shard_size,
                enforce_bone_lengths=args.fixed_bones,
                viewer_limit=per_worker_viewer,
            )
        ]
    else:
        # Pre-download & extract rtmlib ONNX checkpoints once in the parent process so
        # spawned workers never race on /root/.cache/rtmlib and corrupt the .onnx protobuf.
        from rtmlib import Wholebody

        _ = Wholebody(to_openpose=False, mode=args.rtmlib_mode, backend="onnxruntime", device="cpu")
        del _

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            async_results = [
                pool.apply_async(
                    _worker_run,
                    args=(w, gpu_list[w], shards[w], args.zip_path, args.output_dir),
                    kwds={
                        "target_fps": args.target_fps,
                        "max_frames": args.max_frames,
                        "rtmlib_mode": args.rtmlib_mode,
                        "det_every": args.det_every,
                        "conf_thresh": args.conf_thresh,
                        "shard_size": args.shard_size,
                        "enforce_bone_lengths": args.fixed_bones,
                        "viewer_limit": per_worker_viewer,
                    },
                )
                for w in range(n_workers)
            ]
            summaries = [r.get() for r in async_results]

    if args.export_viewer_json is not None:
        merged_clips: list[dict[str, Any]] = []
        for w in range(n_workers):
            vfile = args.output_dir / f"viewer_w{w:02d}.json"
            if vfile.exists():
                merged_clips.extend(json.loads(vfile.read_text(encoding="utf-8"))["clips"])
                vfile.unlink()
        merged_clips = merged_clips[: args.max_viewer_clips]
        args.export_viewer_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_viewer_json.write_text(json.dumps({"clips": merged_clips}), encoding="utf-8")
        print(f"Wrote {len(merged_clips)} clips to D3 viewer bundle: {args.export_viewer_json}", flush=True)

    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "total_ok": sum(s["ok"] for s in summaries),
        "total_fail": sum(s["fail"] for s in summaries),
        "total_frames": sum(s["frames"] for s in summaries),
        "workers": summaries,
    }
    (args.output_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
