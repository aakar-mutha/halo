"""Modal pipeline to calibrate & ingest `HenryH101/MoGloss` multi-corpus RTMPose ASL datasets.

Ingests pre-extracted 133-pt COCO-WholeBody RTMPose clips (~15 FPS) from `HenryH101/MoGloss`
directly into our canonical 123-pt Parquet format on Modal Volume `asl-puppet-data` (`/vol/mogloss/`),
requiring ZERO video downloads and ZERO GPU pose extraction!

Supported datasets in `HenryH101/MoGloss`:
  Tier 1 (High-impact core ASL pack, ~430k clips):
    - `openasl`                   (94,097 continuous sentences: DailyMoth, Sign1News, NAD)
    - `youtube_asl`               (232,129 filtered continuous ASL sentences + pseudo_gloss)
    - `wlasl2000_annotation_cut`  (21,082 isolated signs, 2,000 glosses, cut to annotated span)
    - `asl_signbank`              (2,836 citation-form dictionary signs)
    - `asl_citizen`               (83,381 isolated signs in NATIVE RTMPose — closes MediaPipe gap!)
  Tier 2 (Full MoGloss ASL pack, +147k clips):
    - `youtube_sl25_ase`          (83,181 disjoint YouTube-SL-25 ASL sentences)
    - `asl_stem_wiki`             (63,552 ASL STEM Wiki sentences + pseudo_gloss)

Actions:
  1. `--action calibrate` (1x L4, ~2-3 min, ~$0.04):
     - Calibrates exact `ref_face_h_over_iod` on `MoGloss/how2sign` (known 16:9),
     - Measures 1-to-1 frame-aligned canonical MPJPE & trajectory correlation against our own
       ground-truth `iamaakar/asl/how2sign/val_v2` parquets,
     - Runs zero-shot `fsq_v6_full` reconstruction + Ceiling-B numeric gates on `openasl`,
       `youtube_asl`, `wlasl2000_annotation_cut`, and native-RTMPose `asl_citizen`!
  2. `--action ingest --tier 1` (or `--tier 2` or `--datasets openasl,wlasl2000_annotation_cut`):
     - Pre-fetches metadata + official splits (`setting_b` + `openasl_test_unseen` + `islr`) +
       How2Sign `val_v2`/`test_v2` forbidden sentence set to `/vol/mogloss/_meta/`,
     - Fans out parallel CPU workers across tar archives, applying per-video aspect restoration,
       `canonicalize_wholebody_clip`, quality filtering, and writing Zstd Parquet shards to
       `/vol/mogloss/<dataset>/<split>/tar_NNNNN.parquet` (idempotent / resumable per tar!).

Usage (from `halo-private` root):
  modal run asl_puppet/modal/ingest_mogloss_modal.py --action calibrate
  modal run asl_puppet/modal/ingest_mogloss_modal.py --action ingest --tier 1
  modal run asl_puppet/modal/ingest_mogloss_modal.py --action ingest --tier 2
"""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-ingest-mogloss"
VOLUME_NAME = "asl-puppet-data"
VOL_MOUNT = "/vol"
MOGLOSS_REPO = "HenryH101/MoGloss"
DATA_REPO = "iamaakar/asl"

TIER1_DATASETS: tuple[str, ...] = (
    "openasl",
    "youtube_asl",
    "wlasl2000_annotation_cut",
    "asl_signbank",
    "asl_citizen",
)
TIER2_DATASETS: tuple[str, ...] = TIER1_DATASETS + (
    "youtube_sl25_ase",
    "asl_stem_wiki",
)
ISOLATED_DATASETS: frozenset[str] = frozenset({"wlasl2000_annotation_cut", "asl_signbank", "asl_citizen"})

# Metadata filename mapping when tar folder name differs from metadata jsonl stem
METADATA_NAME_MAP: dict[str, str] = {
    "wlasl2000_annotation_cut": "wlasl2000",
}

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "pyarrow", "huggingface_hub")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/tmp/hf"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "scipy", "pyarrow", "huggingface_hub")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/tmp/hf"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

_WS_RE = re.compile(r"\s+")


def _norm_en(text: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9\s\?']", "", (text or "").lower())).strip()


def _get_hf_token() -> str:
    return (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()


def _extract_caption_and_gloss(meta: dict[str, Any]) -> tuple[str, str]:
    """Pull English caption & uppercased pseudo-gloss string from a MoGloss metadata record."""
    sb = meta.get("setting_b") or {}
    sa = meta.get("setting_a") or {}
    caption = (sb.get("caption") or sa.get("caption") or "").strip()
    pg = sb.get("pseudo_gloss")
    if pg is None:
        pg = sa.get("pseudo_gloss")
    if isinstance(pg, list):
        gloss = " ".join(str(x).strip().upper() for x in pg if str(x).strip())
    elif isinstance(pg, str):
        gloss = pg.strip().upper()
    else:
        gloss = ""
    return caption, gloss


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def calibrate_and_check_fsq(
    tokenizer_tag: str = "fsq_v6_full",
    max_clips_per_ds: int = 250,
) -> dict[str, Any]:
    """Verify exact coordinate alignment vs How2Sign + zero-shot FSQ v6 gates across new corpora."""
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download

    from asl_puppet.data.convert_mogloss import (
        DEFAULT_REF_FACE_H_OVER_IOD,
        clip_passes_quality_filter,
        estimate_clip_aspect_ratio,
        mogloss_npz_to_canonical,
    )
    from asl_puppet.data.pose_schema import (
        FACE_INDICES,
        IDX_LWRIST,
        IDX_RWRIST,
        SLICE_BODY,
        SLICE_FACE,
        SLICE_LHAND,
        SLICE_RHAND,
    )
    from asl_puppet.tokenizer.fsq_tokenizer import (
        FSQConfig,
        FactoredASLTokenizer,
        check_ceiling_b_gates,
        compute_trivial_baselines,
        evaluate_roundtrip_metrics,
    )
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    device = torch.device("cuda")
    vol.reload()
    tok = _get_hf_token()

    # 1. Load FSQ v6 tokenizer
    tok_pt = Path(VOL_MOUNT) / "tokenizer" / tokenizer_tag / "fsq_tokenizer.pt"
    if not tok_pt.exists():
        tok_pt = Path(
            hf_hub_download(DATA_REPO, f"tokenizer/{tokenizer_tag}/fsq_tokenizer.pt", repo_type="dataset", token=tok)
        )
    fckpt = torch.load(tok_pt, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    print(f"[calibrate] Loaded {tokenizer_tag} ({fsq.config.encoding_mode}, stride={fsq.config.stride})", flush=True)

    # 2. Download ground-truth How2Sign val_v2 for 1-to-1 coordinate alignment comparison
    h2s_snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=["how2sign/val_v2/*.parquet"],
            token=tok,
        )
    )
    gt_val_clips = load_parquet_clips([str(h2s_snap / "how2sign" / "val_v2")])
    gt_by_id = {c["clip_id"]: c for c in gt_val_clips}
    print(f"[calibrate] Loaded {len(gt_by_id)} ground-truth How2Sign val_v2 clips", flush=True)

    # 3. Calibrate aspect-ratio face invariant directly on MoGloss/how2sign-00000.tar (known 16:9!)
    h2s_tar = Path(
        hf_hub_download(
            MOGLOSS_REPO,
            "keypoints/rtmpose_2d/how2sign/how2sign-00000.tar",
            repo_type="dataset",
        )
    )
    raw_iod_ratios: list[float] = []
    raw_jaw_ratios: list[float] = []
    h2s_raw_samples: list[tuple[str, np.ndarray, np.ndarray]] = []
    with tarfile.open(h2s_tar, "r:") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".npz")):
                continue
            cid = Path(m.name).stem
            f = tf.extractfile(m)
            if f is None:
                continue
            npz = np.load(io.BytesIO(f.read()))
            kp = np.asarray(npz["keypoints"], dtype=np.float32)
            sc = np.asarray(npz["scores"], dtype=np.float32)
            if kp.shape[0] < 10:
                continue
            # Check raw frontal face_h / iod_x on known 16:9 How2Sign videos
            face = kp[:, FACE_INDICES, :2]
            fsc = sc[:, FACE_INDICES]
            reye = face[:, 36:42].mean(axis=1)
            leye = face[:, 42:48].mean(axis=1)
            iod_x = np.abs(leye[:, 0] - reye[:, 0])
            face_h = np.abs(face[:, 8, 1] - 0.5 * (reye[:, 1] + leye[:, 1]))
            jaw_w = np.abs(face[:, 16, 0] - face[:, 0, 0])
            yaw = np.abs(face[:, 30, 0] - 0.5 * (reye[:, 0] + leye[:, 0])) / np.maximum(iod_x, 1e-5)
            ok = (fsc[:, 36:48].mean(axis=1) >= 0.4) & (fsc[:, 8] >= 0.4) & (iod_x > 1e-3) & (yaw < 0.25)
            if int(ok.sum()) >= 5:
                raw_iod_ratios.append(float(np.median(face_h[ok] / iod_x[ok])))
                raw_jaw_ratios.append(float(np.median(face_h[ok] / np.maximum(jaw_w[ok], 1e-4))))
            # Collect overlapping val_v2 clips or up to 300 clips for FSQ check
            stripped = cid[5:] if cid.startswith("h2s__") else cid
            if stripped in gt_by_id or len(h2s_raw_samples) < max_clips_per_ds:
                h2s_raw_samples.append((stripped, kp, sc))
            if len(raw_iod_ratios) >= 600 and len(h2s_raw_samples) >= max_clips_per_ds + 50:
                break

    cal_ref_iod = float(np.median(raw_iod_ratios) / (16.0 / 9.0)) if raw_iod_ratios else DEFAULT_REF_FACE_H_OVER_IOD
    cal_ref_jaw = float(np.median(raw_jaw_ratios) / (16.0 / 9.0)) if raw_jaw_ratios else 0.755
    print(
        f"[calibrate] Known 16:9 How2Sign (n={len(raw_iod_ratios)}): "
        f"calibrated ref_face_h_over_iod={cal_ref_iod:.4f} (std={np.std(raw_iod_ratios)/(16/9):.4f}), "
        f"ref_face_h_over_jaw={cal_ref_jaw:.4f}",
        flush=True,
    )

    # 4. 1-to-1 coordinate alignment comparison against our own How2Sign val_v2 clips
    aligned_stats: dict[str, list[float]] = defaultdict(list)
    n_matched_val = 0
    for stripped, kp, sc in h2s_raw_samples:
        if stripped not in gt_by_id:
            continue
        clip, info = mogloss_npz_to_canonical(
            kp, sc, fps=15.0, ref_face_h_over_iod=cal_ref_iod, snap_standard=True
        )
        gt = gt_by_id[stripped]["xy"]
        # Resample MoGloss clip to match GT length for direct geometric diff
        t_gt = gt.shape[0]
        t_mg = clip.xy.shape[0]
        if t_gt < 6 or t_mg < 6:
            continue
        t_src = np.linspace(0.0, 1.0, t_mg, dtype=np.float32)
        t_dst = np.linspace(0.0, 1.0, t_gt, dtype=np.float32)
        mg_rs = np.empty_like(gt)
        for j in range(gt.shape[1]):
            mg_rs[:, j, 0] = np.interp(t_dst, t_src, clip.xy[:, j, 0])
            mg_rs[:, j, 1] = np.interp(t_dst, t_src, clip.xy[:, j, 1])

        diff = np.linalg.norm(mg_rs - gt, axis=-1)
        aligned_stats["body_mpjpe"].append(float(diff[:, SLICE_BODY].mean()))
        aligned_stats["wrist_mpjpe"].append(float(diff[:, [IDX_LWRIST, IDX_RWRIST]].mean()))
        aligned_stats["lhand_mpjpe"].append(float(diff[:, SLICE_LHAND].mean()))
        aligned_stats["rhand_mpjpe"].append(float(diff[:, SLICE_RHAND].mean()))
        aligned_stats["face_mpjpe"].append(float(diff[:, SLICE_FACE].mean()))
        aligned_stats["aspect_est"].append(float(info["aspect_ratio"]))
        # Wrist trajectory Pearson correlation
        w_gt = gt[:, [IDX_LWRIST, IDX_RWRIST]].reshape(-1)
        w_mg = mg_rs[:, [IDX_LWRIST, IDX_RWRIST]].reshape(-1)
        if np.std(w_gt) > 1e-4 and np.std(w_mg) > 1e-4:
            aligned_stats["wrist_corr"].append(float(np.corrcoef(w_gt, w_mg)[0, 1]))
        n_matched_val += 1

    h2s_alignment = {
        "n_matched_val_v2": n_matched_val,
        **{k: round(float(np.median(v)), 4) for k, v in aligned_stats.items() if v},
    }
    print(f"[calibrate] 1-to-1 MoGloss vs iamaakar/how2sign/val_v2: {json.dumps(h2s_alignment)}", flush=True)

    # 5. Zero-shot FSQ v6 reconstruction + Gate-0 Ceiling B check across NEW corpora
    test_tars = [
        ("how2sign", "keypoints/rtmpose_2d/how2sign/how2sign-00000.tar", False),
        ("openasl", "keypoints/rtmpose_2d/openasl/openasl-00000.tar", False),
        ("youtube_asl", "keypoints/rtmpose_2d/youtube_asl/youtube_asl-00000.tar", False),
        ("wlasl2000_annotation_cut", "keypoints/rtmpose_2d/wlasl2000_annotation_cut/wlasl2000_annotation_cut-00000.tar", True),
        ("asl_citizen", "keypoints/rtmpose_2d/asl_citizen/asl_citizen-00000.tar", True),
    ]
    corpus_fsq_results: dict[str, Any] = {}
    for ds_name, rel_tar, is_iso in test_tars:
        tar_path = h2s_tar if ds_name == "how2sign" else Path(
            hf_hub_download(MOGLOSS_REPO, rel_tar, repo_type="dataset")
        )
        converted: list[dict[str, Any]] = []
        ar_hist: Counter[str] = Counter()
        reject_hist: Counter[str] = Counter()
        seen = 0
        with tarfile.open(tar_path, "r:") as tf:
            for m in tf:
                if not (m.isfile() and m.name.endswith(".npz")):
                    continue
                seen += 1
                f = tf.extractfile(m)
                if f is None:
                    continue
                try:
                    npz = np.load(io.BytesIO(f.read()))
                    clip, info = mogloss_npz_to_canonical(
                        npz["keypoints"],
                        npz["scores"],
                        fps=15.0,
                        ref_face_h_over_iod=cal_ref_iod,
                        snap_standard=True,
                        trim_rest=is_iso,
                    )
                    ok, reason = clip_passes_quality_filter(clip)
                    if not ok:
                        reject_hist[reason] += 1
                        continue
                    ar_hist[f"{info['aspect_ratio']:.2f}"] += 1
                    converted.append(
                        {
                            "clip_id": Path(m.name).stem,
                            "xy": clip.xy,
                            "valid_mask": (clip.conf > 0.01).all(axis=1),
                            "nmm_tag": "neutral",
                        }
                    )
                except Exception:
                    reject_hist["exception"] += 1
                if len(converted) >= max_clips_per_ds:
                    break

        real_clips = [c["xy"] for c in converted]
        code_records = [fsq.encode_clip(xy) for xy in real_clips]
        recon_clips = [fsq.decode_clip(codes, target_len=len(xy)) for xy, codes in zip(real_clips, code_records, strict=True)]
        metrics = evaluate_roundtrip_metrics(real_clips, recon_clips, code_records, fsq.config)
        baselines = compute_trivial_baselines(real_clips, stride=fsq.config.stride)
        gates_payload = check_ceiling_b_gates(metrics, baselines)
        checks = gates_payload.get("checks", gates_payload)
        n_pass = sum(1 for g in checks.values() if isinstance(g, dict) and g.get("pass"))
        n_tot = sum(1 for g in checks.values() if isinstance(g, dict) and "pass" in g)
        failed_gates = [k for k, g in checks.items() if isinstance(g, dict) and not g.get("pass")]
        corpus_fsq_results[ds_name] = {
            "clips_seen": seen,
            "clips_kept": len(converted),
            "keep_rate": round(len(converted) / max(seen, 1), 3),
            "reject_reasons": dict(reject_hist),
            "top_aspect_ratios": dict(ar_hist.most_common(6)),
            "gates_passed": f"{n_pass}/{n_tot}",
            "failed_gates": failed_gates,
            "key_metrics": {
                k: round(float(metrics[k]), 4)
                for k in (
                    "wrist_mpjpe",
                    "wrist_path_ratio",
                    "wrist_traj_corr",
                    "head_mpjpe",
                    "lhand_local_mpjpe",
                    "rhand_local_mpjpe",
                    "palm_facing_acc",
                    "face_local_mpjpe",
                    "nmm_brow_raise_corr",
                    "nmm_head_yaw_corr",
                    "min_codebook_util",
                )
                if k in metrics
            },
        }
        print(
            f"[calibrate] FSQ-v6 zero-shot on {ds_name:24s}: kept={len(converted)}/{seen} "
            f"gates={n_pass}/{n_tot} failed={failed_gates} "
            f"wrist={metrics.get('wrist_mpjpe', 0):.4f} hand={0.5*(metrics.get('lhand_local_mpjpe',0)+metrics.get('rhand_local_mpjpe',0)):.4f} "
            f"palm={metrics.get('palm_facing_acc', 0):.3f} brow={metrics.get('nmm_brow_raise_corr', 0):.3f}",
            flush=True,
        )

    report = {
        "tokenizer_tag": tokenizer_tag,
        "calibrated_ref_face_h_over_iod": round(cal_ref_iod, 4),
        "calibrated_ref_face_h_over_jaw": round(cal_ref_jaw, 4),
        "how2sign_1to1_alignment": h2s_alignment,
        "zero_shot_fsq_v6_by_corpus": corpus_fsq_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_dir = Path(VOL_MOUNT) / "mogloss"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    vol.commit()
    return report


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def prepare_mogloss_metadata(datasets: list[str]) -> dict[str, Any]:
    """Download MoGloss metadata JSONLs, official splits, and How2Sign forbidden eval texts into `/vol/mogloss/_meta`."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    t0 = time.time()
    vol.reload()
    tok = _get_hf_token()
    meta_dir = Path(VOL_MOUNT) / "mogloss" / "_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build strict How2Sign val_v2 + test_v2 forbidden normalized English set (Competition Step 3)
    h2s_snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=["how2sign/val_v2/*.parquet", "how2sign/test_v2/*.parquet", "eval/heldout_test_programs.jsonl"],
            token=tok,
        )
    )
    forbidden_en: set[str] = set()
    for sp in ("val_v2", "test_v2"):
        for fp in sorted((h2s_snap / "how2sign" / sp).glob("*.parquet")):
            tbl = pq.read_table(fp, columns=["english"])
            for en in tbl["english"].to_pylist():
                ns = _norm_en(str(en or ""))
                if ns:
                    forbidden_en.add(ns)
    heldout_p = h2s_snap / "eval" / "heldout_test_programs.jsonl"
    if heldout_p.exists():
        for ln in heldout_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                ns = _norm_en(json.loads(ln).get("english", ""))
                if ns:
                    forbidden_en.add(ns)
    (meta_dir / "forbidden_eval_en.json").write_text(json.dumps(sorted(forbidden_en)), encoding="utf-8")

    # 2. Download official MoGloss split lists
    split_files = [
        "splits/setting_b/train.txt",
        "splits/setting_b/val.txt",
        "splits/setting_b/test_openasl.txt",
        "splits/setting_b/test_youtube_asl.txt",
        "splits/setting_b/test_stem.txt",
        "splits/setting_b/test_how2sign.txt",
        "splits/openasl_test_seen.txt",
        "splits/openasl_test_unseen.txt",
        "splits/islr/asl_citizen_train.txt",
        "splits/islr/asl_citizen_val.txt",
        "splits/islr/asl_citizen_test.txt",
        "splits/islr/wlasl2000_train.txt",
        "splits/islr/wlasl2000_val.txt",
        "splits/islr/wlasl2000_test.txt",
    ]
    split_snap = Path(
        snapshot_download(
            repo_id=MOGLOSS_REPO,
            repo_type="dataset",
            allow_patterns=split_files,
        )
    )
    splits_out = meta_dir / "splits"
    splits_out.mkdir(parents=True, exist_ok=True)
    for rel in split_files:
        src = split_snap / rel
        if src.exists():
            dst = splits_out / rel.replace("splits/", "").replace("/", "__")
            dst.write_bytes(src.read_bytes())

    # 3. Download required metadata JSONLs + enumerate exact tar file lists per dataset
    api = HfApi()
    tar_lists: dict[str, list[str]] = {}
    for ds in datasets:
        m_stem = METADATA_NAME_MAP.get(ds, ds)
        m_dst = meta_dir / f"{ds}.jsonl"
        if not m_dst.exists() or m_dst.stat().st_size < 100:
            dl = Path(hf_hub_download(MOGLOSS_REPO, f"metadata/{m_stem}.jsonl", repo_type="dataset"))
            m_dst.write_bytes(dl.read_bytes())
        tree = api.list_repo_tree(MOGLOSS_REPO, path_in_repo=f"keypoints/rtmpose_2d/{ds}", repo_type="dataset")
        tars = sorted(it.path for it in tree if it.path.endswith(".tar"))
        tar_lists[ds] = tars
        print(f"[prep] {ds:26s}: {len(tars):3d} tars, meta={m_dst.stat().st_size / 1e6:.1f} MB", flush=True)

    (meta_dir / "tar_lists.json").write_text(json.dumps(tar_lists, indent=2), encoding="utf-8")
    vol.commit()
    return {
        "datasets": datasets,
        "tar_counts": {k: len(v) for k, v in tar_lists.items()},
        "forbidden_eval_en": len(forbidden_en),
        "elapsed_sec": round(time.time() - t0, 1),
    }


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    max_containers=16,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def ingest_mogloss_tar(
    dataset: str,
    tar_relpath: str,
    ref_face_h_over_iod: float = 1.9061,
    force: bool = False,
) -> dict[str, Any]:
    """Stream one MoGloss `.tar`, restore aspect ratio (pooled by video_id), canonicalize, and save per-split Parquet."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from asl_puppet.data.convert_asl_citizen import extract_phonological_plan
    from asl_puppet.data.convert_mogloss import (
        clip_passes_quality_filter,
        estimate_clip_aspect_ratio,
        mogloss_npz_to_canonical,
    )
    from asl_puppet.data.extract_poses import infer_linguistic_nmm_hint

    t0 = time.time()
    vol.reload()
    tar_stem = Path(tar_relpath).stem  # e.g., openasl-00000
    done_marker = Path(VOL_MOUNT) / "mogloss" / dataset / "_done" / f"{tar_stem}.json"
    if not force and done_marker.exists():
        return json.loads(done_marker.read_text(encoding="utf-8"))

    meta_dir = Path(VOL_MOUNT) / "mogloss" / "_meta"
    splits_dir = meta_dir / "splits"
    forbidden_en = set(json.loads((meta_dir / "forbidden_eval_en.json").read_text(encoding="utf-8")))

    # Load dataset metadata keyed by clip id
    meta_by_id: dict[str, dict[str, Any]] = {}
    with (meta_dir / f"{dataset}.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rec = json.loads(ln)
                meta_by_id[str(rec["id"])] = rec

    # Load official split sets
    def _read_ids(fname: str) -> set[str]:
        p = splits_dir / fname
        if not p.exists():
            return set()
        return {ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}

    is_isolated = dataset in ISOLATED_DATASETS
    if dataset == "openasl":
        sp_train = _read_ids("setting_b__train.txt")
        sp_val = _read_ids("setting_b__val.txt")
        sp_test_unseen = _read_ids("openasl_test_unseen.txt")
        sp_test_all = _read_ids("setting_b__test_openasl.txt")
    elif dataset in ("youtube_asl", "youtube_sl25_ase"):
        sp_train = _read_ids("setting_b__train.txt")
        sp_val = _read_ids("setting_b__val.txt")
        sp_test_all = _read_ids("setting_b__test_youtube_asl.txt")
        sp_test_unseen = set()
    elif dataset == "asl_stem_wiki":
        sp_train = _read_ids("setting_b__train.txt")
        sp_val = _read_ids("setting_b__val.txt")
        sp_test_all = _read_ids("setting_b__test_stem.txt")
        sp_test_unseen = set()
    elif dataset == "wlasl2000_annotation_cut":
        sp_train = _read_ids("islr__wlasl2000_train.txt")
        sp_val = _read_ids("islr__wlasl2000_val.txt")
        sp_test_all = _read_ids("islr__wlasl2000_test.txt")
        sp_test_unseen = set()
    elif dataset == "asl_citizen":
        sp_train = _read_ids("islr__asl_citizen_train.txt")
        sp_val = _read_ids("islr__asl_citizen_val.txt")
        sp_test_all = _read_ids("islr__asl_citizen_test.txt")
        sp_test_unseen = set()
    else:
        sp_train, sp_val, sp_test_all, sp_test_unseen = set(), set(), set(), set()

    def _resolve_split(cid: str, meta: dict[str, Any]) -> str:
        if dataset == "asl_signbank":
            return "train"
        if cid in sp_test_unseen:
            return "test_unseen"
        if cid in sp_test_all:
            return "test"
        if cid in sp_val:
            return "val"
        if cid in sp_train:
            return "train"
        # Fallback to metadata `split` field for isolated datasets if present
        ms = str(meta.get("split") or "").strip().lower()
        if ms in ("train", "val", "test"):
            return ms
        return "train"

    # Download tar to ephemeral local /tmp (automatically wiped when container finishes)
    tar_local = Path(hf_hub_download(MOGLOSS_REPO, tar_relpath, repo_type="dataset"))

    # Pass 1: Read NPZs from tar & pool per-video aspect ratios (reduces single-clip AR noise to <0.5%!)
    raw_items: list[tuple[str, dict[str, Any], np.ndarray, np.ndarray, str]] = []
    ar_by_vid: dict[str, list[float]] = defaultdict(list)
    rejects: Counter[str] = Counter()

    with tarfile.open(tar_local, "r:") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".npz")):
                continue
            cid = Path(m.name).stem
            meta = meta_by_id.get(cid)
            if meta is None:
                rejects["no_meta"] += 1
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            try:
                npz = np.load(io.BytesIO(f.read()))
                kp = np.asarray(npz["keypoints"], dtype=np.float32)
                sc = np.asarray(npz["scores"], dtype=np.float32)
            except Exception:
                rejects["npz_read_err"] += 1
                continue
            if kp.ndim != 3 or kp.shape[0] < 6 or kp.shape[1] < 133:
                rejects["too_short_raw"] += 1
                continue

            vid = str(meta.get("video_id") or meta.get("signer") or cid)
            ar_est, method = estimate_clip_aspect_ratio(
                kp, sc, ref_face_h_over_iod=ref_face_h_over_iod, snap_standard=False
            )
            if method == "face_iod":
                ar_by_vid[vid].append(ar_est)
            raw_items.append((cid, meta, kp, sc, vid))

    # Snap video-level median aspect ratios to standard video W/H ratios
    from asl_puppet.data.convert_mogloss import _snap_aspect_ratio

    vid_aspect: dict[str, float] = {}
    for vid, vals in ar_by_vid.items():
        vid_aspect[vid] = _snap_aspect_ratio(float(np.median(vals)), snap_tol=0.08)

    # Pass 2: Canonicalize, filter, and bucket by split
    rows_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ar_hist: Counter[str] = Counter()

    for cid, meta, kp, sc, vid in raw_items:
        sp = _resolve_split(cid, meta)
        if is_isolated:
            gloss = str(meta.get("gloss") or "").strip().upper()
            if not gloss:
                rejects["no_gloss"] += 1
                continue
            english = gloss.lower()
            nmm_hint = "neutral"
            # Apply annotated islr_span if present (e.g., asl_citizen)
            span = meta.get("islr_span")
            if isinstance(span, list) and len(span) == 2:
                s0, s1 = int(span[0]), int(span[1])
                if 0 <= s0 < s1 <= kp.shape[0] and (s1 - s0) >= 6:
                    kp = kp[s0:s1]
                    sc = sc[s0:s1]
        else:
            english, gloss = _extract_caption_and_gloss(meta)
            if not english:
                rejects["no_caption"] += 1
                continue
            # Strictly drop any training clip matching How2Sign val_v2 / test_v2 held-out English!
            if sp == "train" and _norm_en(english) in forbidden_en:
                rejects["h2s_eval_overlap"] += 1
                continue
            nmm_hint = infer_linguistic_nmm_hint(english)

        try:
            clip, info = mogloss_npz_to_canonical(
                kp,
                sc,
                fps=15.0,
                aspect_ratio=vid_aspect.get(vid),
                ref_face_h_over_iod=ref_face_h_over_iod,
                snap_standard=True,
                trim_rest=is_isolated,
            )
            ok, reason = clip_passes_quality_filter(clip, max_frames=180 if is_isolated else 450)
            if not ok:
                rejects[reason] += 1
                continue

            row: dict[str, Any] = {
                "clip_id": cid,
                "corpus": dataset,
                "video_id": vid,
                "signer_id": str(meta.get("signer") or vid),
                "split": sp,
                "english": english,
                "gloss": gloss,
                "nmm_text_hint": nmm_hint,
                "fps": float(clip.fps),
                "num_frames": int(len(clip.xy)),
                "aspect_ratio": float(info["aspect_ratio"]),
                "xy_f16": clip.xy.astype(np.float16).tobytes(),
                "xy_shape": list(clip.xy.shape),
                "conf_f16": clip.conf.astype(np.float16).tobytes(),
                "stats_json": json.dumps(clip.stats),
            }
            if is_isolated:
                pinfo = extract_phonological_plan(clip.xy)
                row.update(
                    {
                        "phonological_plan": pinfo["plan"],
                        "hands_type": pinfo["hands"],
                        "handshape": pinfo["hs"],
                        "location": pinfo["loc"],
                        "movement": pinfo["mov"],
                        "palm": pinfo["palm"],
                    }
                )
            rows_by_split[sp].append(row)
            ar_hist[f"{info['aspect_ratio']:.2f}"] += 1
        except Exception:
            rejects["convert_err"] += 1

    # Write per-split Zstd Parquet shards for this tar
    split_counts: dict[str, int] = {}
    for sp, rlist in rows_by_split.items():
        if not rlist:
            continue
        out_dir = Path(VOL_MOUNT) / "mogloss" / dataset / sp
        out_dir.mkdir(parents=True, exist_ok=True)
        out_pq = out_dir / f"{tar_stem}.parquet"
        pq.write_table(pa.Table.from_pylist(rlist), out_pq, compression="zstd")
        split_counts[sp] = len(rlist)

    # Free local tar cache immediately
    try:
        tar_local.unlink(missing_ok=True)
    except Exception:
        pass

    summary = {
        "dataset": dataset,
        "tar": tar_stem,
        "seen": len(raw_items),
        "kept": sum(split_counts.values()),
        "splits": split_counts,
        "rejects": dict(rejects),
        "top_aspect_ratios": dict(ar_hist.most_common(5)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    done_marker.parent.mkdir(parents=True, exist_ok=True)
    done_marker.write_text(json.dumps(summary), encoding="utf-8")
    vol.commit()
    print(f"[ingest] {dataset}/{tar_stem}: kept={summary['kept']}/{summary['seen']} splits={split_counts} ({summary['elapsed_sec']}s)", flush=True)
    return summary


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    timeout=7200,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def orchestrate_mogloss_ingest(
    ds_list: list[str],
    ref_face_h_over_iod: float = 1.9061,
    force: bool = False,
) -> dict[str, Any]:
    """Server-side orchestrator so `--detach` survives local sleep/network drops."""
    t0 = time.time()
    print(f"[orch] Preparing metadata for: {ds_list} (force={force})", flush=True)
    prep = prepare_mogloss_metadata.remote(ds_list)
    print(f"[orch] Metadata ready: {json.dumps(prep)}", flush=True)

    vol.reload()
    tar_lists = json.loads((Path(VOL_MOUNT) / "mogloss" / "_meta" / "tar_lists.json").read_text(encoding="utf-8"))
    jobs: list[tuple[str, str, float, bool]] = []
    for ds in ds_list:
        for tpath in tar_lists.get(ds, []):
            jobs.append((ds, tpath, float(ref_face_h_over_iod), bool(force)))

    print(f"[orch] Launching {len(jobs)} tar workers (max_containers=16, ref_iod={ref_face_h_over_iod})...", flush=True)
    results = list(ingest_mogloss_tar.starmap(jobs, order_outputs=False))

    agg: dict[str, dict[str, Any]] = {}
    for ds in ds_list:
        sub = [r for r in results if r["dataset"] == ds]
        sp_tot: Counter[str] = Counter()
        rej_tot: Counter[str] = Counter()
        for r in sub:
            for k, v in r.get("splits", {}).items():
                sp_tot[k] += int(v)
            for k, v in r.get("rejects", {}).items():
                rej_tot[k] += int(v)
        agg[ds] = {
            "tars": len(sub),
            "seen": sum(int(r.get("seen", 0)) for r in sub),
            "kept": sum(int(r.get("kept", 0)) for r in sub),
            "splits": dict(sp_tot),
            "rejects": dict(rej_tot),
        }

    vol.reload()
    out = Path(VOL_MOUNT) / "mogloss" / "manifest.json"
    prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    prev.update(agg)
    out.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    vol.commit()

    elapsed = round(time.time() - t0, 1)
    print(f"\n[orch] === INGESTION COMPLETE ({elapsed}s) ===", flush=True)
    print(json.dumps(agg, indent=2), flush=True)
    return {"elapsed_sec": elapsed, "datasets": agg}


@app.local_entrypoint()
def main(
    action: str = "calibrate",
    tier: int = 1,
    datasets: str = "",
    ref_face_h_over_iod: float = 1.9061,
    tokenizer_tag: str = "fsq_v6_full",
    force: bool = False,
) -> None:
    if action == "calibrate":
        res = calibrate_and_check_fsq.remote(tokenizer_tag=tokenizer_tag)
        print(json.dumps(res, indent=2))
        return

    if action == "ingest":
        if datasets.strip():
            ds_list = [d.strip() for d in datasets.split(",") if d.strip()]
        else:
            ds_list = list(TIER2_DATASETS if tier >= 2 else TIER1_DATASETS)

        res = orchestrate_mogloss_ingest.remote(ds_list=ds_list, ref_face_h_over_iod=float(ref_face_h_over_iod), force=force)
        print(json.dumps(res, indent=2))
        return

    raise ValueError(f"Unknown action: {action!r}. Use 'calibrate' or 'ingest'.")
