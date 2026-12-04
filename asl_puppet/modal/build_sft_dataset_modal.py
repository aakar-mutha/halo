"""Modal GPU builder for the Stage-1 Halo SFT dataset (``iamaakar/asl-puppet-sft``).

Steps performed server-side on Modal L4 (~2 min, ~$0.03):
  1. Downloads ``how2sign/{train_v2,val_v2,test_v2}`` Parquets, ``tokenizer/fsq_v5_full/fsq_tokenizer.pt``,
     and Nebius gloss caches from ``iamaakar/asl``.
  2. Reconciles ``train`` and ``test`` Nebius glosses with extracted video NMM kinematics
     (``headshake_score``, ``brow_raise_delta_p95``, ``nmm_text_hint``) and uploads reconciled
     ``glosses/how2sign_{train,test}_v2_nebius.jsonl`` back to ``iamaakar/asl``.
  3. Strictly deduplicates ``train_v2`` against ``val_v2`` and ``test_v2`` by normalized English
     sentence AND ``video_id`` (0% eval contamination — Competition Step 3).
  4. Encodes every clip on GPU with ``fsq_v5_full`` into ``<gloss>`` + ``<nmm>`` + ``<motion>``
     wrapped in the pinned fixed ``ASL_SYSTEM_PROMPT`` (no Ministral-3 date injection).
  5. Mixes ~20% clean general-capability replay rows from ``HuggingFaceH4/ultrachat_200k``
     (filtering empty assistant turns and long docs > 10k chars) for Competition Step 4.
  6. Pushes ``train``, ``val``, and ``test`` splits as a PRIVATE Hugging Face dataset
     ``iamaakar/asl-puppet-sft`` (clean ``messages`` column, zero schema clash with pose Parquets).
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-build-sft"
POSE_REPO = "iamaakar/asl"
SFT_REPO = "iamaakar/asl-puppet-sft"

app = modal.App(APP_NAME)
hf_secret = modal.Secret.from_name("huggingface-secret")
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

build_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "scipy", "pyarrow", "huggingface_hub", "datasets")
    .env({"PYTHONPATH": "/root"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)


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


def _load_gloss_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["clip_id"]] = rec
    return out


def _reconcile_gloss_map(
    raw_map: dict[str, dict[str, Any]],
    parquet_dir: Path,
) -> tuple[dict[str, dict[str, Any]], int]:
    import pyarrow.parquet as pq

    from asl_puppet.data.annotate_gloss_nebius import reconcile_nmm_with_video

    cols = ["clip_id", "nmm_text_hint", "headshake_score", "brow_raise_delta_p95"]
    vid_stats: dict[str, dict[str, Any]] = {}
    for pf in sorted(parquet_dir.glob("*.parquet")):
        tbl = pq.read_table(pf, columns=cols)
        for r in tbl.to_pylist():
            vid_stats[r["clip_id"]] = r

    reconciled: dict[str, dict[str, Any]] = {}
    n_rec = 0
    for cid, rec in raw_map.items():
        new_rec = dict(rec)
        st = vid_stats.get(cid)
        if st is not None:
            base_llm_nmm = new_rec.get("llm_nmm", new_rec.get("nmm", "neutral"))
            new_rec["llm_nmm"] = base_llm_nmm
            new_rec["nmm"] = reconcile_nmm_with_video(
                base_llm_nmm,
                headshake_score=float(st.get("headshake_score", 0.0)),
                brow_raise_delta=float(st.get("brow_raise_delta_p95", 0.0)),
                text_hint=str(st.get("nmm_text_hint", "neutral")),
            )
            new_rec["video_reconciled"] = True
            n_rec += 1
        reconciled[cid] = new_rec
    return reconciled, n_rec


def _valid_ultrachat_messages(msgs: list[dict[str, str]]) -> bool:
    """Ministral-3 chat template refuses empty assistant turns; also keep docs well within 4096 tokens."""
    if not msgs or len(msgs) < 2:
        return False
    total_chars = 0
    has_assistant = False
    for m in msgs:
        role = (m.get("role") or "").strip()
        content = (m.get("content") or "").strip()
        if not role or not content:
            return False
        if role == "assistant":
            has_assistant = True
        total_chars += len(content)
    return has_assistant and total_chars <= 10000


@app.function(
    image=build_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=3600,
    secrets=[hf_secret],
)
def build_and_push_sft_dataset(
    pose_repo: str = POSE_REPO,
    sft_repo: str = SFT_REPO,
    replay_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download

    from asl_puppet.data.build_halo_datasets import format_asl_conversation, normalize_english
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    rng = random.Random(seed)
    token = _get_hf_token()
    api = HfApi(token=token)

    root = Path(
        snapshot_download(
            repo_id=pose_repo,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/train_v2/*.parquet",
                "how2sign/val_v2/*.parquet",
                "how2sign/test_v2/*.parquet",
                "tokenizer/fsq_v5_full/fsq_tokenizer.pt",
                "glosses/*.jsonl",
            ],
            token=token,
        )
    )
    print(f"[build_sft] Downloaded assets from {pose_repo} in {time.time() - t0:.1f}s", flush=True)

    # 1. Reconcile train & test Nebius glosses with extracted video NMM stats and back up to iamaakar/asl
    val_gloss = _load_gloss_jsonl(root / "glosses" / "how2sign_val_v2_nebius.jsonl")
    test_gloss_raw = _load_gloss_jsonl(root / "glosses" / "how2sign_test_nebius_raw.jsonl")
    train_gloss_raw = _load_gloss_jsonl(root / "glosses" / "how2sign_train_nebius_raw.jsonl")

    test_gloss, n_test_rec = _reconcile_gloss_map(test_gloss_raw, root / "how2sign" / "test_v2")
    train_gloss, n_train_rec = _reconcile_gloss_map(train_gloss_raw, root / "how2sign" / "train_v2")
    print(f"[build_sft] Video-reconciled NMMs: test={n_test_rec}, train={n_train_rec}", flush=True)

    rec_dir = Path("/tmp/reconciled_glosses")
    rec_dir.mkdir(parents=True, exist_ok=True)
    for fname, gmap in (
        ("how2sign_test_v2_nebius.jsonl", test_gloss),
        ("how2sign_train_v2_nebius.jsonl", train_gloss),
    ):
        p = rec_dir / fname
        p.write_text("\n".join(json.dumps(v) for v in gmap.values()) + "\n", encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"glosses/{fname}",
            repo_id=pose_repo,
            repo_type="dataset",
            commit_message=f"Upload video-reconciled {fname}",
        )

    # 2. Load final FSQ v5 tokenizer on GPU
    device = torch.device("cuda")
    ckpt = torch.load(root / "tokenizer" / "fsq_v5_full" / "fsq_tokenizer.pt", map_location=device, weights_only=False)
    tok = FactoredASLTokenizer(FSQConfig.from_dict(ckpt["config"])).to(device).eval()
    tok.load_state_dict(ckpt["state_dict"])

    train_clips = load_parquet_clips([str(root / "how2sign" / "train_v2")])
    val_clips = load_parquet_clips([str(root / "how2sign" / "val_v2")])
    test_clips = load_parquet_clips([str(root / "how2sign" / "test_v2")])

    # 3. Strict train/eval dedup by normalized English AND video_id (Competition Step 3)
    forbidden_sents = {normalize_english(c["english"]) for c in val_clips + test_clips if normalize_english(c["english"])}
    forbidden_vids = {c.get("video_id", "") for c in val_clips + test_clips if c.get("video_id", "")}

    def _encode_split(
        clips: list[dict[str, Any]],
        gmap: dict[str, dict[str, Any]],
        *,
        exclude_forbidden: bool = False,
        max_steps: int = 120,  # <= 1,320 motion tokens (~24s clip at 5 Hz), fits cleanly in max_length=4096
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        rows: list[dict[str, Any]] = []
        stats = {"kept": 0, "skip_overlap": 0, "skip_missing_gloss": 0, "skip_too_long": 0}
        for c in clips:
            ns = normalize_english(c["english"])
            vid = c.get("video_id", "")
            if exclude_forbidden and ((not ns) or (ns in forbidden_sents) or (vid and vid in forbidden_vids)):
                stats["skip_overlap"] += 1
                continue
            g = gmap.get(c["clip_id"])
            gloss = (g.get("gloss", "") if g else "").strip()
            if not gloss:
                stats["skip_missing_gloss"] += 1
                continue
            codes = tok.encode_clip(c["xy"])
            n_steps = len(codes["torso"])
            if exclude_forbidden and n_steps > max_steps:
                stats["skip_too_long"] += 1
                continue
            motion_text = tok.codes_to_text(codes)
            nmm = (g.get("nmm", "neutral") if g else "neutral").strip() or "neutral"
            rows.append(
                {
                    "clip_id": c["clip_id"],
                    "source": "asl",
                    "english": c["english"],
                    "gloss": gloss,
                    "nmm": nmm,
                    "num_motion_steps": int(n_steps),
                    "messages": format_asl_conversation(c["english"], gloss, nmm, motion_text),
                }
            )
            stats["kept"] += 1
        return rows, stats

    t_enc = time.time()
    train_asl_rows, train_stats = _encode_split(train_clips, train_gloss, exclude_forbidden=True)
    val_asl_rows, val_stats = _encode_split(val_clips, val_gloss, exclude_forbidden=False)
    test_asl_rows, test_stats = _encode_split(test_clips, test_gloss, exclude_forbidden=False)
    print(
        f"[build_sft] Encoded splits in {time.time() - t_enc:.1f}s | "
        f"train={train_stats} val={val_stats} test={test_stats}",
        flush=True,
    )

    # 4. Mix ~20% general-capability replay from UltraChat 200K (Competition Step 4 General Check)
    target_replay = int(round(len(train_asl_rows) * replay_ratio / max(1.0 - replay_ratio, 0.05)))
    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    replay_rows: list[dict[str, Any]] = []
    for idx, ex in enumerate(uc):
        msgs = ex.get("messages") or []
        if not _valid_ultrachat_messages(msgs):
            continue
        # Pin a clean, date-free system prompt so Ministral-3 hub template does not inject today's date
        clean_msgs = [
            {"role": "system", "content": "You are a helpful, accurate, and concise assistant."},
            *[{"role": m["role"], "content": m["content"].strip()} for m in msgs],
        ]
        replay_rows.append(
            {
                "clip_id": f"ultrachat_{idx}",
                "source": "general_replay",
                "english": "",
                "gloss": "",
                "nmm": "",
                "num_motion_steps": 0,
                "messages": clean_msgs,
            }
        )
        if len(replay_rows) >= target_replay:
            break

    train_all = train_asl_rows + replay_rows
    rng.shuffle(train_all)
    print(
        f"[build_sft] Final train split: {len(train_all)} rows "
        f"({len(train_asl_rows)} ASL + {len(replay_rows)} UltraChat replay = {len(replay_rows)/len(train_all):.1%})",
        flush=True,
    )

    # 5. Write clean Parquet splits and upload to PRIVATE HF dataset repo iamaakar/asl-puppet-sft
    out_dir = Path("/tmp/asl_puppet_sft_repo")
    (out_dir / "data").mkdir(parents=True, exist_ok=True)

    for split_name, rows in (("train", train_all), ("val", val_asl_rows), ("test", test_asl_rows)):
        tbl = pa.Table.from_pylist(rows)
        pq.write_table(tbl, out_dir / "data" / f"{split_name}-00000-of-00001.parquet", compression="zstd")

    summary = {
        "pose_repo": pose_repo,
        "tokenizer": "tokenizer/fsq_v5_full/fsq_tokenizer.pt",
        "train_asl_rows": len(train_asl_rows),
        "train_general_replay_rows": len(replay_rows),
        "train_total_rows": len(train_all),
        "val_rows": len(val_asl_rows),
        "test_rows": len(test_asl_rows),
        "train_stats": train_stats,
        "val_stats": val_stats,
        "test_stats": test_stats,
        "replay_source": "HuggingFaceH4/ultrachat_200k@train_sft",
        "gloss_source": "nebius: Qwen/Qwen3-30B-A3B-Instruct-2507 (video-reconciled NMM)",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "---\n"
        "configs:\n"
        "  - config_name: default\n"
        "    data_files:\n"
        "      - split: train\n"
        "        path: data/train-*.parquet\n"
        "      - split: val\n"
        "        path: data/val-*.parquet\n"
        "      - split: test\n"
        "        path: data/test-*.parquet\n"
        "---\n\n"
        "# ASL Puppet Stage-1 SFT Dataset (White Circle Halo Competition)\n\n"
        "Built for the **White Circle Halo Competition** (`ft-mistral`, `mistralai/Ministral-3-8B-Instruct-2512-BF16`).\n\n"
        f"- **ASL train rows:** {len(train_asl_rows)} (strictly deduplicated against `val` and `test` by normalized English & `video_id`)\n"
        f"- **General-capability replay:** {len(replay_rows)} rows from `HuggingFaceH4/ultrachat_200k` (~{replay_ratio:.0%})\n"
        f"- **Val / Test ASL rows:** {len(val_asl_rows)} / {len(test_asl_rows)}\n"
        "- **Motion tokenizer:** 6-part FSQ v5 (`iamaakar/asl/tokenizer/fsq_v5_full/fsq_tokenizer.pt`, 13/13 gates PASS on `val_v2` & `test_v2`)\n"
        "- **Silver Gloss + NMM:** Nebius Token Factory `Qwen/Qwen3-30B-A3B-Instruct-2507`, reconciled with extracted facial kinematics\n",
        encoding="utf-8",
    )

    api.create_repo(repo_id=sft_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=sft_repo,
        repo_type="dataset",
        commit_message=f"Build deduplicated Stage-1 SFT dataset ({len(train_all)} train, {len(val_asl_rows)} val, {len(test_asl_rows)} test)",
    )
    print(f"[build_sft] Uploaded PRIVATE dataset to {sft_repo} in {time.time() - t0:.1f}s", flush=True)
    return summary
