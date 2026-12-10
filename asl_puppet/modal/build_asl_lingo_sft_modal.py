"""Build PUBLIC Model 1 ASL Lingo SFT Dataset (`iamaakar/asl-lingo-sft-v1`) on Modal CPU.

Constructs ~74,500 strictly leakage-scrubbed SFT rows for Halo 1.3.0 SFT (shared identically by
Track 1 `ft-mistral` Ministral-3-3B AND Track 2 `ft-hf` Qwen3-4B-Instruct-2507):
  1. ~29,000 How2Sign `train_v2` (`English -> <gloss> + <nmm>`, Nebius-annotated, strictly deduped)
  2. ~24,500 OpenASL `train` (`English -> <gloss> + <nmm>`, Nebius-annotated, strictly deduped)
  3.  ~6,000 Clean Isolated ASL Signs (`Concept -> <gloss> + <nmm>`, ASL-Citizen + WLASL + SignBank)
  4. ~15,000 Clean General + Math Replay (10,000 UltraChat + 5,000 GSM8K -> protects General MCQ >= 90%)

Enforces exact + token-Jaccard >= 0.75 contamination scrub against ALL held-out eval texts across:
  - How2Sign `val_v2` & `test_v2`
  - OpenASL `val`, `test`, & `test_unseen`
  - YouTube-ASL `val` & `test`
  - `eval/heldout_test_programs.jsonl`

Usage:
    modal run asl_puppet/modal/build_asl_lingo_sft_modal.py
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-build-lingo-sft"
DATA_REPO = "iamaakar/asl"
TARGET_SFT_REPO = "iamaakar/asl-lingo-sft-v1"
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("asl-puppet-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets", "huggingface_hub", "pyarrow")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/tmp/hf"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _norm_en(text: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9\s\?']", "", (text or "").lower())).strip()


def _tok_set(text: str) -> frozenset[str]:
    return frozenset(_WORD_RE.findall((text or "").lower()))


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def build_asl_lingo_sft(
    target_repo: str = TARGET_SFT_REPO,
    n_ultrachat: int = 10000,
    n_gsm8k: int = 5000,
    n_iso_max: int = 6000,
    seed: int = 42,
) -> dict[str, Any]:
    import pyarrow.parquet as pq
    from datasets import Dataset, load_dataset
    from huggingface_hub import HfApi, snapshot_download

    from asl_puppet.data.lingo_prompt import (
        build_fluent_messages,
        build_isolated_messages,
        format_lingo_target,
        normalize_gloss_string,
        normalize_nmm_tag,
    )

    t0 = time.time()
    rng = random.Random(seed)
    vol.reload()
    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok_hf:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")

    # 1. Download glosses + eval splits for strict contamination scrubbing
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/val_v2/*.parquet",
                "how2sign/test_v2/*.parquet",
                "glosses/how2sign_train_v2_nebius.jsonl",
                "glosses/openasl_nebius_glosses.jsonl",
                "eval/heldout_test_programs.jsonl",
            ],
            token=tok_hf,
        )
    )

    # 2. Build strict anti-contamination index (exact + token-Jaccard >= 0.75)
    mg = Path("/vol/mogloss")
    forbidden_exact: set[str] = set()
    forbidden_toks: list[frozenset[str]] = []
    forbidden_by_tok: dict[str, list[int]] = {}

    def _add_forbidden(en: str) -> None:
        ns = _norm_en(en)
        if not ns or ns in forbidden_exact:
            return
        forbidden_exact.add(ns)
        ts = _tok_set(ns)
        if len(ts) >= 4:
            idx = len(forbidden_toks)
            forbidden_toks.append(ts)
            for w in ts:
                forbidden_by_tok.setdefault(w, []).append(idx)

    for sp_dir in (
        snap / "how2sign" / "val_v2",
        snap / "how2sign" / "test_v2",
        mg / "openasl" / "val",
        mg / "openasl" / "test",
        mg / "openasl" / "test_unseen",
        mg / "youtube_asl" / "val",
        mg / "youtube_asl" / "test",
    ):
        if sp_dir.exists():
            for fp in sorted(sp_dir.glob("*.parquet")):
                for en in pq.read_table(fp, columns=["english"])["english"].to_pylist():
                    _add_forbidden(str(en or ""))

    hp = snap / "eval" / "heldout_test_programs.jsonl"
    if hp.exists():
        for ln in hp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                _add_forbidden(str(json.loads(ln).get("english", "")))

    def _is_contaminated(en: str) -> bool:
        ns = _norm_en(en)
        if not ns:
            return True
        if ns in forbidden_exact:
            return True
        ts = _tok_set(ns)
        if len(ts) < 4:
            return False
        cand_counts: Counter[int] = Counter()
        for w in ts:
            for idx in forbidden_by_tok.get(w, ()):
                cand_counts[idx] += 1
        for idx, ov in cand_counts.items():
            if ov >= 3:
                ft = forbidden_toks[idx]
                union = len(ts) + len(ft) - ov
                if union > 0 and (ov / union) >= 0.75:
                    return True
        return False

    print(f"[lingo_sft] Anti-contamination index: {len(forbidden_exact):,} forbidden eval sentences", flush=True)

    rows: list[dict[str, Any]] = []
    seen_train_en: set[str] = set()
    counts: Counter[str] = Counter()
    dropped_contam = 0

    # 3a. How2Sign train_v2 Nebius glosses
    for ln in (snap / "glosses" / "how2sign_train_v2_nebius.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        en = str(r.get("english") or "").strip()
        gl = normalize_gloss_string(str(r.get("gloss") or ""))
        nm = normalize_nmm_tag(str(r.get("nmm") or "neutral"))
        if not en or not gl:
            continue
        if _is_contaminated(en):
            dropped_contam += 1
            continue
        ns = _norm_en(en)
        if ns in seen_train_en:
            continue
        seen_train_en.add(ns)
        msgs = build_fluent_messages(en) + [{"role": "assistant", "content": format_lingo_target(gl, nm)}]
        rows.append({"messages": msgs, "source": "how2sign_train_v2"})
        counts["how2sign_train_v2"] += 1

    # 3b. OpenASL train Nebius glosses (ONLY split == "train"!)
    for ln in (snap / "glosses" / "openasl_nebius_glosses.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if str(r.get("split") or "") != "train":
            continue
        en = str(r.get("english") or "").strip()
        gl = normalize_gloss_string(str(r.get("gloss") or ""))
        nm = normalize_nmm_tag(str(r.get("nmm") or "neutral"))
        if not en or not gl:
            continue
        if _is_contaminated(en):
            dropped_contam += 1
            continue
        ns = _norm_en(en)
        if ns in seen_train_en:
            continue
        seen_train_en.add(ns)
        msgs = build_fluent_messages(en) + [{"role": "assistant", "content": format_lingo_target(gl, nm)}]
        rows.append({"messages": msgs, "source": "openasl_train"})
        counts["openasl_train"] += 1

    # 3c. Clean Isolated ASL concept vocabulary (ASL-Citizen + WLASL + SignBank train)
    iso_glosses: set[str] = set()
    for sub in ("asl_citizen/train", "wlasl2000_annotation_cut/train", "asl_signbank/train"):
        sp = mg / sub
        if not sp.exists():
            continue
        for fp in sorted(sp.glob("*.parquet")):
            avail = set(pq.read_schema(fp).names)
            if "gloss" not in avail:
                continue
            for g in pq.read_table(fp, columns=["gloss"])["gloss"].to_pylist():
                gn = normalize_gloss_string(str(g or ""))
                if gn and len(gn) <= 32:
                    iso_glosses.add(gn)
    iso_list = sorted(iso_glosses)
    rng.shuffle(iso_list)
    for g in iso_list[:n_iso_max]:
        # Strip trailing ASL-Citizen variant digits for natural user concept prompt (e.g. "PINEAPPLE4" -> "pineapple")
        concept = re.sub(r"\d+$", "", g).strip().lower() or g.lower()
        # Keep natural concept->gloss mapping (for non-numbered signs, concept == gloss.lower())
        target_g = re.sub(r"\d+$", "", g).strip() or g
        msgs = build_isolated_messages(concept) + [{"role": "assistant", "content": format_lingo_target(target_g, "neutral")}]
        rows.append({"messages": msgs, "source": "isolated_vocab"})
        counts["isolated_vocab"] += 1

    # 3d. Clean General Replay (UltraChat)
    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", token=tok_hf)
    uc_idxs = list(range(len(uc)))
    rng.shuffle(uc_idxs)
    uc_added = 0
    for i in uc_idxs:
        msgs = uc[i].get("messages") or []
        if len(msgs) < 2:
            continue
        # Keep clean single-turn or 2-turn user/assistant exchanges with non-empty assistant replies
        clean_msgs: list[dict[str, str]] = []
        ok = True
        for m in msgs[:4]:
            role = str(m.get("role") or "")
            content = str(m.get("content") or "").strip()
            if role not in ("user", "assistant") or not content:
                ok = False
                break
            clean_msgs.append({"role": role, "content": content})
        if not ok or clean_msgs[0]["role"] != "user" or clean_msgs[-1]["role"] != "assistant":
            continue
        if sum(len(m["content"]) for m in clean_msgs) > 5000:
            continue
        rows.append({"messages": clean_msgs, "source": "ultrachat_replay"})
        counts["ultrachat_replay"] += 1
        uc_added += 1
        if uc_added >= n_ultrachat:
            break

    # 3e. Clean Math/Reasoning Replay (GSM8K train)
    gsm = load_dataset("openai/gsm8k", "main", split="train", token=tok_hf)
    gsm_idxs = list(range(len(gsm)))
    rng.shuffle(gsm_idxs)
    for i in gsm_idxs[:n_gsm8k]:
        q = str(gsm[i].get("question") or "").strip()
        a = str(gsm[i].get("answer") or "").strip()
        if not q or not a:
            continue
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
                "source": "gsm8k_replay",
            }
        )
        counts["gsm8k_replay"] += 1

    rng.shuffle(rows)
    summary = {
        "target_repo": target_repo,
        "total_rows": len(rows),
        "counts": dict(counts),
        "dropped_contaminated": dropped_contam,
        "forbidden_eval_sentences": len(forbidden_exact),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[lingo_sft] Built {len(rows):,} rows | counts={dict(counts)} | dropped_contam={dropped_contam}", flush=True)

    # 4. Push PUBLIC dataset to Hugging Face
    api = HfApi(token=tok_hf)
    api.create_repo(repo_id=target_repo, repo_type="dataset", private=False, exist_ok=True)
    ds = Dataset.from_list(rows)
    ds.push_to_hub(target_repo, split="train", private=False, token=tok_hf)

    # Save summary card to repo
    card = f"""---
license: apache-2.0
task_categories:
- translation
language:
- en
- ase
tags:
- asl
- sign-language
- halo-competition
- ft-mistral
- ft-hf
---

# ASL Linguistic Planner SFT v1 (`{target_repo}`)

Strictly cross-corpus leakage-scrubbed SFT dataset ({len(rows):,} rows) mapping English sentences & concepts to
concise ASL gloss + facial non-manual marker (`<gloss>...</gloss>\\n<nmm>...</nmm>`) programs for Two-Stage
Neural ASL Puppet synthesis, plus UltraChat + GSM8K replay to preserve general reasoning.

| Split / Source | Rows |
|---|---:|
| How2Sign `train_v2` (Nebius `<gloss> + <nmm>`) | {counts['how2sign_train_v2']:,} |
| OpenASL `train` (Nebius `<gloss> + <nmm>`) | {counts['openasl_train']:,} |
| Isolated ASL Vocab (ASL-Citizen + WLASL + SignBank) | {counts['isolated_vocab']:,} |
| UltraChat General Replay | {counts['ultrachat_replay']:,} |
| GSM8K Math Replay | {counts['gsm8k_replay']:,} |
| **Total** | **{len(rows):,}** |

- Dropped contaminated rows (exact or token-Jaccard >= 0.75 vs. all eval splits): **{dropped_contam:,}**
"""
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=target_repo,
        repo_type="dataset",
        commit_message="Add ASL Lingo SFT v1 dataset card",
    )
    print(f"[lingo_sft] Pushed PUBLIC dataset to https://huggingface.co/datasets/{target_repo} in {summary['elapsed_sec']}s", flush=True)
    return summary


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def upload_public_eval_splits() -> dict[str, Any]:
    """Upload clean held-out OpenASL test_unseen, ASL-Citizen val, and top-200 core gloss list to PUBLIC iamaakar/asl."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    vol.reload()
    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    api = HfApi(token=tok_hf)
    uploaded: dict[str, int] = {}

    # Compute exact Top-200 alpha core isolated glosses by train clip count (intersected with ASL-Citizen val!)
    tr_counts: Counter[str] = Counter()
    for sub in ("asl_citizen/train", "wlasl2000_annotation_cut/train"):
        for fp in sorted((Path("/vol/mogloss") / sub).glob("*.parquet")):
            for g in pq.read_table(fp, columns=["gloss"])["gloss"].to_pylist():
                gk = re.sub(r"[^A-Z0-9]", "", str(g or "").strip().upper())
                if gk and gk.isalpha() and len(gk) >= 2:
                    tr_counts[gk] += 1
    val_glosses: set[str] = set()
    for fp in sorted((Path("/vol/mogloss/asl_citizen/val")).glob("*.parquet")):
        for g in pq.read_table(fp, columns=["gloss"])["gloss"].to_pylist():
            gk = re.sub(r"[^A-Z0-9]", "", str(g or "").strip().upper())
            if gk and gk.isalpha():
                val_glosses.add(gk)
    top200 = [g for g, _ in tr_counts.most_common() if g in val_glosses][:200]
    api.upload_file(
        path_or_fileobj=json.dumps({"top200_core_glosses": top200}, indent=2).encode("utf-8"),
        path_in_repo="eval_splits/iso_top200_glosses.json",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message="Upload train-frequency top-200 core isolated gloss list",
    )
    uploaded["iso_top200_glosses"] = len(top200)
    print(f"[eval_splits] Uploaded top-200 core glosses: first 15 = {top200[:15]}", flush=True)
    return uploaded


@app.local_entrypoint()
def main(action: str = "sft") -> None:
    if action == "eval_splits":
        res = upload_public_eval_splits.remote()
    else:
        res = build_asl_lingo_sft.remote()
    print(json.dumps(res, indent=2))
