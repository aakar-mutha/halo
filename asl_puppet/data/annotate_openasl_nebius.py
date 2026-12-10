"""Fast resumable Nebius Token Factory `<gloss> + <nmm>` annotator for OpenASL (`train` 25k + `val` + `test_unseen`).

Streams official `HenryH101/MoGloss` OpenASL metadata & splits, enforces strict cross-corpus
normalized-English deduplication against held-out splits, annotates via Nebius Token Factory
(`Qwen/Qwen3-30B-A3B-Instruct-2507`), and uploads to `iamaakar/asl/glosses/openasl_nebius_glosses.jsonl`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from asl_puppet.data.annotate_gloss_nebius import (
    DEFAULT_MODEL,
    NEBIUS_BASE_URL,
    _load_nebius_key,
    call_nebius_chat,
    reconcile_nmm_with_video,
)
from asl_puppet.data.extract_poses import infer_linguistic_nmm_hint

MOGLOSS_REPO = "HenryH101/MoGloss"
DATA_REPO = "iamaakar/asl"
_WS_RE = re.compile(r"\s+")


def _norm_en(text: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9\s]", "", (text or "").lower())).strip()


def _extract_caption(meta: dict[str, Any]) -> str:
    sb = meta.get("setting_b") or {}
    sa = meta.get("setting_a") or {}
    return str(sb.get("caption") or sa.get("caption") or "").strip()


def _load_hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        return tok
    for cand in (Path(".env"), Path("halo-private/.env"), Path(__file__).resolve().parents[2] / ".env"):
        if cand.exists():
            for line in cand.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith("HF_TOKEN="):
                    return s.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-jsonl", type=Path, default=Path("eval/openasl_nebius_glosses.jsonl"))
    p.add_argument("--n-train", type=int, default=25000)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--upload", action="store_true", default=True)
    args = p.parse_args()

    api_key = _load_nebius_key()
    if not api_key:
        raise SystemExit("Missing NEBIUS_API_KEY in env or .env")

    t0 = time.time()
    meta_path = Path(hf_hub_download(MOGLOSS_REPO, "metadata/openasl.jsonl", repo_type="dataset"))
    sp_train = set(Path(hf_hub_download(MOGLOSS_REPO, "splits/setting_b/train.txt", repo_type="dataset")).read_text(encoding="utf-8").splitlines())
    sp_val = set(Path(hf_hub_download(MOGLOSS_REPO, "splits/setting_b/val.txt", repo_type="dataset")).read_text(encoding="utf-8").splitlines())
    sp_unseen = set(Path(hf_hub_download(MOGLOSS_REPO, "splits/openasl_test_unseen.txt", repo_type="dataset")).read_text(encoding="utf-8").splitlines())
    sp_test = set(Path(hf_hub_download(MOGLOSS_REPO, "splits/setting_b/test_openasl.txt", repo_type="dataset")).read_text(encoding="utf-8").splitlines())

    val_rows: list[dict[str, str]] = []
    unseen_rows: list[dict[str, str]] = []
    train_rows: list[dict[str, str]] = []
    forbidden_en: set[str] = set()

    with meta_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            cid = str(rec["id"])
            en = _extract_caption(rec)
            if not en or len(en) < 2:
                continue
            if cid in sp_unseen:
                unseen_rows.append({"clip_id": cid, "english": en, "split": "test_unseen"})
                forbidden_en.add(_norm_en(en))
            elif cid in sp_val:
                val_rows.append({"clip_id": cid, "english": en, "split": "val"})
                forbidden_en.add(_norm_en(en))
            elif cid in sp_test:
                forbidden_en.add(_norm_en(en))
            elif cid in sp_train:
                train_rows.append({"clip_id": cid, "english": en, "split": "train"})

    # Strict dedup of train against val/test/test_unseen
    train_clean = [r for r in train_rows if _norm_en(r["english"]) not in forbidden_en]
    train_clean.sort(key=lambda r: r["clip_id"])
    rng = random.Random(args.seed)
    rng.shuffle(train_clean)
    selected = unseen_rows + val_rows + train_clean[: args.n_train]
    print(
        f"[openasl_nebius] Selected {len(selected):,} rows "
        f"(test_unseen={len(unseen_rows)}, val={len(val_rows)}, train={min(args.n_train, len(train_clean))})",
        flush=True,
    )

    done: set[str] = set()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if args.output_jsonl.exists():
        for ln in args.output_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done.add(str(json.loads(ln)["clip_id"]))
                except Exception:
                    continue

    todo = [r for r in selected if r["clip_id"] not in done]
    print(f"[openasl_nebius] To annotate: {len(todo):,} (already cached: {len(done):,}) with {args.workers} workers", flush=True)

    def _job(r: dict[str, str]) -> dict[str, Any]:
        gloss, llm_nmm = call_nebius_chat(r["english"], api_key=api_key, model=args.model, base_url=NEBIUS_BASE_URL)
        hint = infer_linguistic_nmm_hint(r["english"])
        final_nmm = reconcile_nmm_with_video(llm_nmm, headshake_score=0.0, brow_raise_delta=0.0, text_hint=hint)
        return {
            "clip_id": r["clip_id"],
            "split": r["split"],
            "english": r["english"],
            "gloss": gloss,
            "llm_nmm": llm_nmm,
            "nmm": final_nmm,
            "model": f"nebius: {args.model}",
        }

    ok = fail = 0
    if todo:
        t_run = time.time()
        with args.output_jsonl.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                # Submit in chunks of 2000 so memory stays flat & progress is steady
                for s in range(0, len(todo), 2000):
                    chunk = todo[s : s + 2000]
                    futs = [pool.submit(_job, r) for r in chunk]
                    for fut in concurrent.futures.as_completed(futs):
                        try:
                            rec = fut.result()
                            fout.write(json.dumps(rec) + "\n")
                            ok += 1
                        except Exception as exc:
                            fail += 1
                            if fail <= 10 or fail % 50 == 0:
                                print(f"[warn] fail #{fail}: {exc}", flush=True)
                        done_now = ok + fail
                        if done_now % 500 == 0 or done_now == len(todo):
                            fout.flush()
                            rate = done_now / max(time.time() - t_run, 1e-3)
                            eta = (len(todo) - done_now) / max(rate, 1e-3)
                            print(
                                f"[openasl_nebius] {done_now:,}/{len(todo):,} (ok={ok:,} fail={fail}) "
                                f"| {rate:.1f} clip/s | ETA {eta/60:.1f}m",
                                flush=True,
                            )

    if args.upload and args.output_jsonl.exists():
        hf_tok = _load_hf_token()
        api = HfApi(token=hf_tok or None)
        api.upload_file(
            path_or_fileobj=str(args.output_jsonl),
            path_in_repo="glosses/openasl_nebius_glosses.jsonl",
            repo_id=DATA_REPO,
            repo_type="dataset",
            commit_message=f"Upload OpenASL Nebius <gloss>+<nmm> annotations ({len(done) + ok} rows)",
        )
        print(f"[openasl_nebius] Uploaded -> {DATA_REPO}/glosses/openasl_nebius_glosses.jsonl ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
