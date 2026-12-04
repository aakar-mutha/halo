"""Generate silver English -> ASL Gloss + NMM annotations via Nebius Token Factory.

Uses Nebius Token Factory's OpenAI-compatible API (``NEBIUS_API_KEY`` from environment, never stored
in code) to produce an inspectable linguistic intermediate representation:
    <gloss> ... </gloss>
    <nmm> ... </nmm>
reconciled with measured facial NMM signals (brow_raise, headshake) extracted from the real video.
Disclosed in ``competition/submission.yaml`` under ``finetune.generated_with`` and ``partner_tracks: [nebius]``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"

GLOSS_SYSTEM_PROMPT = (
    "You are an expert American Sign Language (ASL) linguist. Convert English sentences into "
    "concise, canonical ASL Gloss and non-manual marker (NMM) tags.\n"
    "Rules:\n"
    "1. Output strictly valid JSON with two keys: {\"gloss\": \"...\", \"nmm\": \"...\"}.\n"
    "2. Use ASL grammar: uppercase sign glosses only (letters, spaces, hyphens; NO punctuation like semicolons/colons/commas and NO meta-labels like TOPIC: or TIME:), "
    "drop English articles (a/an/the) and copulas (is/are/am), use topic-comment order, put time signs first, place WH-words (WHO/WHAT/WHERE/WHEN/WHY/HOW) at the end.\n"
    "3. Use fingerspelling notation FS-WORD only for proper nouns or specialized words with no standard sign.\n"
    "4. Set \"nmm\" to a comma-separated subset of: neutral, yn-q:brow-raise (ONLY for yes/no questions), "
    "wh-q:brow-furrow (ONLY for wh-questions), neg:headshake (negations), topic:brow-raise (topicalized clauses or if/when conditionals).\n"
    "5. Output ONLY the JSON object, no commentary."
)

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_GLOSS_CLEAN_RE = re.compile(r"[^A-Z0-9\s\-']")


def reconcile_nmm_with_video(llm_nmm: str, *, headshake_score: float, brow_raise_delta: float, text_hint: str) -> str:
    """Combine linguistic NMM tag with measured facial kinematics from the actual extracted pose."""
    tags = {t.strip().lower() for t in (llm_nmm or "").split(",") if t.strip()}
    tags.discard("neutral")

    if "neg" in text_hint or headshake_score >= 0.25:
        tags.add("neg:headshake")
    if "wh-q" in text_hint:
        tags.add("wh-q:brow-furrow")
    elif "yn-q" in text_hint:
        tags.add("yn-q:brow-raise")
    elif brow_raise_delta >= 0.22 and "yn-q:brow-raise" not in tags:
        # In ASL, raised eyebrows on non-questions mark topics or conditionals, not yes/no questions
        tags.add("topic:brow-raise")

    return ", ".join(sorted(tags)) if tags else "neutral"


def parse_gloss_response(raw_text: str) -> tuple[str, str]:
    m = _JSON_OBJ_RE.search(raw_text or "")
    if not m:
        raise ValueError(f"No JSON object found in model output: {raw_text[:120]!r}")
    obj = json.loads(m.group(0))
    raw_gloss = str(obj.get("gloss", "")).strip().upper()
    raw_gloss = re.sub(r"\b(TOPIC|TIME|NMM|GLOSS)\s*:", " ", raw_gloss)
    gloss = re.sub(r"\s+", " ", _GLOSS_CLEAN_RE.sub(" ", raw_gloss)).strip()
    nmm = re.sub(r"\s+", " ", str(obj.get("nmm", "neutral")).strip()).lower()
    if not gloss:
        raise ValueError("Empty gloss returned")
    return gloss, nmm


def call_nebius_chat(
    english: str,
    *,
    api_key: str,
    model: str = DEFAULT_MODEL,
    base_url: str = NEBIUS_BASE_URL,
    timeout: int = 45,
    max_retries: int = 4,
) -> tuple[str, str]:
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 160,
        "messages": [
            {"role": "system", "content": GLOSS_SYSTEM_PROMPT},
            {"role": "user", "content": f"English: {english}"},
        ],
    }
    url = base_url.rstrip("/") + "/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "asl-puppet/1.0",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return parse_gloss_response(content)
        except Exception as exc:
            last_err = exc
            time.sleep(min(2**attempt, 10))
    raise RuntimeError(f"Nebius API failed after {max_retries} attempts: {last_err}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Annotate How2Sign English sentences with ASL Gloss + NMM via Nebius Token Factory.")
    p.add_argument("--parquet", nargs="+", default=None, help="Extracted pose Parquet file(s) or folder(s).")
    p.add_argument("--csv", type=Path, default=None, help="How2Sign realigned CSV to pre-annotate text before pose extraction.")
    p.add_argument("--output-jsonl", type=Path, required=True, help="Resumable output JSONL cache keyed by clip_id.")
    p.add_argument("--reconcile-only", action="store_true", help="Reconcile existing JSONL entries with --parquet video NMM stats (zero API calls).")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--base-url", type=str, default=NEBIUS_BASE_URL)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-clips", type=int, default=None)
    return p.parse_args()


def _load_nebius_key() -> str:
    key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if key:
        return key
    for candidate in (Path(".env"), Path("halo-private/.env"), Path(__file__).resolve().parents[2] / ".env"):
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith("NEBIUS_API_KEY="):
                    return s.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _load_input_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], bool]:
    """Load lightweight clip metadata rows from --parquet or --csv."""
    if bool(args.parquet) == bool(args.csv):
        raise SystemExit("Pass exactly one of --parquet or --csv.")

    if args.csv is not None:
        from asl_puppet.data.extract_poses import infer_linguistic_nmm_hint, load_how2sign_metadata

        meta = load_how2sign_metadata(args.csv)
        rows = [
            {
                "clip_id": cid,
                "english": m.get("english", ""),
                "nmm_text_hint": infer_linguistic_nmm_hint(m.get("english", "")),
                "headshake_score": 0.0,
                "brow_raise_delta_p95": 0.0,
            }
            for cid, m in sorted(meta.items())
        ]
        return rows, False

    import glob
    import pyarrow.parquet as pq

    files: list[Path] = []
    for p in args.parquet:
        ms = sorted(glob.glob(p))
        for m in ms or [p]:
            mp = Path(m)
            files.extend(sorted(mp.glob("*.parquet")) if mp.is_dir() else [mp])

    rows = []
    cols = ["clip_id", "english", "nmm_text_hint", "headshake_score", "brow_raise_delta_p95"]
    for fp in files:
        tbl = pq.read_table(fp, columns=cols)
        rows.extend(tbl.to_pylist())
    return rows, True


def main() -> None:
    args = parse_args()
    rows, has_video_stats = _load_input_rows(args)
    if args.max_clips:
        rows = rows[: args.max_clips]

    if args.reconcile_only:
        if not has_video_stats:
            raise SystemExit("--reconcile-only requires --parquet.")
        if not args.output_jsonl.exists():
            raise SystemExit(f"Cache file not found: {args.output_jsonl}")
        by_id = {r["clip_id"]: r for r in rows}
        updated: list[str] = []
        n_reconciled = 0
        for line in args.output_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            r = by_id.get(rec["clip_id"])
            if r is not None:
                base_llm_nmm = rec.get("llm_nmm", rec.get("nmm", "neutral"))
                rec["llm_nmm"] = base_llm_nmm
                rec["nmm"] = reconcile_nmm_with_video(
                    base_llm_nmm,
                    headshake_score=float(r.get("headshake_score", 0.0)),
                    brow_raise_delta=float(r.get("brow_raise_delta_p95", 0.0)),
                    text_hint=str(r.get("nmm_text_hint", "neutral")),
                )
                rec["video_reconciled"] = True
                n_reconciled += 1
            updated.append(json.dumps(rec))
        args.output_jsonl.write_text("\n".join(updated) + "\n", encoding="utf-8")
        print(f"Reconciled {n_reconciled}/{len(updated)} cached entries with video NMM stats.", flush=True)
        return

    api_key = _load_nebius_key()
    if not api_key:
        raise SystemExit("Set NEBIUS_API_KEY in your environment or .env before running this script.")

    done: set[str] = set()
    if args.output_jsonl.exists():
        for line in args.output_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["clip_id"])

    todo = [r for r in rows if r["clip_id"] not in done and (r.get("english") or "").strip()]
    print(f"Annotating {len(todo)} clips via Nebius ({args.model}); {len(done)} already cached.", flush=True)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    def _job(r: dict[str, Any]) -> dict[str, Any]:
        gloss, llm_nmm = call_nebius_chat(r["english"], api_key=api_key, model=args.model, base_url=args.base_url)
        final_nmm = reconcile_nmm_with_video(
            llm_nmm,
            headshake_score=float(r.get("headshake_score", 0.0)),
            brow_raise_delta=float(r.get("brow_raise_delta_p95", 0.0)),
            text_hint=str(r.get("nmm_text_hint", "neutral")),
        )
        return {
            "clip_id": r["clip_id"],
            "english": r["english"],
            "gloss": gloss,
            "llm_nmm": llm_nmm,
            "nmm": final_nmm,
            "video_reconciled": has_video_stats,
            "model": f"nebius: {args.model}",
        }

    ok = fail = 0
    with args.output_jsonl.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for idx, fut in enumerate(concurrent.futures.as_completed([pool.submit(_job, r) for r in todo]), start=1):
                try:
                    rec = fut.result()
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    ok += 1
                except Exception as exc:
                    fail += 1
                    print(f"[warn] annotation failed: {exc}", flush=True)
                if idx % 50 == 0 or idx == len(todo):
                    print(f"Progress {idx}/{len(todo)} (ok={ok}, fail={fail})", flush=True)


if __name__ == "__main__":
    main()
