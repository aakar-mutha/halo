"""Generate lexicon-grounded English -> <asl_program> datasets using Nebius Token Factory (DeepSeek-V4.1-Flash).

Produces structured ASL choreography programs grounded to the real 2,731-sign ASL-Citizen lexicon:
  - True ASL topic-comment & time-first grammar (not word-for-word English)
  - Explicit `type="LEX"` grounded to verified ASL-Citizen glosses + `type="FS"` for proper nouns/OOV
  - Spatial loci (`space="left"|"neutral"|"right"`) for pronoun referencing & role-shifting
  - Clause-aligned facial/head non-manual marker spans (`topic:brow-raise`, `yn-q:brow-raise`,
    `wh-q:brow-furrow`, `neg:headshake`)
  - Enforces strict normalized-English deduplication against held-out eval splits.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from asl_puppet.synthesis.sign_composer import SignDirective, NMMSpan, normalize_gloss_key, parse_asl_program

_WS_RE = re.compile(r"\s+")


def normalize_english(text: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9\s\?']", "", (text or "").lower())).strip()

DEFAULT_NEBIUS_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"
NEBIUS_API_URL = "https://api.studio.nebius.com/v1/chat/completions"

_PROGRAM_RE = re.compile(r"<asl_program>.*?</asl_program>", re.DOTALL | re.IGNORECASE)

_SYSTEM_PROMPT = """You are an expert American Sign Language (ASL) linguist and spatial choreographer.
Convert an English sentence into a structured `<asl_program>` using TRUE ASL grammar (time-first, topic-comment, drop English copulas/articles like IS/ARE/THE/A unless emphatic).

Output ONLY valid XML in this exact schema (no prose, no markdown fences):
<asl_program>
  <nmm_span start="0" end="2" type="topic:brow-raise" />
  <sign idx="0" gloss="TOMORROW" type="LEX" space="neutral" dur="1.0" intensity="1.0" />
  <sign idx="1" gloss="HOSPITAL" type="LEX" space="right" dur="1.0" intensity="1.0" />
  <sign idx="2" gloss="DOCTOR" type="LEX" space="right" dur="1.0" intensity="1.0" />
  <sign idx="3" gloss="AAKAR" type="FS" space="left" dur="1.0" intensity="1.0" />
  <sign idx="4" gloss="MEET" type="LEX" space="neutral" dur="1.0" intensity="1.1" />
</asl_program>

Rules:
1. Prefer simple UPPERCASE base ASL glosses from the provided vocabulary whenever possible (e.g., GO, WANT, NOT, HAVE, LIKE, KNOW, HELP, WORK, HOME, FAMILY, DOCTOR, WATER, EAT, BOOK, SCHOOL, TIME, TODAY, TOMORROW, YESTERDAY, WHERE, WHAT, WHO, WHY, HOW, WHEN).
2. Use `type="FS"` ONLY for proper nouns (names, cities, brands, acronyms) or rare words with no standard ASL sign. Write the plain uppercase letters in `gloss` (e.g., `gloss="BOSTON" type="FS"`).
3. Use `space="left"` and `space="right"` to anchor two distinct people/places/options in signing space; otherwise use `space="neutral"`.
4. `<nmm_span start="i" end="j" type="..." />` uses 0-based sign indices `[start, end)` and ONLY these types:
   - `topic:brow-raise` (fronted time/topic clause)
   - `yn-q:brow-raise` (yes/no question)
   - `wh-q:brow-furrow` (who/what/where/when/why/how question — WH-word goes at the END in ASL!)
   - `neg:headshake` (negated clause with NOT/NEVER/NONE/CANNOT)
   Omit `<nmm_span>` if the sentence is a simple neutral statement.
5. Keep 2 to 14 signs per sentence. Never use `<token>` — ALWAYS use `<sign ... />`."""


def load_env_key(env_path: Path | None = None) -> str:
    key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if key:
        return key
    for cand in [env_path, Path(".env"), Path("halo-private/.env")]:
        if cand and cand.exists():
            for line in cand.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("NEBIUS_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("Missing NEBIUS_API_KEY in environment or .env")


def load_lexicon_from_splits_csv(csv_path: Path) -> tuple[set[str], dict[str, str]]:
    """Load canonical ASL-Citizen lexicon from official train.csv."""
    exact: set[str] = set()
    norm_to_exact: dict[str, str] = {}
    with csv_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g = r["Gloss"].strip().upper()
            if not g:
                continue
            exact.add(g)
            nk = normalize_gloss_key(g)
            norm_to_exact.setdefault(nk, g)
    return exact, norm_to_exact


def canonicalize_program_xml(
    raw_xml: str,
    exact_lexicon: set[str],
    norm_to_exact: dict[str, str],
) -> tuple[str | None, dict[str, Any]]:
    """Validate, ground glosses against the real ASL-Citizen lexicon, and format clean `<asl_program>` XML."""
    # Allow fallback if model wrote <token .../> instead of <sign .../>
    cleaned = re.sub(r"<token\s+", "<sign ", raw_xml or "", flags=re.IGNORECASE)
    signs, spans = parse_asl_program(cleaned)
    if len(signs) < 2 or len(signs) > 18:
        return None, {"reason": "bad_sign_count", "n_signs": len(signs)}

    grounded_signs: list[SignDirective] = []
    lex_hits = 0
    fs_explicit = 0
    fs_fallback = 0
    for d in signs:
        if d.kind == "FS":
            alpha = re.sub(r"[^A-Z]", "", d.gloss.upper())
            if not alpha or len(alpha) > 14:
                continue
            grounded_signs.append(SignDirective(gloss=alpha, kind="FS", space=d.space, dur_scale=d.dur_scale, intensity=d.intensity, nmm=d.nmm))
            fs_explicit += 1
            continue

        gu = d.gloss.upper().strip()
        nk = normalize_gloss_key(gu)
        if gu in exact_lexicon:
            resolved = gu
        elif nk in norm_to_exact:
            resolved = norm_to_exact[nk]
        else:
            # Try stripping common English plural/gerund suffixes for clean ASL base gloss grounding
            resolved = None
            for suf in ("ING", "ED", "ES", "S"):
                if len(nk) > len(suf) + 2 and nk.endswith(suf):
                    stem = nk[: -len(suf)]
                    if stem in norm_to_exact:
                        resolved = norm_to_exact[stem]
                        break
        if resolved is not None:
            # Emit clean base gloss (e.g., HOW instead of HOW1) so both Base & fine-tuned LLMs use natural ASL glosses
            clean_gloss = normalize_gloss_key(resolved)
            grounded_signs.append(SignDirective(gloss=clean_gloss, kind="LEX", space=d.space, dur_scale=d.dur_scale, intensity=d.intensity, nmm=d.nmm))
            lex_hits += 1
        else:
            alpha = re.sub(r"[^A-Z]", "", nk)
            if 2 <= len(alpha) <= 10:
                grounded_signs.append(SignDirective(gloss=alpha, kind="FS", space=d.space, dur_scale=1.0, intensity=1.0, nmm=d.nmm))
                fs_fallback += 1

    if len(grounded_signs) < 2:
        return None, {"reason": "too_few_grounded", "lex_hits": lex_hits}

    lex_frac = lex_hits / max(len(grounded_signs), 1)
    # Emit clean canonical XML
    lines = ["<asl_program>"]
    valid_nmm = {"topic:brow-raise", "yn-q:brow-raise", "wh-q:brow-furrow", "neg:headshake"}
    kept_spans = []
    for sp in spans:
        if sp.nmm_type not in valid_nmm:
            continue
        s_i = max(0, min(sp.start_idx, len(grounded_signs) - 1))
        e_i = max(s_i + 1, min(sp.end_idx, len(grounded_signs)))
        # Ensure wh-q / yn-q spans covering through the penultimate sign also cover the final sign
        if sp.nmm_type in ("wh-q:brow-furrow", "yn-q:brow-raise") and e_i == len(grounded_signs) - 1:
            e_i = len(grounded_signs)
        kept_spans.append((s_i, e_i, sp.nmm_type))
        lines.append(f'  <nmm_span start="{s_i}" end="{e_i}" type="{sp.nmm_type}" />')

    for i, d in enumerate(grounded_signs):
        lines.append(
            f'  <sign idx="{i}" gloss="{d.gloss}" type="{d.kind}" space="{d.space}" '
            f'dur="{d.dur_scale:.2f}" intensity="{d.intensity:.2f}" />'
        )
    lines.append("</asl_program>")
    return "\n".join(lines), {
        "n_signs": len(grounded_signs),
        "lex_hits": lex_hits,
        "fs_explicit": fs_explicit,
        "fs_fallback": fs_fallback,
        "lex_frac": round(lex_frac, 3),
        "nmm_spans": kept_spans,
    }


def call_nebius_asl_program(
    english: str,
    *,
    api_key: str,
    model: str = DEFAULT_NEBIUS_MODEL,
    vocab_hint: str = "",
    timeout: int = 30,
) -> str:
    user_msg = f"English: {english.strip()}"
    if vocab_hint:
        user_msg = f"Relevant available ASL lexicon glosses: {vocab_hint}\n\n{user_msg}"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.15,
        "max_tokens": 700,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        NEBIUS_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read().decode("utf-8"))
    return (resp["choices"][0]["message"].get("content") or "").strip()


def _vocab_hint_for_sentence(english: str, norm_to_exact: dict[str, str]) -> str:
    """Pass exact matching ASL-Citizen lexicon glosses for words in the English sentence to maximize grounding."""
    words = re.findall(r"[a-zA-Z]+", (english or "").upper())
    hits: list[str] = []
    seen: set[str] = set()
    for w in words:
        cands = [w]
        for suf in ("ING", "ED", "ES", "S", "LY"):
            if len(w) > len(suf) + 2 and w.endswith(suf):
                cands.append(w[: -len(suf)])
        for c in cands:
            if c in norm_to_exact and c not in seen:
                seen.add(c)
                hits.append(c)
                break
    return ", ".join(hits[:24])


def annotate_sentences_batch(
    items: list[dict[str, Any]],
    *,
    exact_lexicon: set[str],
    norm_to_exact: dict[str, str],
    api_key: str,
    model: str = DEFAULT_NEBIUS_MODEL,
    workers: int = 16,
    min_lex_frac: float = 0.65,
    output_jsonl: Path | None = None,
) -> list[dict[str, Any]]:
    """Concurrently annotate English sentences into verified, lexicon-grounded `<asl_program>` rows."""
    done_ids: set[str] = set()
    results: list[dict[str, Any]] = []
    if output_jsonl and output_jsonl.exists():
        for line in output_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_ids.add(rec["id"])
                results.append(rec)

    todo = [it for it in items if it["id"] not in done_ids]
    if not todo:
        return results

    def _worker(it: dict[str, Any]) -> dict[str, Any] | None:
        vhint = _vocab_hint_for_sentence(it["english"], norm_to_exact)
        for attempt in range(2):
            try:
                raw = call_nebius_asl_program(it["english"], api_key=api_key, model=model, vocab_hint=vhint)
                xml, stats = canonicalize_program_xml(raw, exact_lexicon, norm_to_exact)
                if xml is not None and stats["lex_frac"] >= min_lex_frac:
                    return {
                        "id": it["id"],
                        "english": it["english"],
                        "source": it.get("source", "nebius"),
                        "asl_program": xml,
                        "stats": stats,
                        "model": model,
                    }
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        return None

    t0 = time.time()
    fout = output_jsonl.open("a", encoding="utf-8") if output_jsonl else None
    ok = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for idx, rec in enumerate(ex.map(_worker, todo), 1):
                if rec is not None:
                    results.append(rec)
                    ok += 1
                    if fout:
                        fout.write(json.dumps(rec) + "\n")
                        if ok % 25 == 0:
                            fout.flush()
                if idx % 100 == 0 or idx == len(todo):
                    print(
                        f"[nebius_prog] {idx}/{len(todo)} processed | kept={ok} ({ok/idx:.1%}) | "
                        f"elapsed={time.time()-t0:.1f}s ({idx/max(time.time()-t0,1e-3):.1f} req/s)",
                        flush=True,
                    )
    finally:
        if fout:
            fout.close()
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate lexicon-grounded <asl_program> annotations via Nebius.")
    p.add_argument("--input-jsonl", type=Path, required=True, help="Input JSONL with {id, english} rows.")
    p.add_argument("--splits-csv", type=Path, required=True, help="Official ASL-Citizen train.csv for lexicon.")
    p.add_argument("--exclude-jsonl", nargs="*", default=None, help="Optional eval JSONL(s) to strictly exclude.")
    p.add_argument("--output-jsonl", type=Path, required=True)
    p.add_argument("--model", type=str, default=DEFAULT_NEBIUS_MODEL)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--min-lex-frac", type=float, default=0.65)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    api_key = load_env_key()
    exact_lex, norm_lex = load_lexicon_from_splits_csv(args.splits_csv)

    forbidden: set[str] = set()
    for ex_p in (args.exclude_jsonl or []):
        for line in Path(ex_p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                ns = normalize_english(r.get("english", ""))
                if ns:
                    forbidden.add(ns)

    items: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    for idx, line in enumerate(args.input_jsonl.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        en = (r.get("english") or "").strip()
        ns = normalize_english(en)
        if not ns or ns in forbidden or ns in seen_norm:
            continue
        # Keep crisp conversational/instructional sentences (3..22 words)
        n_words = len(en.split())
        if n_words < 2 or n_words > 24:
            continue
        seen_norm.add(ns)
        items.append({"id": str(r.get("clip_id") or r.get("id") or f"row_{idx}"), "english": en, "source": r.get("source", "how2sign")})
        if args.max_items > 0 and len(items) >= args.max_items:
            break

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[nebius_prog] Starting {len(items)} deduped sentences on {args.model} "
        f"(lexicon={len(exact_lex)} signs, workers={args.workers})",
        flush=True,
    )
    res = annotate_sentences_batch(
        items,
        exact_lexicon=exact_lex,
        norm_to_exact=norm_lex,
        api_key=api_key,
        model=args.model,
        workers=args.workers,
        min_lex_frac=args.min_lex_frac,
        output_jsonl=args.output_jsonl,
    )
    print(f"[nebius_prog] DONE: {len(res)} total verified <asl_program> rows at {args.output_jsonl}", flush=True)


if __name__ == "__main__":
    main()
