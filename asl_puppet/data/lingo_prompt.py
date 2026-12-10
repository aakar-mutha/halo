"""Shared prompt, target formatting, and XML parsing for Two-Stage ASL Lingo (Model 1 -> Model 2).

Single source of truth imported identically by:
  - Model 1 SFT dataset builder (`iamaakar/asl-lingo-sft-v1`)
  - Model 1 Offline GRPO rollout generator & scorer (`iamaakar/asl-lingo-grpo-v1`)
  - Reproducible 3-seed competition evaluator (`asl_puppet/eval/eval_two_stage.py`)
  - Public HF Space interactive 60 FPS ASL Puppet demo
"""

from __future__ import annotations

import re
from typing import Any

VALID_NMMS = (
    "neutral",
    "yn-q:brow-raise",
    "wh-q:brow-furrow",
    "neg:headshake",
    "topic:brow-raise",
)

ASL_LINGO_SYSTEM_PROMPT = (
    "You are an expert American Sign Language (ASL) linguistic translator.\n"
    "Given an English sentence or concept, output its concise ASL gloss sequence and non-manual marker (NMM) tag "
    "in the exact XML format:\n"
    "<gloss>SPACE SEPARATED UPPERCASE ASL GLOSSES</gloss>\n"
    "<nmm>neutral | yn-q:brow-raise | wh-q:brow-furrow | neg:headshake | topic:brow-raise</nmm>\n"
    "Rules:\n"
    "- Output ONLY the <gloss>...</gloss> and <nmm>...</nmm> blocks with no extra commentary or markdown fences.\n"
    "- Use authentic ASL grammar: topic-comment order, time-first, WH-word at the end, and drop English copulas/articles "
    "(A, AN, THE, IS, ARE, AM, WAS, WERE, TO) unless semantically essential.\n"
    "- Preserve polarity and negation faithfully (never drop NOT/NEVER/CANNOT/NO) and choose the matching NMM tag."
)

_GLOSS_RE = re.compile(r"<gloss>\s*(.*?)\s*</gloss>", re.IGNORECASE | re.DOTALL)
_NMM_RE = re.compile(r"<nmm>\s*(.*?)\s*</nmm>", re.IGNORECASE | re.DOTALL)
_WS_RE = re.compile(r"\s+")


def normalize_nmm_tag(raw: str) -> str:
    t = (raw or "").strip().lower()
    if "yn-q" in t or "yes" in t:
        return "yn-q:brow-raise"
    if "wh-q" in t or "furrow" in t:
        return "wh-q:brow-furrow"
    if "neg" in t or "headshake" in t:
        return "neg:headshake"
    if "topic" in t or "brow-raise" in t:
        return "topic:brow-raise"
    return "neutral"


def normalize_gloss_string(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9\s\-']", " ", (raw or "").strip())
    return _WS_RE.sub(" ", s).strip().upper()


def build_fluent_messages(english: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ASL_LINGO_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Translate this English sentence into ASL gloss and NMM tags:\n{english.strip()}",
        },
    ]


def build_isolated_messages(concept: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ASL_LINGO_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Translate this single concept into an isolated ASL sign gloss and NMM tag:\n{concept.strip()}",
        },
    ]


def format_lingo_target(gloss: str, nmm: str = "neutral") -> str:
    g = normalize_gloss_string(gloss)
    nm = normalize_nmm_tag(nmm)
    return f"<gloss>{g}</gloss>\n<nmm>{nm}</nmm>"


def parse_lingo_response(text: str) -> dict[str, Any]:
    """Parse Model 1 output into structured `{gloss, nmm, valid_xml, clean_format}`."""
    raw = (text or "").strip()
    mg = _GLOSS_RE.search(raw)
    mn = _NMM_RE.search(raw)
    valid_xml = bool(mg and mn and mg.group(1).strip())
    gloss = normalize_gloss_string(mg.group(1)) if mg else ""
    raw_nmm = mn.group(1).strip().lower() if mn else ""
    exact_nmm_valid = raw_nmm in VALID_NMMS
    nmm = normalize_nmm_tag(raw_nmm) if mn else "neutral"

    # Check whether output contains only the two XML blocks (no chatty prose or markdown fences)
    remainder = _NMM_RE.sub("", _GLOSS_RE.sub("", raw)).strip()
    clean_format = valid_xml and exact_nmm_valid and (len(remainder) == 0) and ("```" not in raw)

    # Graceful fallback for base-model scoring ONLY when extracting gloss to render through Model 2
    fallback_gloss = gloss
    if not fallback_gloss:
        # Take first non-empty line, strip markdown/tags, cap at 20 tokens
        first_ln = next((ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("```")), "")
        fallback_gloss = " ".join(normalize_gloss_string(re.sub(r"<[^>]+>", " ", first_ln)).split()[:20])

    return {
        "gloss": gloss,
        "render_gloss": fallback_gloss,
        "nmm": nmm,
        "raw_nmm": raw_nmm,
        "valid_xml": valid_xml,
        "exact_nmm_valid": exact_nmm_valid,
        "clean_format": clean_format,
    }
