"""Nearest-neighbor retrieval floor baseline (zero external dependencies beyond NumPy).

Given an English test sentence, retrieves the closest training sentence by TF-IDF word+char
cosine similarity and plays back its real extracted pose sequence. Any trained ASL Puppet model
must beat this floor on the same test split.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9']+")


def _tokenize_ngrams(text: str) -> Counter[str]:
    low = (text or "").lower().strip()
    words = _WORD_RE.findall(low)
    feats: list[str] = []
    feats.extend(f"w:{w}" for w in words)
    feats.extend(f"b:{a}_{b}" for a, b in zip(words[:-1], words[1:], strict=True))
    # Preserve question/negation punctuation cue explicitly
    if "?" in low:
        feats.append("p:?")
    return Counter(feats)


class RetrievalFloor:
    """Pure-Python/NumPy TF-IDF retrieval baseline over canonical training clips."""

    def __init__(self) -> None:
        self.train_clips: list[dict[str, Any]] = []
        self.idf: dict[str, float] = {}
        self.doc_vecs: list[dict[str, float]] = []

    def fit(self, train_clips: list[dict[str, Any]]) -> RetrievalFloor:
        self.train_clips = list(train_clips)
        n_docs = len(self.train_clips)
        df: Counter[str] = Counter()
        tfs: list[Counter[str]] = []
        for c in self.train_clips:
            tf = _tokenize_ngrams(c.get("english", ""))
            tfs.append(tf)
            df.update(tf.keys())

        self.idf = {tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}
        self.doc_vecs = [self._to_unit_vec(tf) for tf in tfs]
        return self

    def _to_unit_vec(self, tf: Counter[str]) -> dict[str, float]:
        vec = {tok: float(cnt) * self.idf[tok] for tok, cnt in tf.items() if tok in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm <= 1e-12:
            return {}
        return {tok: v / norm for tok, v in vec.items()}

    def retrieve(self, english: str, *, exclude_clip_id: str | None = None) -> tuple[dict[str, Any], float]:
        q_vec = self._to_unit_vec(_tokenize_ngrams(english))
        best_idx = 0
        best_sim = -1.0
        for i, d_vec in enumerate(self.doc_vecs):
            if exclude_clip_id and self.train_clips[i].get("clip_id") == exclude_clip_id:
                continue
            sim = sum(qv * d_vec.get(tok, 0.0) for tok, qv in q_vec.items()) if q_vec else 0.0
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        return self.train_clips[best_idx], float(max(best_sim, 0.0))
