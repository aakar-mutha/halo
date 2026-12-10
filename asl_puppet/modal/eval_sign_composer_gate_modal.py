"""Cheap 2-minute Modal L4 decision gate for Neuro-Symbolic SignComposer (Option 1 / Model 2a).

Tests whether compiling ASL lingo (`<gloss>` + `<nmm>` or `<asl_program>`) through `SignComposerEngine`
using strictly TRAIN-ONLY RTMPose human sign prototypes scores strongly on the exact same disjoint
`Matcher v4 eval_judge` & `Matcher v4 rl_reward` used in `eval_intelligibility_v3.py` — and compares:
  1. Real human reference ceiling (exact same held-out clips)
  2. Naive English word-lookup -> SignComposer (zero-LLM baseline)
  3. Nebius `<gloss> + <nmm>` -> SignComposer (raw vs. active-cropped fluent cadence)
  4. Nebius `<asl_program>` -> SignComposer (raw vs. active-cropped fluent cadence)

Usage:
    modal run asl_puppet/modal/eval_sign_composer_gate_modal.py
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-sign-composer-gate"
DATA_REPO = "iamaakar/asl"
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("asl-puppet-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

gate_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "scipy",
        "pyarrow",
        "transformers",
        "huggingface_hub",
    )
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "by", "for", "with", "as", "it", "its",
    "this", "that", "these", "those", "so", "or", "and", "but", "if", "then",
    "than", "just", "really", "very", "um", "uh", "im", "youre", "theyre",
    "going", "gonna", "actually", "basically", "kind", "sort", "well",
}
_WORD_RE = re.compile(r"[a-zA-Z]+")


def _score_prototype_quality(xy: Any) -> tuple[bool, float]:
    """Return `(is_usable, quality_score)` (higher = cleaner hands, tighter wrist attachment, clearer stroke)."""
    import numpy as np
    from asl_puppet.data.pose_schema import IDX_LSHOULDER, IDX_LWRIST, IDX_RSHOULDER, IDX_RWRIST, SLICE_LHAND, SLICE_RHAND

    t_len = len(xy)
    if t_len < 6 or not np.isfinite(xy).all():
        return False, -1e9
    sh_w = np.linalg.norm(xy[:, IDX_LSHOULDER] - xy[:, IDX_RSHOULDER], axis=-1)
    med_sw = float(np.median(sh_w))
    if not (0.55 <= med_sw <= 1.45):
        return False, -1e9

    # Check active-hand finger segment sanity & wrist attachment
    lw_y = xy[:, IDX_LWRIST, 1]
    rw_y = xy[:, IDX_RWRIST, 1]
    # Dominant hand is whichever wrist reaches higher (smaller y)
    dom_is_r = float(rw_y.min()) <= float(lw_y.min())
    dom_sl = SLICE_RHAND if dom_is_r else SLICE_LHAND
    dom_w = IDX_RWRIST if dom_is_r else IDX_LWRIST

    dh = xy[:, dom_sl]
    d_palm = np.linalg.norm(dh[:, 9] - dh[:, 0], axis=-1)
    d_gap = np.linalg.norm(dh[:, 0] - xy[:, dom_w], axis=-1)
    d_fmax = np.zeros((t_len,), dtype=np.float32)
    for b in (1, 5, 9, 13, 17):
        for k in range(3):
            d_fmax = np.maximum(d_fmax, np.linalg.norm(dh[:, b + k + 1] - dh[:, b + k], axis=-1))

    # Reject clips whose dominant hand explodes or collapses
    p90_fmax = float(np.percentile(d_fmax, 90))
    p90_gap = float(np.percentile(d_gap, 90))
    med_palm = float(np.median(d_palm))
    if p90_fmax > 0.19 or p90_gap > 0.22 or not (0.12 <= med_palm <= 0.42):
        return False, -1e9

    # Also check off-hand cleanliness as a soft bonus (retargeting repairs off-hand glitches, but clean is even better)
    off_sl = SLICE_LHAND if dom_is_r else SLICE_RHAND
    oh = xy[:, off_sl]
    o_fmax = 0.0
    for b in (1, 5, 9, 13, 17):
        for k in range(3):
            o_fmax = max(o_fmax, float(np.percentile(np.linalg.norm(oh[:, b + k + 1] - oh[:, b + k], axis=-1), 90)))

    # Motion clarity: prefer clips where the hand actually moves crisply in signing space
    dom_span = float(np.linalg.norm(xy[:, dom_w].max(0) - xy[:, dom_w].min(0)))
    score = (
        -6.0 * p90_fmax
        - 4.0 * p90_gap
        - 2.0 * min(o_fmax, 0.5)
        - 2.0 * abs(med_palm - 0.26)
        - 1.0 * float(np.std(sh_w))
        + 0.4 * min(dom_span, 1.0)
    )
    return True, float(score)


def _crisp_stroke_pace(xy: Any, speed_scale: float = 0.52) -> Any:
    """Trim ONLY dead resting lap frames at start/end and pace crisply without blurring peak sign targets."""
    import numpy as np
    from asl_puppet.data.pose_schema import IDX_LWRIST, IDX_RWRIST
    from asl_puppet.synthesis.sign_composer import _time_warp_clip

    t_len = len(xy)
    if t_len < 6:
        return xy.astype(np.float32)

    lw = xy[:, IDX_LWRIST]
    rw = xy[:, IDX_RWRIST]
    min_y = np.minimum(lw[:, 1], rw[:, 1])
    vel = np.zeros((t_len,), dtype=np.float32)
    vel[1:] = np.maximum(
        np.linalg.norm(np.diff(lw, axis=0), axis=-1),
        np.linalg.norm(np.diff(rw, axis=0), axis=-1),
    )

    # Keep all frames where either wrist is raised into signing space (< 0.82) or moving briskly
    active = (min_y < 0.82) | (vel > 0.03)
    idxs = np.where(active)[0]
    if len(idxs) >= 5:
        s = max(0, int(idxs[0]))
        e = min(t_len, int(idxs[-1]) + 1)
        core = xy[s:e]
    else:
        core = xy

    t_new = int(np.clip(round(len(core) * speed_scale), 7, 15))
    scale = float(t_new) / float(max(len(core), 1))
    return _time_warp_clip(core, scale).astype(np.float32)


def _gentle_pace_clip(xy: Any, speed_scale: float = 0.42) -> Any:
    """Uniformly speed-up isolated dictionary clips to natural continuous ASL cadence without clipping handshape holds."""
    import numpy as np
    from asl_puppet.synthesis.sign_composer import _time_warp_clip

    t_len = len(xy)
    if t_len < 6:
        return xy.astype(np.float32)
    # Trim at most 10% of leading/trailing dead rest frames
    trim = max(0, int(round(0.08 * t_len)))
    core = xy[trim : max(trim + 5, t_len - trim)]
    paced = _time_warp_clip(core, speed_scale)
    if len(paced) < 6:
        paced = _time_warp_clip(core, 6.0 / max(len(core), 1))
    return paced.astype(np.float32)


def _active_crop_and_pace(xy: Any, target_frames: int = 11) -> Any:
    """Trim dead lap-resting lead-in/lead-out frames from isolated dictionary clips and pace to fluent cadence."""
    import numpy as np
    from asl_puppet.data.pose_schema import IDX_LWRIST, IDX_RWRIST
    from asl_puppet.synthesis.sign_composer import _time_warp_clip

    t_len = len(xy)
    if t_len < 6:
        return xy.astype(np.float32)

    lw = xy[:, IDX_LWRIST]
    rw = xy[:, IDX_RWRIST]
    min_y = np.minimum(lw[:, 1], rw[:, 1])  # smaller y = higher (raised into signing space)
    vel = np.zeros((t_len,), dtype=np.float32)
    vel[1:] = np.maximum(
        np.linalg.norm(np.diff(lw, axis=0), axis=-1),
        np.linalg.norm(np.diff(rw, axis=0), axis=-1),
    )

    # Active frame = either wrist raised above resting threshold OR moving cleanly
    active = (min_y < 0.78) | (vel > 0.035)
    idxs = np.where(active)[0]
    if len(idxs) >= 4:
        s = max(0, int(idxs[0]) - 1)
        e = min(t_len, int(idxs[-1]) + 2)
        cropped = xy[s:e]
    else:
        # Fallback: trim 15% from each side
        pad = max(1, int(round(0.15 * t_len)))
        cropped = xy[pad : max(pad + 4, t_len - pad)]

    # Gentle fluent cadence warp: keep natural length variance, centered around ~target_frames (8..15 frames)
    scale = float(np.clip(target_frames / max(len(cropped), 1), 0.35, 0.85))
    paced = _time_warp_clip(cropped, scale)
    if len(paced) > 16:
        paced = _time_warp_clip(paced, 16.0 / len(paced))
    return paced.astype(np.float32)


def _naive_english_to_directives(english: str) -> list[Any]:
    from asl_puppet.synthesis.sign_composer import SignDirective

    words = [w.upper() for w in _WORD_RE.findall(english or "") if w.lower() not in _STOPWORDS]
    if not words:
        words = [w.upper() for w in _WORD_RE.findall(english or "")]
    words = words[:16]
    return [SignDirective(gloss=w, kind="LEX") for w in words]


def _gloss_line_to_directives(gloss: str, nmm: str) -> tuple[list[Any], list[Any]]:
    from asl_puppet.synthesis.sign_composer import NMMSpan, SignDirective

    toks = [t.strip().upper() for t in re.split(r"[\s,;/]+", gloss or "") if t.strip()]
    dirs = []
    for t in toks[:18]:
        if t.startswith("FS-") or t.startswith("FS:"):
            w = re.sub(r"[^A-Z]", "", t[3:])
            if w:
                dirs.append(SignDirective(gloss=w, kind="FS"))
        else:
            w = re.sub(r"[^A-Z0-9\-]", "", t)
            if w:
                dirs.append(SignDirective(gloss=w, kind="LEX"))
    spans = []
    nmm_clean = (nmm or "").strip().lower()
    if dirs and nmm_clean and nmm_clean != "neutral":
        for tag in [x.strip() for x in nmm_clean.split(",") if x.strip() and x.strip() != "neutral"]:
            spans.append(NMMSpan(start_idx=0, end_idx=len(dirs), nmm_type=tag))
    return dirs, spans


@app.function(
    image=gate_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=900,
    volumes={"/vol": data_vol},
    secrets=[hf_secret],
)
def run_sign_composer_gate(seed: int = 42, n_eval: int = 128) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import snapshot_download

    from asl_puppet.eval.eval_intelligibility import trajectory_permutation_audit
    from asl_puppet.eval.eval_intelligibility_v3 import (
        MATCHER_V4_H2S_EVAL_HUMAN_R1,
        MATCHER_V4_H2S_RL_HUMAN_R1,
        MATCHER_V4_OA_UNSEEN_EVAL_HUMAN_R1,
        MATCHER_V4_OA_UNSEEN_RL_HUMAN_R1,
        _load_mogloss_or_parquet_dir,
    )
    from asl_puppet.eval.motion_text_matcher import (
        eval_penalized_length_matched_retrieval,
        load_matcher_checkpoint,
    )
    from asl_puppet.synthesis.sign_composer import SignComposerEngine, normalize_gloss_key, parse_asl_program
    from asl_puppet.tokenizer.train_fsq import _xy_to_viewer_entry, load_parquet_clips

    t0 = time.time()
    data_vol.reload()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None

    # 1. Download held-out How2Sign test_v2, Nebius glosses/programs, fingerspelling prototypes
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/test_v2/*.parquet",
                "glosses/how2sign_test_v2_nebius.jsonl",
                "eval/heldout_test_programs.jsonl",
                "fingerspelling/letter_prototypes.json",
                "eval/matcher_v4_eval_judge/*",
                "eval/matcher_v4_eval_judge/text_tokenizer/*",
                "eval/matcher_v4_rl_reward/*",
                "eval/matcher_v4_rl_reward/text_tokenizer/*",
            ],
            token=tok,
        )
    )
    print(f"[gate] Snapshot ready in {time.time() - t0:.1f}s", flush=True)

    # 2. Load Matcher v4 eval_judge & rl_reward (exact same checkpoints as eval_intelligibility_v3!)
    m_eval_dir = Path("/vol/eval/matcher_v4_eval_judge")
    if not (m_eval_dir / "matcher_v2.pt").exists():
        m_eval_dir = snap / "eval" / "matcher_v4_eval_judge"
    m_rl_dir = Path("/vol/eval/matcher_v4_rl_reward")
    if not (m_rl_dir / "matcher_v2.pt").exists():
        m_rl_dir = snap / "eval" / "matcher_v4_rl_reward"

    matcher_judge, judge_tok, _ = load_matcher_checkpoint(m_eval_dir, device=device)
    matcher_rl, rl_tok, _ = load_matcher_checkpoint(m_rl_dir, device=device)
    print(f"[gate] Loaded Matcher v4 eval_judge + rl_reward on {device}", flush=True)

    # 3. Build STRICTLY TRAIN-ONLY, ANATOMICALLY VERIFIED RTMPose sign_bank from /vol/mogloss/*/train
    t_bank = time.time()
    best_by_gloss: dict[str, list[tuple[float, np.ndarray]]] = defaultdict(list)

    def _ingest_train_bank(split_dir: Path, keep_top_k: int = 2, source_bonus: float = 0.0) -> tuple[int, int]:
        if not split_dir.exists():
            return 0, 0
        kept = rejected = 0
        for fp in sorted(split_dir.glob("*.parquet")):
            tbl = pq.read_table(fp, columns=["gloss", "xy_f16", "xy_shape"])
            for r in tbl.to_pylist():
                g = normalize_gloss_key(str(r.get("gloss") or ""))
                if not g:
                    continue
                sh = tuple(r["xy_shape"])
                if not (6 <= sh[0] <= 75):
                    continue
                xy = np.frombuffer(r["xy_f16"], dtype=np.float16).reshape(sh).astype(np.float32)
                ok, qscore = _score_prototype_quality(xy)
                if not ok:
                    rejected += 1
                    continue
                qscore += source_bonus
                bucket = best_by_gloss[g]
                if len(bucket) < keep_top_k:
                    bucket.append((qscore, xy))
                    bucket.sort(key=lambda z: -z[0])
                    kept += 1
                elif qscore > bucket[-1][0]:
                    bucket[-1] = (qscore, xy)
                    bucket.sort(key=lambda z: -z[0])
        return kept, rejected

    n_cit, r_cit = _ingest_train_bank(Path("/vol/mogloss/asl_citizen/train"), keep_top_k=2, source_bonus=0.25)
    n_wlasl, r_wlasl = _ingest_train_bank(Path("/vol/mogloss/wlasl2000_annotation_cut/train"), keep_top_k=2, source_bonus=0.0)
    n_sb, r_sb = _ingest_train_bank(Path("/vol/mogloss/asl_signbank/train"), keep_top_k=1, source_bonus=-0.10)

    # Pick ONE ultra-clean frontal How2Sign/ASL-Citizen frame as the single-identity puppet template
    h2s_all_preview = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    best_tpl = None
    for c in best_by_gloss.get("HELLO", []) + best_by_gloss.get("THANKYOU", []) + best_by_gloss.get("GOOD", []):
        best_tpl = np.median(c[1], axis=0).astype(np.float32)
        break

    sign_bank_clean = {g: [xy for _, xy in items] for g, items in best_by_gloss.items() if items}
    sign_bank_crisp = {g: [_crisp_stroke_pace(xy, speed_scale=0.52) for _, xy in items] for g, items in best_by_gloss.items() if items}
    fs_proto = json.loads((snap / "fingerspelling" / "letter_prototypes.json").read_text(encoding="utf-8"))["prototypes"]

    composer_raw = SignComposerEngine(
        sign_bank=sign_bank_clean, letter_prototypes=fs_proto, fps=15.0, template_frame=best_tpl, retarget_single_identity=True
    )
    composer_crisp = SignComposerEngine(
        sign_bank=sign_bank_crisp, letter_prototypes=fs_proto, fps=15.0, template_frame=best_tpl, retarget_single_identity=True
    )
    composer_fluent = composer_crisp
    composer_paced = composer_crisp
    print(
        f"[gate] Built CLEAN single-identity sign_bank: {len(sign_bank_clean):,} unique glosses "
        f"(cit={n_cit}/rej={r_cit}, wlasl={n_wlasl}/rej={r_wlasl}, sb={n_sb}/rej={r_sb}) in {time.time() - t_bank:.1f}s",
        flush=True,
    )

    # 4. Load EXACT SAME How2Sign test_v2 (128) & OpenASL test_unseen (128) slices as eval_intelligibility_v3
    rng = random.Random(seed)
    h2s_all = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    h2s_all = [c for c in h2s_all if (c.get("english") or "").strip() and 9 <= len(c["xy"]) <= 240]
    h2s_all.sort(key=lambda c: c["clip_id"])
    h2s_by_id = {c["clip_id"]: c for c in h2s_all}
    h2s_shuf = list(h2s_all)
    rng.shuffle(h2s_shuf)
    h2s_128 = h2s_shuf[:n_eval]

    oa_all = _load_mogloss_or_parquet_dir(Path("/vol/mogloss/openasl/test_unseen"))
    oa_all = [c for c in oa_all if c["english"] and 9 <= len(c["xy"]) <= 240]
    oa_all.sort(key=lambda c: c["clip_id"])
    rng.shuffle(oa_all)
    oa_128 = oa_all[:n_eval]

    # Load Nebius test glosses & held-out <asl_program>s
    nebius_gloss_map: dict[str, dict[str, Any]] = {}
    for ln in (snap / "glosses" / "how2sign_test_v2_nebius.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            nebius_gloss_map[str(rec["clip_id"])] = rec

    heldout_prog_clips: list[tuple[dict[str, Any], str]] = []
    for ln in (snap / "eval" / "heldout_test_programs.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            cid = str(rec.get("id") or "")
            if cid in h2s_by_id and (rec.get("asl_program") or "").strip():
                heldout_prog_clips.append((h2s_by_id[cid], str(rec["asl_program"])))
    heldout_prog_128 = heldout_prog_clips[:128]
    print(
        f"[gate] Loaded eval sets: h2s_128={len(h2s_128)}, oa_128={len(oa_128)}, "
        f"heldout_prog_matched={len(heldout_prog_clips)} (using {len(heldout_prog_128)})",
        flush=True,
    )

    def _eval_condition(
        name: str,
        clips: list[dict[str, Any]],
        xys: list[np.ndarray | None],
        *,
        human_eval_r1: float,
        human_rl_r1: float,
        lex_hits: int = 0,
        fs_hits: int = 0,
        compile_ms_list: list[float] | None = None,
    ) -> dict[str, Any]:
        texts = [c["english"] for c in clips]
        m_j = eval_penalized_length_matched_retrieval(
            matcher_judge, judge_tok, texts, xys, human_val_r1=human_eval_r1, batch_size=32, seed=seed
        )
        m_r = eval_penalized_length_matched_retrieval(
            matcher_rl, rl_tok, texts, xys, human_val_r1=human_rl_r1, batch_size=32, seed=seed
        )
        valid_p = [x for x in xys if x is not None and len(x) >= 3]
        valid_r = [c["xy"] for c, x in zip(clips, xys, strict=True) if x is not None and len(x) >= 3]
        perm = trajectory_permutation_audit(valid_p, valid_r, n_samples=min(100, len(valid_p)))
        tot_s = lex_hits + fs_hits
        out = {
            "n": len(clips),
            "mean_frames": round(float(np.mean([len(x) for x in valid_p])), 1) if valid_p else 0.0,
            "lexicon_hit_rate": round(lex_hits / max(tot_s, 1), 4) if tot_s else None,
            "mean_compile_ms": round(float(np.mean(compile_ms_list)), 2) if compile_ms_list else None,
            "eval_judge": {k: v for k, v in m_j.items() if k != "per_item_pen_hits"},
            "rl_reward": {k: v for k, v in m_r.items() if k != "per_item_pen_hits"},
            "perm_vel_r1": perm.get("vel_r1"),
            "perm_centered_r1": perm.get("centered_r1"),
        }
        print(
            f"[RESULT] {name:28s} | Judge raw_r1={m_j['raw_len_matched_r1']:.4f} pen_r1={m_j['penalized_len_matched_r1']:.4f} "
            f"dur={m_j['mean_duration_ratio']:.2f}x sim={m_j['mean_sim']:.3f} | "
            f"RL pen_r1={m_r['penalized_len_matched_r1']:.4f} | lex={out['lexicon_hit_rate']}",
            flush=True,
        )
        return out

    def _compile_list(composer: SignComposerEngine, specs: list[tuple[list[Any], list[Any]]]) -> tuple[list[np.ndarray], int, int, list[float]]:
        np_rng = np.random.default_rng(seed)
        xys: list[np.ndarray] = []
        lh = fh = 0
        ms_list: list[float] = []
        for dirs, spans in specs:
            tc = time.perf_counter()
            # smooth_final=False -> preserves crisp peak sign poses & handshapes with zero One-Euro averaging!
            comp = composer.compose(dirs, spans, rng=np_rng, smooth_final=False)
            ms_list.append((time.perf_counter() - tc) * 1000.0)
            xys.append(comp["xy"])
            lh += int(comp["lexicon_hits"])
            fh += int(comp["fingerspelled"])
        return xys, lh, fh, ms_list

    results: dict[str, Any] = {
        "schema": "asl_puppet.sign_composer_gate.v2_single_identity",
        "seed": seed,
        "sign_bank_glosses": len(sign_bank_clean),
        "how2sign_test_v2_128": {},
        "how2sign_heldout_programs_128": {},
        "openasl_test_unseen_128": {},
    }

    # --- A. Exact eval_intelligibility_v3 How2Sign test_v2 (128) ---
    results["how2sign_test_v2_128"]["human_real"] = _eval_condition(
        "h2s128:human_real", h2s_128, [c["xy"] for c in h2s_128],
        human_eval_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, human_rl_r1=MATCHER_V4_H2S_RL_HUMAN_R1,
    )
    naive_h2s_specs = [(_naive_english_to_directives(c["english"]), []) for c in h2s_128]
    for tag, comp_eng in (("naive_lookup_raw", composer_raw), ("naive_lookup_fluent", composer_fluent)):
        xys, lh, fh, ms = _compile_list(comp_eng, naive_h2s_specs)
        results["how2sign_test_v2_128"][tag] = _eval_condition(
            f"h2s128:{tag}", h2s_128, xys,
            human_eval_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, human_rl_r1=MATCHER_V4_H2S_RL_HUMAN_R1,
            lex_hits=lh, fs_hits=fh, compile_ms_list=ms,
        )

    gloss_h2s_specs = []
    for c in h2s_128:
        grec = nebius_gloss_map.get(c["clip_id"])
        if grec:
            gloss_h2s_specs.append(_gloss_line_to_directives(grec.get("gloss", ""), grec.get("nmm", "neutral")))
        else:
            gloss_h2s_specs.append((_naive_english_to_directives(c["english"]), []))
    for tag, comp_eng in (
        ("nebius_gloss_raw", composer_raw),
        ("nebius_gloss_fluent", composer_fluent),
        ("nebius_gloss_paced", composer_paced),
    ):
        xys, lh, fh, ms = _compile_list(comp_eng, gloss_h2s_specs)
        results["how2sign_test_v2_128"][tag] = _eval_condition(
            f"h2s128:{tag}", h2s_128, xys,
            human_eval_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, human_rl_r1=MATCHER_V4_H2S_RL_HUMAN_R1,
            lex_hits=lh, fs_hits=fh, compile_ms_list=ms,
        )

    # --- B. Held-out Nebius <asl_program> subset (128 paired How2Sign test_v2 clips) ---
    prog_clips = [c for c, _ in heldout_prog_128]
    prog_specs = [parse_asl_program(pxml) for _, pxml in heldout_prog_128]
    prog_naive_specs = [(_naive_english_to_directives(c["english"]), []) for c in prog_clips]

    results["how2sign_heldout_programs_128"]["human_real"] = _eval_condition(
        "prog128:human_real", prog_clips, [c["xy"] for c in prog_clips],
        human_eval_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, human_rl_r1=MATCHER_V4_H2S_RL_HUMAN_R1,
    )
    xys_pn, lh, fh, ms = _compile_list(composer_fluent, prog_naive_specs)
    results["how2sign_heldout_programs_128"]["naive_lookup_fluent"] = _eval_condition(
        "prog128:naive_lookup_fluent", prog_clips, xys_pn,
        human_eval_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, human_rl_r1=MATCHER_V4_H2S_RL_HUMAN_R1,
        lex_hits=lh, fs_hits=fh, compile_ms_list=ms,
    )
    prog_fluent_xys: list[np.ndarray] = []
    for tag, comp_eng in (
        ("nebius_program_raw", composer_raw),
        ("nebius_program_fluent", composer_fluent),
        ("nebius_program_paced", composer_paced),
    ):
        xys, lh, fh, ms = _compile_list(comp_eng, prog_specs)
        if tag == "nebius_program_paced":
            prog_fluent_xys = xys
        results["how2sign_heldout_programs_128"][tag] = _eval_condition(
            f"prog128:{tag}", prog_clips, xys,
            human_eval_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, human_rl_r1=MATCHER_V4_H2S_RL_HUMAN_R1,
            lex_hits=lh, fs_hits=fh, compile_ms_list=ms,
        )

    # --- C. OpenASL test_unseen (128) ---
    results["openasl_test_unseen_128"]["human_real"] = _eval_condition(
        "oa128:human_real", oa_128, [c["xy"] for c in oa_128],
        human_eval_r1=MATCHER_V4_OA_UNSEEN_EVAL_HUMAN_R1, human_rl_r1=MATCHER_V4_OA_UNSEEN_RL_HUMAN_R1,
    )
    naive_oa_specs = [(_naive_english_to_directives(c["english"]), []) for c in oa_128]
    for tag, comp_eng in (
        ("naive_lookup_raw", composer_raw),
        ("naive_lookup_fluent", composer_fluent),
        ("naive_lookup_paced", composer_paced),
    ):
        xys, lh, fh, ms = _compile_list(comp_eng, naive_oa_specs)
        results["openasl_test_unseen_128"][tag] = _eval_condition(
            f"oa128:{tag}", oa_128, xys,
            human_eval_r1=MATCHER_V4_OA_UNSEEN_EVAL_HUMAN_R1, human_rl_r1=MATCHER_V4_OA_UNSEEN_RL_HUMAN_R1,
            lex_hits=lh, fs_hits=fh, compile_ms_list=ms,
        )

    # Save 20 viewer entries for visual inspection in asl_puppet/viewer/index.html
    viewer_pred = [
        _xy_to_viewer_entry(c, xy, source="sign_composer_paced", extra_gloss=" | ".join(d.gloss for d in sp[0]))
        for c, sp, xy in zip(prog_clips[:20], prog_specs[:20], prog_fluent_xys[:20], strict=True)
    ]
    viewer_real = [
        _xy_to_viewer_entry(c, c["xy"], source="human_real")
        for c in prog_clips[:20]
    ]

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = Path("/vol/eval/sign_composer_gate_report.json")
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    data_vol.commit()
    return {"report": results, "viewer_pred": viewer_pred, "viewer_real": viewer_real}


@app.local_entrypoint()
def main(seed: int = 42, n_eval: int = 128) -> None:
    res = run_sign_composer_gate.remote(seed=seed, n_eval=n_eval)
    eval_dir = Path(__file__).resolve().parents[2] / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "sign_composer_gate_report.json").write_text(json.dumps(res["report"], indent=2), encoding="utf-8")
    (eval_dir / "sign_composer_gate_pred.json").write_text(json.dumps(res["viewer_pred"]), encoding="utf-8")
    (eval_dir / "sign_composer_gate_real.json").write_text(json.dumps(res["viewer_real"]), encoding="utf-8")
    print(f"\nSaved eval/sign_composer_gate_report.json (elapsed={res['report']['elapsed_sec']}s)")
