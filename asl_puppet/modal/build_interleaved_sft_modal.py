"""Build Sign-Interleaved Stage-1 v2 SFT Dataset (`iamaakar/asl-puppet-sft-v2`) on Modal.

Combines five mutually-reinforcing ASL + general tasks into one packed Halo SFT corpus:
  1. Isolated Sign Production (40,154 real ASL-Citizen `train` clips, 35 signers, 2,731 glosses)
  2. Co-Articulated Multi-Sign Sentences (~16k Sign-Interleaved `<asl_program>` + `<interleaved_motion>`
     rows composed via SignComposerEngine from Nebius DeepSeek-V4.1-Flash programs + ASL-Citizen `train`
     sign prototypes + MIT A-Z fingerspelling + calibrated facial NMM overlays!)
  3. Reverse Sign Reading (~14k `<motion>` -> `<gloss>` + `<plan>` rows forcing discriminative embeddings)
  4. Real Continuous How2Sign Prosody (~8k cleanest NMM-rich How2Sign `train_v2` clips)
  5. General Capability Replay (~20% UltraChat rows, protecting Competition Step 4)

Enforces strict normalized-English deduplication against ALL held-out eval sets (`how2sign/val_v2`,
`how2sign/test_v2`, `eval/heldout_test_programs.jsonl`) and strict signer-disjointness (ONLY `asl_citizen/train`).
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

APP_NAME = "asl-puppet-build-sft-v2"
VOLUME_NAME = "asl-puppet-data"
VOL_MOUNT = "/vol"
DATA_REPO = "iamaakar/asl"
OLD_SFT_REPO = "iamaakar/asl-puppet-sft"
NEW_SFT_REPO = "iamaakar/asl-puppet-sft-v2"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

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
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")
    return tok


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def build_and_push_sft_v2(
    tokenizer_tag: str = "fsq_v6_full",
    mode: str = "v2",
    compose_repeats: int = 3,
    max_stitched_rows: int = 0,
    max_reverse_rows: int = 16000,
    max_h2s_rows: int = 8000,
    replay_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    from asl_puppet.data.convert_asl_citizen import extract_phonological_plan
    from asl_puppet.eval.eval_intelligibility import (
        ASL_V2_SYSTEM_PROMPT,
        prompt_isolated_sign,
        prompt_reverse_read,
        prompt_sentence_asl,
    )
    from asl_puppet.synthesis.sign_composer import SignComposerEngine, normalize_gloss_key, parse_asl_program
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    device = torch.device("cuda")
    vol.reload()
    tok = _get_hf_token()
    target_repo = "iamaakar/asl-puppet-sft-v3" if mode == "fluent_v3" else NEW_SFT_REPO
    if mode == "fluent_v3":
        # Fluent SFT v3: ALL ~30k real How2Sign train_v2 sentences + keep isolated & reverse + cut stitched to small minority!
        compose_repeats = 1
        max_stitched_rows = max_stitched_rows if max_stitched_rows > 0 else 2000
        max_h2s_rows = 40000  # include all deduped How2Sign train_v2 clips (~30k)

    # 1. Load FSQ v6 tokenizer
    tok_pt = Path(VOL_MOUNT) / "tokenizer" / tokenizer_tag / "fsq_tokenizer.pt"
    if not tok_pt.exists():
        tok_pt = Path(
            hf_hub_download(DATA_REPO, f"tokenizer/{tokenizer_tag}/fsq_tokenizer.pt", repo_type="dataset", token=tok)
        )
    fckpt = torch.load(tok_pt, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    stride = fsq.config.stride
    print(f"[sft_v2] Loaded tokenizer {tokenizer_tag}: {fsq.config.to_dict()}", flush=True)

    # 2. Download held-out eval texts + Nebius 10k programs + How2Sign train_v2 + fingerspelling
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/val_v2/*.parquet",
                "how2sign/test_v2/*.parquet",
                "how2sign/train_v2/*.parquet",
                "glosses/how2sign_train_v2_nebius.jsonl",
                "glosses/nebius_asl_programs_train_10k.jsonl",
                "eval/heldout_test_programs.jsonl",
                "fingerspelling/letter_prototypes.json",
            ],
            token=tok,
        )
    )

    # Build strict forbidden set + token-set index for near-duplicate Jaccard >= 0.75 filtering (Competition Step 3)
    forbidden: set[str] = set()
    forbidden_tok_sets: list[set[str]] = []
    for sp_dir in (snap / "how2sign" / "val_v2", snap / "how2sign" / "test_v2"):
        for c in load_parquet_clips([str(sp_dir)]):
            ns = _norm_en(c.get("english", ""))
            if ns and ns not in forbidden:
                forbidden.add(ns)
                toks = set(ns.split())
                if len(toks) >= 3:
                    forbidden_tok_sets.append(toks)
    heldout_p = snap / "eval" / "heldout_test_programs.jsonl"
    if heldout_p.exists():
        for line in heldout_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ns = _norm_en(json.loads(line).get("english", ""))
                if ns and ns not in forbidden:
                    forbidden.add(ns)
                    toks = set(ns.split())
                    if len(toks) >= 3:
                        forbidden_tok_sets.append(toks)

    # Inverted index from token -> eval sentence indices for fast near-duplicate Jaccard check
    inv_eval_idx: dict[str, list[int]] = defaultdict(list)
    for ei, tset in enumerate(forbidden_tok_sets):
        for w in tset:
            inv_eval_idx[w].append(ei)

    def _is_contaminated(english: str) -> bool:
        ns = _norm_en(english)
        if not ns or ns in forbidden:
            return True
        toks = set(ns.split())
        if len(toks) < 3:
            return False
        cand_counts: dict[int, int] = defaultdict(int)
        for w in toks:
            for ei in inv_eval_idx.get(w, ()):
                cand_counts[ei] += 1
        for ei, inter in cand_counts.items():
            union = len(toks) + len(forbidden_tok_sets[ei]) - inter
            if union > 0 and (inter / union) >= 0.75:
                return True
        return False

    print(f"[sft_v2] Strict forbidden eval sentences: {len(forbidden)} (exact + Jaccard>=0.75)", flush=True)

    # 3. Load ASL-Citizen TRAIN ONLY (35 signers — ZERO val/test signers!)
    cit_train = load_parquet_clips([str(Path(VOL_MOUNT) / "asl_citizen" / "train")])
    print(f"[sft_v2] Loaded ASL-Citizen train clips: {len(cit_train)}", flush=True)

    # Build clean SignComposerEngine prototype bank (top-6 diverse exemplars per gloss from train signers only)
    by_gloss: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cit_train:
        g = c.get("gloss", "").upper().strip()
        if g and 9 <= len(c["xy"]) <= 54:
            by_gloss[g].append(c)

    sign_bank: dict[str, list[np.ndarray]] = {}
    for g, clist in by_gloss.items():
        # Prefer medium-length clean clips
        clist.sort(key=lambda x: abs(len(x["xy"]) - 22))
        sign_bank[g] = [x["xy"] for x in clist[:6]]

    fs_proto_raw = json.loads((snap / "fingerspelling" / "letter_prototypes.json").read_text(encoding="utf-8"))["prototypes"]
    composer = SignComposerEngine(sign_bank=sign_bank, letter_prototypes=fs_proto_raw, fps=15.0)
    print(f"[sft_v2] SignComposerEngine ready: {len(sign_bank)} glosses + {len(fs_proto_raw)} A-Z letters", flush=True)

    rows: list[dict[str, Any]] = []

    # --- Task 1: Isolated Sign Production (all ~40k real ASL-Citizen train clips) ---
    n_iso = 0
    iso_encoded_cache: list[tuple[dict[str, Any], str, str]] = []
    for c in cit_train:
        g = c.get("gloss", "").upper().strip()
        if not g:
            continue
        clean_g = normalize_gloss_key(g)
        codes = fsq.encode_clip(c["xy"])
        step_toks = fsq.codes_to_step_tokens(codes)
        if len(step_toks) < 2:
            continue
        plan = extract_phonological_plan(c["xy"])["plan"]
        motion_inner = " ".join(step_toks)
        asst = f'<nmm> neutral </nmm>\n<sign gloss="{clean_g}" plan="{plan}"> {motion_inner} </sign>'
        msgs = prompt_isolated_sign(clean_g) + [{"role": "assistant", "content": asst}]
        rows.append(
            {
                "clip_id": c["clip_id"],
                "task": "isolated_prod",
                "english": clean_g.lower(),
                "gloss": clean_g,
                "num_steps": len(step_toks),
                "messages": msgs,
            }
        )
        n_iso += 1
        iso_encoded_cache.append((c, clean_g, plan + "|||" + motion_inner))
    print(f"[sft_v2] Task 1 (isolated_prod): {n_iso} rows ({time.time()-t0:.1f}s)", flush=True)

    # --- Task 2: Co-Articulated Multi-Sign Interleaved Sentences (Nebius DeepSeek-V4.1-Flash programs) ---
    n_sent = 0
    prog_file = snap / "glosses" / "nebius_asl_programs_train_10k.jsonl"
    if prog_file.exists():
        prog_recs = [json.loads(l) for l in prog_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(prog_recs)
        for rec in prog_recs:
            en = (rec.get("english") or "").strip()
            if not en or _is_contaminated(en):
                continue
            xml = rec["asl_program"]
            dirs, spans = parse_asl_program(xml)
            if len(dirs) < 2 or len(dirs) > 12:
                continue
            for rep in range(compose_repeats):
                comp_res = composer.compose(dirs, spans, rng=np_rng, smooth_final=True)
                xy = comp_res["xy"]
                codes = fsq.encode_clip(xy)
                all_toks = fsq.codes_to_step_tokens(codes)
                if len(all_toks) < 4 or len(all_toks) > 110:
                    continue
                # Slice full co-articulated step tokens cleanly at each sign's exact boundary!
                sign_lines = []
                n_steps = len(all_toks)
                for seg in comp_res["segments"]:
                    s_st = max(0, min(n_steps - 1, int(round(seg["start_frame"] / stride))))
                    e_st = max(s_st + 1, min(n_steps, int(round(seg["end_frame"] / stride))))
                    chunk = " ".join(all_toks[s_st:e_st])
                    if not chunk:
                        continue
                    g_lbl = seg["gloss"]
                    if not g_lbl.startswith("FS:"):
                        g_lbl = normalize_gloss_key(g_lbl)
                    sign_lines.append(f'  <sign gloss="{g_lbl}" plan="{seg["plan"]}"> {chunk} </sign>')
                if len(sign_lines) < 2:
                    continue
                asst = f"{xml}\n<interleaved_motion>\n" + "\n".join(sign_lines) + "\n</interleaved_motion>"
                msgs = prompt_sentence_asl(en) + [{"role": "assistant", "content": asst}]
                rows.append(
                    {
                        "clip_id": f"comp_{rec['id']}_r{rep}",
                        "task": "sentence_interleaved",
                        "english": en,
                        "gloss": " ".join(d.gloss for d in dirs),
                        "num_steps": len(all_toks),
                        "messages": msgs,
                    }
                )
                n_sent += 1
                if max_stitched_rows > 0 and n_sent >= max_stitched_rows:
                    break
            if max_stitched_rows > 0 and n_sent >= max_stitched_rows:
                break
    print(f"[sft_v2] Task 2 (sentence_interleaved): {n_sent} rows ({time.time()-t0:.1f}s)", flush=True)

    # --- Task 3: Reverse Sign Reading (forces discriminative per-sign internal representations!) ---
    rng.shuffle(iso_encoded_cache)
    n_rev = 0
    for c, clean_g, packed in iso_encoded_cache[:max_reverse_rows]:
        plan, motion_inner = packed.split("|||", 1)
        msgs = prompt_reverse_read(f"<motion> {motion_inner} </motion>") + [
            {"role": "assistant", "content": f"<gloss> {clean_g} </gloss>\n<plan> {plan} </plan>"}
        ]
        rows.append(
            {
                "clip_id": f"rev_{c['clip_id']}",
                "task": "reverse_read",
                "english": clean_g.lower(),
                "gloss": clean_g,
                "num_steps": len(motion_inner.split()),
                "messages": msgs,
            }
        )
        n_rev += 1
    print(f"[sft_v2] Task 3 (reverse_read): {n_rev} rows ({time.time()-t0:.1f}s)", flush=True)

    # --- Task 4: Real Continuous How2Sign Prosody (upsample NMM-rich clips) ---
    h2s_gloss_map: dict[str, dict[str, str]] = {}
    h2s_gfile = snap / "glosses" / "how2sign_train_v2_nebius.jsonl"
    if h2s_gfile.exists():
        for line in h2s_gfile.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                h2s_gloss_map[r["clip_id"]] = r

    h2s_train = load_parquet_clips([str(snap / "how2sign" / "train_v2")])
    h2s_cands = []
    for c in h2s_train:
        en = (c.get("english") or "").strip()
        if not en or _is_contaminated(en):
            continue
        if len(c["xy"]) > 180:  # keep <= 12s crisp clips
            continue
        gi = h2s_gloss_map.get(c["clip_id"], {})
        gloss = (gi.get("gloss") or "").strip()
        if not gloss:
            continue
        nmm = gi.get("nmm") or c.get("nmm_tag") or "neutral"
        h2s_cands.append((nmm != "neutral", c, gloss, nmm))

    # Prioritize NMM-rich clips first, then random neutral clips
    nmm_rich = [x for x in h2s_cands if x[0]]
    nmm_neut = [x for x in h2s_cands if not x[0]]
    rng.shuffle(nmm_rich)
    rng.shuffle(nmm_neut)
    picked_h2s = (nmm_rich + nmm_neut)[:max_h2s_rows]

    n_h2s = 0
    for _, c, gloss, nmm in picked_h2s:
        codes = fsq.encode_clip(c["xy"])
        mtxt = fsq.codes_to_text(codes)
        n_st = len(codes["torso"])
        if n_st < 3:
            continue
        msgs = [
            {"role": "system", "content": ASL_V2_SYSTEM_PROMPT},
            {"role": "user", "content": f"Translate into continuous ASL gloss, NMM, and 5 Hz motion codes:\n{c['english'].strip()}"},
            {"role": "assistant", "content": f"<gloss> {gloss} </gloss>\n<nmm> {nmm} </nmm>\n{mtxt}"},
        ]
        rows.append(
            {
                "clip_id": f"h2s_{c['clip_id']}",
                "task": "how2sign_prosody",
                "english": c["english"].strip(),
                "gloss": gloss,
                "num_steps": n_st,
                "messages": msgs,
            }
        )
        n_h2s += 1
    print(f"[sft_v2] Task 4 (how2sign_prosody): {n_h2s} rows ({time.time()-t0:.1f}s)", flush=True)

    # --- Task 5: 20% General UltraChat Replay (from existing iamaakar/asl-puppet-sft) ---
    n_asl_total = len(rows)
    target_replay = int(round(n_asl_total * replay_ratio / max(1.0 - replay_ratio, 0.05)))
    old_pq = hf_hub_download(OLD_SFT_REPO, "data/train-00000-of-00001.parquet", repo_type="dataset", token=tok)
    old_tbl = pq.read_table(old_pq, columns=["source", "messages"])
    replay_pool = [r["messages"] for r in old_tbl.to_pylist() if r["source"] != "asl" and r.get("messages")]
    rng.shuffle(replay_pool)
    n_rep = 0
    if replay_pool:
        for idx in range(target_replay):
            msgs = replay_pool[idx % len(replay_pool)]
            rows.append(
                {
                    "clip_id": f"replay_{idx}",
                    "task": "general_replay",
                    "english": "",
                    "gloss": "",
                    "num_steps": 0,
                    "messages": msgs,
                }
            )
            n_rep += 1
    print(f"[sft_v2] Task 5 (general_replay): {n_rep} rows (pool={len(replay_pool)})", flush=True)

    rng.shuffle(rows)
    out_dir = Path("/tmp/asl_puppet_sft_v2_repo")
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    # Write 2 clean parquet shards
    mid = len(rows) // 2
    pq.write_table(pa.Table.from_pylist(rows[:mid]), out_dir / "data" / "train-00000-of-00002.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(rows[mid:]), out_dir / "data" / "train-00001-of-00002.parquet", compression="zstd")

    summary = {
        "total_rows": len(rows),
        "isolated_prod": n_iso,
        "sentence_interleaved": n_sent,
        "reverse_read": n_rev,
        "how2sign_prosody": n_h2s,
        "general_replay": n_rep,
        "tokenizer_tag": tokenizer_tag,
        "forbidden_eval_sentences": len(forbidden),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "sft_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "---\n"
        "configs:\n"
        "  - config_name: default\n"
        "    data_files:\n"
        "      - split: train\n"
        "        path: data/train-*.parquet\n"
        "---\n\n"
        "# ASL Puppet Sign-Interleaved SFT v2 Dataset (White Circle Halo Competition)\n\n"
        f"- **Total rows:** {len(rows):,}\n"
        f"- **Isolated ASL-Citizen signs (train signers only, 2,731 glosses):** {n_iso:,}\n"
        f"- **Sign-Interleaved co-articulated sentences (`<asl_program>` + `<interleaved_motion>`):** {n_sent:,}\n"
        f"- **Reverse sign reading (`<motion>` → `<gloss>` + `<plan>`):** {n_rev:,}\n"
        f"- **Real How2Sign continuous prosody:** {n_h2s:,}\n"
        f"- **General UltraChat replay:** {n_rep:,}\n",
        encoding="utf-8",
    )

    api = HfApi(token=tok)
    api.create_repo(repo_id=target_repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=target_repo,
        repo_type="dataset",
        commit_message=f"Upload ASL SFT ({mode}, {len(rows)} rows, h2s={n_h2s}, stitched={n_sent}, {tokenizer_tag})",
    )
    print(f"[sft:{mode}] SUMMARY ({target_repo}):", json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(tokenizer_tag: str = "fsq_v6_full", mode: str = "v2") -> None:
    res = build_and_push_sft_v2.remote(tokenizer_tag=tokenizer_tag, mode=mode)
    print(json.dumps(res, indent=2), flush=True)
