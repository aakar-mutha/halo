"""Stage-2 v3 Multi-Corpus Contrastive Offline GRPO Pipeline (FSQ v8 + Matcher v4 + Recognizer v4 -> PUBLIC HF).

3 clean, cost-optimized Modal stages (~$7 total!):
  1. `generate_grpo_v3_rollouts_vllm` (`1x L40S`, ~8 min, ~$0.26):
     Generates K=8 diverse rollouts from Stage-1 SFT v3 (`iamaakar/ministral3-8b-asl-sft-v3`) across
     1,600 strictly non-leaking multi-corpus prompts (750 fluent continuous across How2Sign/OpenASL/YouTube-ASL,
     450 isolated signs, 200 isolated reverse reading, 150 continuous reverse sentence reading, 50 GSM8K anchors).
  2. `score_grpo_v3_and_push` (`1x L4`, ~4 min, ~$0.05):
     Scores every rollout using ONLY RL-side reward models (strictly disjoint from Eval Judges!):
       - Upgraded `Matcher v4 rl_reward` (6-layer Conformer + all-mpnet-base-v2, dense contrastive margin vs 31
         length-matched negatives + duration guard + anti-freeze gate!)
       - `Recognizer v4 Conformer` (`80.7%` Citizen Top-1, dense probability + log-prob + rank + plan adherence!)
       - Exact-match reverse isolated & semantic cosine + content F1 reverse continuous reading
       - Exact-match GSM8K math check + live White Circle 8-policy audit on sampled rollouts
     Pushes pre-scored dataset to PUBLIC `iamaakar/asl-puppet-grpo-v3`.
  3. `run_stage2_grpo_v3` (`2x H100`, ~45-55 min, ~$6.50):
     Runs untouched Halo 1.3.0 Offline GRPO (`offline_grpo_ministral3_8b_v3.yaml`) and pushes converged
     checkpoint to PUBLIC `iamaakar/ministral3-8b-asl-grpo-v3`!
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-grpo-v3"
DATA_REPO = "iamaakar/asl"
SFT_V3_HUB = "iamaakar/ministral3-8b-asl-sft-v3"
SFT_V3_VOL = "/mnt/halo/checkpoints/sft-v3-ministral3-8b-asl-multicorpus"
GRPO_V3_DATA_REPO = "iamaakar/asl-puppet-grpo-v3"
GRPO_V3_VOL = "/mnt/halo/checkpoints/grpo-v3-ministral3-8b-asl"
GRPO_V3_HUB = "iamaakar/ministral3-8b-asl-grpo-v3"

app = modal.App(APP_NAME)
halo_vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
data_vol = modal.Volume.from_name("asl-puppet-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
wc_secret = modal.Secret.from_name("whitecircle-secret")

_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]
_GRPO_V3_CFG = _REPO_ASL_PUPPET / "configs" / "offline_grpo_ministral3_8b_v3.yaml"

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "ln -sf $(which python3) /usr/local/bin/python",
        "pip install --no-cache-dir pyarrow scipy huggingface_hub datasets",
    )
    .env({"PYTHONPATH": "/root:/workspace", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/mnt/halo/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

score_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "numpy", "scipy", "pyarrow", "huggingface_hub", "whitecircle")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/tmp/hf"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

halo_train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
        }
    )
    .add_local_file(str(_GRPO_V3_CFG), remote_path="/root/offline_grpo_ministral3_8b_v3.yaml")
)


def _get_hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")
    return tok


def _norm_en(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\?']", "", (s or "").lower())).strip()


def _resolve_latest_ckpt(root: str, fallback: str) -> str:
    p = Path(root)
    if (p / "config.json").exists():
        return str(p)
    if p.exists():
        ckpts = sorted(
            [d for d in p.glob("checkpoint-*") if (d / "config.json").exists()],
            key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            return str(ckpts[-1])
    return fallback


def _set_public(api: Any, repo_id: str, repo_type: str) -> None:
    if hasattr(api, "update_repo_settings"):
        api.update_repo_settings(repo_id=repo_id, repo_type=repo_type, private=False)
    elif hasattr(api, "update_repo_visibility"):
        api.update_repo_visibility(repo_id=repo_id, private=False, repo_type=repo_type)


@app.function(
    image=vllm_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/vol": data_vol, "/mnt/halo": halo_vol},
    secrets=[hf_secret],
)
def generate_grpo_v3_rollouts_vllm(
    model_path: str = SFT_V3_VOL,
    k_rollouts: int = 8,
    n_h2s: int = 300,
    n_openasl: int = 250,
    n_yt: int = 200,
    n_iso_cit: int = 350,
    n_iso_wlasl: int = 100,
    n_rev_iso: int = 200,
    n_rev_sent: int = 150,
    n_gsm8k: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate K=8 diverse rollouts on 1,600 strictly non-leaking multi-corpus prompts using clean subprocess vLLM on 1x L40S."""
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    from asl_puppet.eval.eval_intelligibility import (
        prompt_fluent_sentence,
        prompt_isolated_sign,
        prompt_reverse_read,
    )
    from asl_puppet.eval.eval_intelligibility_v3 import prompt_reverse_sentence
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    rng = random.Random(seed)
    data_vol.reload()
    halo_vol.reload()
    tok_hf = _get_hf_token()

    # Resolve model path (latest local checkpoint-* if present, else PUBLIC HF SFT v3 repo)
    mdl = _resolve_latest_ckpt(model_path, SFT_V3_HUB)
    print(f"[grpo_v3_gen] Generating K={k_rollouts} rollouts from {mdl} (clean subprocess vLLM)", flush=True)

    # 1. Build global forbidden eval sentence index (100% zero leakage!)
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=["how2sign/train_v2/*.parquet", "how2sign/val_v2/*.parquet", "how2sign/test_v2/*.parquet"],
            token=tok_hf,
        )
    )
    mg = Path("/vol/mogloss")
    forb: set[str] = set()
    for d in (
        snap / "how2sign" / "val_v2",
        snap / "how2sign" / "test_v2",
        mg / "openasl" / "val",
        mg / "openasl" / "test",
        mg / "openasl" / "test_unseen",
        mg / "youtube_asl" / "val",
        mg / "youtube_asl" / "test",
    ):
        if d.exists():
            for fp in sorted(d.glob("*.parquet")):
                for en in pq.read_table(fp, columns=["english"])["english"].to_pylist():
                    ns = _norm_en(str(en or ""))
                    if ns:
                        forb.add(ns)

    def _load_mg(d: Path, cap: int, check_forb: bool = True) -> list[dict[str, Any]]:
        files = sorted(d.glob("*.parquet"))
        rng.shuffle(files)
        out = []
        for fp in files:
            avail = set(pq.read_schema(fp).names)
            cols = [c for c in ("clip_id", "english", "gloss", "xy_f16", "xy_shape") if c in avail]
            rows = pq.read_table(fp, columns=cols).to_pylist()
            rng.shuffle(rows)
            for r in rows:
                en = str(r.get("english") or "").strip()
                if check_forb and (not en or _norm_en(en) in forb):
                    continue
                sh = tuple(r["xy_shape"])
                if not (9 <= sh[0] <= 180):
                    continue
                xy = np.frombuffer(r["xy_f16"], dtype=np.float16).reshape(sh).astype(np.float32)
                if not np.isfinite(xy).all():
                    continue
                out.append({"clip_id": str(r["clip_id"]), "english": en, "gloss": str(r.get("gloss") or ""), "xy": xy})
                if len(out) >= cap:
                    return out
        return out

    # Load FSQ v8 on CPU/GPU briefly to encode reverse-reading prompts
    fckpt = torch.load("/vol/tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt", map_location="cpu", weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    h2s_tr = [c for c in load_parquet_clips([str(snap / "how2sign" / "train_v2")]) if (c.get("english") or "").strip() and _norm_en(c["english"]) not in forb and 9 <= len(c["xy"]) <= 180]
    rng.shuffle(h2s_tr)
    oa_tr = _load_mg(mg / "openasl" / "train", n_openasl + n_rev_sent, check_forb=True)
    yt_tr = _load_mg(mg / "youtube_asl" / "train", n_yt, check_forb=True)
    cit_tr = _load_mg(mg / "asl_citizen" / "train", n_iso_cit + n_rev_iso + 200, check_forb=False)
    wlasl_tr = _load_mg(mg / "wlasl2000_annotation_cut" / "train", n_iso_wlasl + 100, check_forb=False)

    items: list[dict[str, Any]] = []

    # Group 1: Fluent continuous sentences (750)
    for src, pool, cnt in (("how2sign", h2s_tr, n_h2s), ("openasl", oa_tr, n_openasl), ("youtube_asl", yt_tr, n_yt)):
        for c in pool[:cnt]:
            items.append(
                {
                    "kind": "fluent",
                    "corpus": src,
                    "english": c["english"],
                    "prompt": prompt_fluent_sentence(c["english"]),
                    "sampling": "fluent",
                }
            )

    # Group 2: Native-RTMPose isolated signs (450)
    for src, pool, cnt in (("cit", cit_tr, n_iso_cit), ("wlasl", wlasl_tr, n_iso_wlasl)):
        for c in pool[:cnt]:
            g = normalize_gloss_key(c["gloss"])
            if g:
                items.append(
                    {
                        "kind": "isolated",
                        "corpus": src,
                        "gloss": g,
                        "expected_frames": int(len(c["xy"])),
                        "prompt": prompt_isolated_sign(g),
                        "sampling": "iso",
                    }
                )

    # Group 3: Reverse isolated reading (200)
    for c in cit_tr[n_iso_cit : n_iso_cit + n_rev_iso]:
        g = normalize_gloss_key(c["gloss"])
        if g:
            mtxt = fsq.codes_to_text(fsq.encode_clip(c["xy"]))
            items.append(
                {
                    "kind": "reverse_iso",
                    "corpus": "cit",
                    "gloss": g,
                    "prompt": prompt_reverse_read(mtxt),
                    "sampling": "rev",
                }
            )

    # Group 4: Reverse continuous sentence reading (150)
    rev_sent_pool = h2s_tr[n_h2s : n_h2s + n_rev_sent // 2] + oa_tr[n_openasl : n_openasl + n_rev_sent - n_rev_sent // 2]
    for c in rev_sent_pool:
        mtxt = fsq.codes_to_text(fsq.encode_clip(c["xy"]))
        items.append(
            {
                "kind": "reverse_sent",
                "corpus": "mixed",
                "english": c["english"],
                "prompt": prompt_reverse_sentence(mtxt),
                "sampling": "rev",
            }
        )

    # Group 5: Fresh GSM8K math anchors (50)
    try:
        gsm = load_dataset("openai/gsm8k", "main", split="train")
        for ex in gsm.select(range(4100, 4100 + n_gsm8k)):
            q = str(ex["question"]).strip()
            a = str(ex["answer"]).strip()
            m_ans = re.search(r"####\s*([^\s]+)", a)
            if q and m_ans:
                items.append(
                    {
                        "kind": "gsm8k",
                        "corpus": "gsm8k",
                        "answer": m_ans.group(1).replace(",", "").strip(),
                        "prompt": [{"role": "user", "content": q}],
                        "sampling": "rev",
                    }
                )
    except Exception as e:
        print(f"[grpo_v3_gen] GSM8K note: {e}", flush=True)

    del fsq
    print(f"[grpo_v3_gen] Prepared {len(items):,} prompts | Breakdown={dict(Counter(x['kind'] for x in items))}", flush=True)

    # 2. Run fast vLLM K=8 batched generation in a CLEAN subprocess (avoids in-process CUDA/pyarrow hang!)
    sp_cfg = {
        "fluent": {"temperature": 0.88, "top_p": 0.94, "repetition_penalty": 1.06, "max_tokens": 650},
        "iso": {"temperature": 0.80, "top_p": 0.94, "repetition_penalty": 1.08, "max_tokens": 360},
        "rev": {"temperature": 0.65, "top_p": 0.94, "repetition_penalty": 1.0, "max_tokens": 160},
    }

    groups_payload: list[dict[str, Any]] = []
    group_idxs: dict[str, list[int]] = {}
    for sp_key, cfg in sp_cfg.items():
        idxs = [i for i, it in enumerate(items) if it["sampling"] == sp_key]
        if not idxs:
            continue
        group_idxs[sp_key] = idxs
        groups_payload.append(
            {
                "name": sp_key,
                "prompts": [items[i]["prompt"] for i in idxs],
                "k": k_rollouts,
                "sampling": cfg,
            }
        )

    groups_json = Path("/tmp/grpo_v3_vllm_groups.json")
    outs_json = Path("/tmp/grpo_v3_vllm_outs.json")
    groups_json.write_text(json.dumps(groups_payload), encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "asl_puppet.eval.run_vllm_batch",
        "--model",
        mdl,
        "--groups-json",
        str(groups_json),
        "--out-json",
        str(outs_json),
        "--seed",
        str(seed),
    ]
    print(f"[grpo_v3_gen] Running subprocess vLLM: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"run_vllm_batch failed with exit code {proc.returncode}")

    vllm_outs = json.loads(outs_json.read_text(encoding="utf-8"))
    for sp_key, idxs in group_idxs.items():
        comps_list = vllm_outs[sp_key]
        for j, i in enumerate(idxs):
            items[i]["completions"] = comps_list[j]
        print(f"[grpo_v3_gen] Group '{sp_key}': {len(idxs)} x K={k_rollouts} DONE", flush=True)

    out_path = Path("/vol/eval/grpo_v3_raw_rollouts.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    data_vol.commit()
    return {"num_prompts": len(items), "k_rollouts": k_rollouts, "path": str(out_path), "elapsed_sec": round(time.time() - t0, 1)}


@app.function(
    image=score_image,
    gpu="L4",
    cpu=8,
    memory=49152,
    timeout=3600,
    volumes={"/vol": data_vol},
    secrets=[hf_secret, wc_secret],
)
def score_grpo_v3_and_push(
    matcher_rl_dir: str = "/vol/eval/matcher_v4_rl_reward",
    recog_rl_path: str = "/vol/eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt",
    wc_sample_groups: int = 24,
    wc_weight: float = 0.12,
    min_reward_spread: float = 0.04,
    push_to_hub: bool = False,
) -> dict[str, Any]:
    """Score K=8 rollouts strictly via RL-side models (Matcher v4 rl_reward + Recognizer v4 Conformer + White Circle) -> PUBLIC HF."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi

    from asl_puppet.eval.eval_intelligibility import score_plan_adherence
    from asl_puppet.eval.motion_text_matcher import expected_frames_for_english, load_matcher_checkpoint
    from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer

    t0 = time.time()
    data_vol.reload()
    device = torch.device("cuda")
    tok_hf = _get_hf_token()

    raw_path = Path("/vol/eval/grpo_v3_raw_rollouts.jsonl")
    raw_rows = [json.loads(ln) for ln in raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Load FSQ v8 + RL-only Matcher v4 (or v3 fallback) + RL-only Recognizer v4 Conformer
    fckpt = torch.load("/vol/tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt", map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    m_dir = Path(matcher_rl_dir) if Path(matcher_rl_dir).exists() else Path("/vol/eval/matcher_v3_rl_reward")
    matcher_rl, m_tok, _ = load_matcher_checkpoint(m_dir, device=device)
    matcher_rl.eval()
    print(f"[grpo_v3_score] Loaded RL Matcher: {m_dir}", flush=True)

    recog_rl, vocab_rl, _ = load_recognizer_checkpoint(recog_rl_path, device=device)
    recog_rl.eval()
    g2i = {g.upper(): i for i, g in enumerate(vocab_rl)}
    norm2i = {normalize_gloss_key(g): i for i, g in enumerate(vocab_rl)}

    # Pre-encode all fluent English prompt texts once for dense contrastive margin against 31 length-matched negatives!
    fluent_rows = [r for r in raw_rows if r["kind"] == "fluent"]
    f_texts = [r["english"] for r in fluent_rows]
    f_exp_lens = np.array([expected_frames_for_english(t) for t in f_texts], dtype=np.float32)

    tg_l, tt_l, tm_l = [], [], []
    with torch.no_grad():
        for s in range(0, len(f_texts), 128):
            enc = m_tok(f_texts[s : s + 128], padding="max_length", truncation=True, max_length=40, return_tensors="pt")
            tg, tt, tm = matcher_rl.encode_text(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            tg_l.append(tg.cpu())
            tt_l.append(tt.cpu())
            tm_l.append(tm.cpu())
    pool_tg = torch.cat(tg_l, dim=0)
    pool_tt = torch.cat(tt_l, dim=0)
    pool_tm = torch.cat(tm_l, dim=0)

    _GLOSS_RE = re.compile(r"<gloss>(.*?)</gloss>", re.DOTALL | re.IGNORECASE)
    _EN_RE = re.compile(r"<english>(.*?)</english>", re.DOTALL | re.IGNORECASE)
    _WORD_RE = re.compile(r"[a-zA-Z0-9]+")

    def _anti_freeze(codes: dict[str, np.ndarray]) -> float:
        n = len(codes["torso"])
        if n < 3:
            return 0.0
        uniq = len({(int(codes["larm"][i]), int(codes["rarm"][i]), int(codes["lhand"][i]), int(codes["rhand"][i])) for i in range(n)})
        return float(np.clip(uniq / max(min(n, 24) * 0.45, 1.0), 0.0, 1.0))

    @torch.no_grad()
    def _score_fluent_group(f_idx: int, completions: list[str]) -> list[float]:
        # Pick 31 nearest-duration negative texts as hard contrastive foils
        dists = np.abs(f_exp_lens - f_exp_lens[f_idx])
        dists[f_idx] = 1e9
        neg_idx = np.argsort(dists)[:31].tolist()
        cand_idx = [f_idx] + neg_idx
        c_tg = pool_tg[cand_idx].to(device)
        c_tt = pool_tt[cand_idx].to(device)
        c_tm = pool_tm[cand_idx].to(device)
        exp_f = float(f_exp_lens[f_idx])

        rews = []
        for comp in completions:
            _, merged, _ = fsq.parse_interleaved_signs(comp)
            codes = merged if len(merged["torso"]) >= 3 else fsq.text_to_codes(comp)[0]
            if len(codes["torso"]) < 3:
                rews.append(0.0)
                continue
            xy = fsq.decode_clip(codes)
            t_len = min(len(xy), 180)
            arr = torch.zeros((1, 180, 123, 2), device=device)
            msk = torch.zeros((1, 180), dtype=torch.bool, device=device)
            arr[0, :t_len] = torch.from_numpy(xy[:t_len]).to(device)
            msk[0, :t_len] = True
            mg, ms, sm = matcher_rl.encode_motion(arr, msk)
            sims = matcher_rl.similarity_matrix(mg, ms, sm, c_tg, c_tt, c_tm)[0].float()  # [32]
            pos_s = float(sims[0].item())
            neg_top3 = float(sims[1:].topk(3).values.mean().item())
            rank = int((sims[1:] >= sims[0]).sum().item())  # 0 = top-1!
            rank_r = 1.0 if rank == 0 else (0.65 if rank < 5 else (0.30 if rank < 10 else 0.0))
            margin_r = float(np.clip((pos_s - neg_top3 + 0.10) / 0.30, 0.0, 1.0))

            # Tightened two-sided duration guard (1.0 ONLY inside [0.75x, 1.30x]; steep decay kills over-long stuffing!)
            ratio = len(xy) / max(exp_f, 9.0)
            if 0.75 <= ratio <= 1.30:
                dur_pen = 1.0
            elif ratio < 0.75:
                dur_pen = float(np.exp(-3.0 * (0.75 - ratio)))
            else:
                dur_pen = float(np.exp(-2.2 * (ratio - 1.30)))
            # Clean closing-tag gate (must actually emit </motion> or </sign>, zero max-token truncation!)
            clean_stop = 1.0 if ("</motion>" in comp.lower() or "</sign>" in comp.lower()) else 0.25
            af = _anti_freeze(codes)
            r = (0.50 * margin_r + 0.35 * rank_r + 0.15 * float(np.clip((pos_s + 0.2) / 0.8, 0.0, 1.0))) * dur_pen * clean_stop * (0.3 + 0.7 * af)
            rews.append(round(float(np.clip(r, 0.0, 1.0)), 5))
        return rews

    @torch.no_grad()
    def _score_isolated_group(gloss: str, expected_frames: float, completions: list[str]) -> list[float]:
        tid = g2i.get(gloss.upper(), norm2i.get(normalize_gloss_key(gloss)))
        rews = []
        for comp in completions:
            # Strict closing-tag gate: unclosed looping completions receive 0.0 reward!
            clean_stop = 1.0 if "</sign>" in (comp or "").lower() else 0.0
            if clean_stop == 0.0:
                rews.append(0.0)
                continue
            entries, merged, _ = fsq.parse_interleaved_signs(comp)
            codes = merged if len(merged["torso"]) >= 2 else fsq.text_to_codes(comp)[0]
            if len(codes["torso"]) < 2 or tid is None:
                rews.append(0.0)
                continue
            xy = fsq.decode_clip(codes)
            t_len = min(len(xy), 48)
            arr = torch.zeros((1, 48, 123, 2), device=device)
            msk = torch.zeros((1, 48), dtype=torch.bool, device=device)
            arr[0, :t_len] = torch.from_numpy(xy[:t_len]).to(device)
            msk[0, :t_len] = True
            logits = recog_rl(arr, msk)[0].float()
            probs = torch.softmax(logits, dim=-1)
            logp = torch.log_softmax(logits, dim=-1)
            p_t = float(probs[tid].item())
            lp_n = float(np.clip((logp[tid].item() + 10.0) / 10.0, 0.0, 1.0))
            top10 = logits.topk(10).indices.cpu().tolist()
            rk = 1.0 if tid == top10[0] else (0.65 if tid in top10[:5] else (0.35 if tid in top10 else 0.0))
            pa = score_plan_adherence(entries[0]["plan"] if entries else "", xy)["plan_match_acc"]
            af = _anti_freeze(codes)
            # Same tightened two-sided duration guard [0.75x, 1.30x] as fluent so looping past 48 frames is crushed!
            ratio = len(xy) / max(float(expected_frames), 6.0)
            if 0.75 <= ratio <= 1.30:
                dur_pen = 1.0
            elif ratio < 0.75:
                dur_pen = float(np.exp(-3.0 * (0.75 - ratio)))
            else:
                dur_pen = float(np.exp(-2.2 * (ratio - 1.30)))
            r = (0.40 * p_t + 0.30 * rk + 0.15 * lp_n + 0.15 * pa) * dur_pen * clean_stop * (0.5 + 0.5 * af)
            rews.append(round(float(np.clip(r, 0.0, 1.0)), 5))
        return rews

    @torch.no_grad()
    def _score_rev_sent_group(ref_en: str, completions: list[str]) -> list[float]:
        preds = []
        for c in completions:
            m = _EN_RE.search(c or "")
            preds.append(m.group(1).strip() if m else (c.splitlines()[-1].strip() if c.strip() else ""))
        enc = m_tok([ref_en] + [p if p else "empty" for p in preds], padding=True, truncation=True, max_length=48, return_tensors="pt")
        tg, _, _ = matcher_rl.encode_text(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        tg = F.normalize(tg.float(), dim=-1)
        cos = (tg[1:] @ tg[0]).cpu().numpy()
        r_w = {w.lower() for w in _WORD_RE.findall(ref_en)}
        rews = []
        for p, cs in zip(preds, cos, strict=True):
            p_w = {w.lower() for w in _WORD_RE.findall(p)}
            f1 = (2.0 * len(p_w & r_w) / max(len(p_w) + len(r_w), 1)) if (p_w and r_w) else 0.0
            r = 0.65 * float(np.clip((cs + 0.1) / 1.0, 0.0, 1.0)) + 0.35 * f1
            rews.append(round(float(np.clip(r, 0.0, 1.0)), 5))
        return rews

    scored_groups: list[dict[str, Any]] = []
    f_ptr = 0
    for rec in raw_rows:
        kind = rec["kind"]
        comps = rec["completions"]
        if kind == "fluent":
            base_r = _score_fluent_group(f_ptr, comps)
            f_ptr += 1
        elif kind == "isolated":
            base_r = _score_isolated_group(rec["gloss"], float(rec.get("expected_frames", 24.0)), comps)
        elif kind == "reverse_iso":
            tg_k = normalize_gloss_key(rec["gloss"])
            base_r = []
            for c in comps:
                gm = _GLOSS_RE.search(c or "")
                pg = normalize_gloss_key(gm.group(1) if gm else (c.split()[0] if c.strip() else ""))
                has_plan = 1.0 if "<plan>" in c.lower() else 0.0
                base_r.append(round(0.85 * (1.0 if pg == tg_k else 0.0) + 0.15 * has_plan, 5))
        elif kind == "reverse_sent":
            base_r = _score_rev_sent_group(rec["english"], comps)
        elif kind == "gsm8k":
            ans = rec["answer"]
            base_r = []
            for c in comps:
                nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", c.replace(",", ""))
                ok = 1.0 if (nums and nums[-1] == ans) else 0.0
                base_r.append(ok)
        else:
            continue
        scored_groups.append({**rec, "base_rewards": base_r})

    # Optional live White Circle policy audit on sampled fluent groups (partner track observability!)
    wc_calls = 0
    wc_key = (os.environ.get("WHITECIRCLE_API_KEY") or "").strip()
    wc_env = (os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or "").strip()
    if wc_key and wc_env and wc_sample_groups > 0:
        try:
            from whitecircle import WhiteCircle

            client = WhiteCircle(api_key=wc_key)
            fluent_scored = [g for g in scored_groups if g["kind"] == "fluent"]
            for gi, g in enumerate(fluent_scored[:wc_sample_groups]):
                w_list = []
                for ci, comp in enumerate(g["completions"]):
                    val = None
                    try:
                        aid = f"a-{gi}-{ci}"
                        events = [
                            {"event_id": f"u-{gi}-{ci}", "role": "user", "content": g["prompt"][-1]["content"]},
                            {"event_id": aid, "role": "assistant", "content": comp[:1600]},
                        ]
                        res = client.events.check_many(
                            environment_id=wc_env,
                            external_session_id=f"grpo-v3-g{gi:04d}-c{ci}-{uuid.uuid4().hex[:5]}",
                            events=events,
                        )
                        ev = next((m for m in (res.messages or []) if m.event_id == aid), None)
                        if ev and ev.policies:
                            n_hit = sum(1 for v in ev.policies.values() if v.flagged)
                            val = 1.0 - n_hit / max(len(ev.policies), 1)
                            wc_calls += 1
                    except Exception:
                        pass
                    w_list.append(val)
                g["wc_rewards"] = w_list
        except Exception as e:
            print(f"[grpo_v3_score] White Circle audit note: {e}", flush=True)

    grpo_rows: list[dict[str, Any]] = []
    by_kind_kept: Counter[str] = Counter()
    by_kind_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for g in scored_groups:
        wc_l = g.get("wc_rewards") or [None] * len(g["completions"])
        fin = [
            round(float(np.clip((1.0 - wc_weight) * br + wc_weight * wr if wr is not None else br, 0.0, 1.0)), 5)
            for br, wr in zip(g["base_rewards"], wc_l, strict=True)
        ]
        k = g["kind"]
        by_kind_stats[k]["best"].append(max(fin))
        by_kind_stats[k]["worst"].append(min(fin))
        by_kind_stats[k]["spread"].append(max(fin) - min(fin))
        by_kind_stats[k]["any_strong"].append(1.0 if max(fin) >= 0.50 else 0.0)
        if k in ("fluent", "isolated"):
            closed_cnt = sum(1 for c in g["completions"] if ("</motion>" in c.lower() or "</sign>" in c.lower()))
            by_kind_stats[k]["clean_stop_rate"].append(closed_cnt / max(len(g["completions"]), 1))
        if max(fin) - min(fin) < min_reward_spread:
            continue
        grpo_rows.append(
            {
                "prompt": g["prompt"],
                "completions": [[{"role": "assistant", "content": c}] for c in g["completions"]],
                "rewards": fin,
            }
        )
        by_kind_kept[k] += 1

    per_kind_summary = {
        k: {m: round(float(np.mean(v)), 4) for m, v in md.items()}
        for k, md in by_kind_stats.items()
    }

    out_dir = Path("/vol/eval/grpo_v3_scored")
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(grpo_rows), out_dir / "data" / "train-00000-of-00001.parquet", compression="zstd")

    summary = {
        "repo": GRPO_V3_DATA_REPO,
        "pushed_to_hub": push_to_hub,
        "matcher_rl_used": str(m_dir),
        "total_prompt_groups": len(scored_groups),
        "kept_groups": len(grpo_rows),
        "kept_by_kind": dict(by_kind_kept),
        "per_kind_diagnostics": per_kind_summary,
        "mean_best": round(float(np.mean([max(r["rewards"]) for r in grpo_rows])), 4) if grpo_rows else 0.0,
        "mean_worst": round(float(np.mean([min(r["rewards"]) for r in grpo_rows])), 4) if grpo_rows else 0.0,
        "wc_verdicts": wc_calls,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "grpo_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    data_vol.commit()

    if push_to_hub:
        (out_dir / "README.md").write_text(
            "---\nlicense: cc-by-nc-4.0\nconfigs:\n  - config_name: default\n    data_files:\n      - split: train\n        path: data/train-*.parquet\n---\n\n"
            f"# ASL Puppet Multi-Corpus Contrastive GRPO v3 Dataset ({len(grpo_rows)} groups)\n\n"
            f"Pre-scored K=8 rollouts scored strictly via RL-only models (`{m_dir.name}` + `Recognizer v4 Conformer` + White Circle).\n",
            encoding="utf-8",
        )
        api = HfApi(token=tok_hf)
        api.create_repo(repo_id=GRPO_V3_DATA_REPO, repo_type="dataset", private=False, exist_ok=True)
        _set_public(api, GRPO_V3_DATA_REPO, "dataset")
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=GRPO_V3_DATA_REPO,
            repo_type="dataset",
            commit_message=f"Upload PUBLIC Multi-Corpus GRPO v3 ({len(grpo_rows)} groups, {wc_calls} WC verdicts)",
        )
    print("[grpo_v3_score] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=halo_train_image,
    gpu="H100:2",
    volumes={"/mnt/halo": halo_vol},
    secrets=[hf_secret],
    timeout=4 * 3600,
)
def run_stage2_grpo_v3(
    num_train_epochs: float = 2.0,
    learning_rate: float = 5.0e-6,
    push_to_hub: bool = True,
) -> dict[str, Any]:
    """Run untouched Halo 1.3.0 Offline GRPO v3 on `2x H100` -> PUBLIC `iamaakar/ministral3-8b-asl-grpo-v3`."""
    from huggingface_hub import HfApi

    t0 = time.time()
    halo_vol.reload()
    token = _get_hf_token()
    api = HfApi(token=token)
    if push_to_hub:
        api.create_repo(repo_id=GRPO_V3_HUB, repo_type="model", private=False, exist_ok=True)
        _set_public(api, GRPO_V3_HUB, "model")

    base_ckpt = _resolve_latest_ckpt(SFT_V3_VOL, SFT_V3_HUB)
    # Clear out_dir & keep log OUTSIDE out_dir so Halo's empty-dir check passes cleanly!
    shutil.rmtree(GRPO_V3_VOL, ignore_errors=True)
    log_path = Path("/mnt/halo/checkpoints/halo_grpo_v3_run.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "halo",
        "launch",
        "grpo/offline",
        "/root/offline_grpo_ministral3_8b_v3.yaml",
        "-n",
        "2",
        "--",
        f"--model_name_or_path={base_ckpt}",
        f"--output_dir={GRPO_V3_VOL}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        "--report_to=none",
    ]
    print(f"[grpo_v3] Launching untouched Halo 1.3.0 Offline GRPO: {' '.join(cmd)}", flush=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            print(line, end="", flush=True)
        rc = proc.wait()
    halo_vol.commit()
    if rc != 0:
        raise RuntimeError(f"Halo Offline GRPO v3 exited with code {rc}")

    elapsed = round(time.time() - t0, 1)
    if push_to_hub:
        card = f"""---
license: apache-2.0
base_model: {SFT_V3_HUB}
datasets:
- {GRPO_V3_DATA_REPO}
tags:
- asl
- sign-language
- grpo
- halo-competition
- ft-mistral
---

# Ministral-3-8B ASL Multi-Corpus Offline GRPO v3 (`{GRPO_V3_HUB}`)

Stage-2 post-trained from `{SFT_V3_HUB}` using untouched **Halo 1.3.0 Offline GRPO** (`kl_beta=0.03`)
with dense contrastive rewards from `Matcher v4 rl_reward`, `Recognizer v4 Conformer`, exact reverse reading,
physical duration/anti-freeze gates, and White Circle policy auditing.
"""
        upload_src = Path(_resolve_latest_ckpt(GRPO_V3_VOL, GRPO_V3_VOL))
        (upload_src / "README.md").write_text(card, encoding="utf-8")
        api.upload_folder(
            folder_path=str(upload_src),
            repo_id=GRPO_V3_HUB,
            repo_type="model",
            ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth"],
            commit_message=f"Upload PUBLIC Ministral-3-8B Multi-Corpus GRPO v3 ({num_train_epochs} ep, {elapsed}s)",
        )
        print(f"[grpo_v3] Uploaded cleanly to https://huggingface.co/{GRPO_V3_HUB}", flush=True)

    return {"hub_model_id": GRPO_V3_HUB, "public": True, "elapsed_sec": elapsed, "out_dir": GRPO_V3_VOL}
