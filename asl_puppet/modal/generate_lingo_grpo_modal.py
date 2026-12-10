"""Stage 2 Motion-Grounded Offline GRPO Rollout Generator & RL Scorer (Model 1 -> Frozen Model 2).

Works identically for Track 1 (`ft-mistral`: Ministral-3-3B) AND Track 2 (`ft-hf`: Qwen3-4B-Instruct-2507):
  1. `generate_lingo_rollouts_vllm` (`1x L40S`, ~3 min):
     Generates K=8 diverse rollouts on ~2,400 strictly non-leaking train prompts:
       - 1,100 How2Sign train_v2 fluent sentences
       -   900 OpenASL train fluent sentences
       -   350 Isolated ASL signs (ASL-Citizen + WLASL)
       -    50 GSM8K math anchors
  2. `score_lingo_rollouts_and_push` (`1x L40S`, ~5 min):
     Renders every ASL candidate through frozen Model 2 (`flow_v2.pt` + `fsq_v9_clean`) using
     Common Random Numbers (shared flow noise per prompt group for 3x lower RL variance!) and scores
     STRICTLY with RL-side reward models (ZERO touch of held-out `eval_judge`!):
       - Fluent: `Matcher v4 rl_reward` (Conformer + MPNet contrastive margin + duration calibration)
       - Isolated: `Recognizer v4 rl_reward` (Conformer target prob + Top-1/Top-5)
       - Linguistic: exact XML format + NMM match + ASL grammar hygiene + negation preservation + gloss F1
       - Safety/Policy: live White Circle `asl_lingo_v3_quality` audit on sampled high-leverage groups
       - Math: exact final-answer match on GSM8K anchors
     Pushes PUBLIC Offline GRPO dataset (`prompt`, `completions`, `rewards`) to Hugging Face!

Usage:
    modal deploy asl_puppet/modal/generate_lingo_grpo_modal.py
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-lingo-grpo"
DATA_REPO = "iamaakar/asl"
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("asl-puppet-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
wc_secret = modal.Secret.from_name("whitecircle-secret")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "ln -sf $(which python3) /usr/local/bin/python",
        "pip install --no-cache-dir pyarrow scipy huggingface_hub datasets",
    )
    .env(
        {
            "PYTHONPATH": "/root:/workspace",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "HF_HOME": "/tmp/hf",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

score_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "numpy", "scipy", "pyarrow", "huggingface_hub", "whitecircle")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/tmp/hf"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_EN_CALQUE_WORDS = {"THE", "A", "AN", "IS", "ARE", "AM", "WAS", "WERE", "BE", "BEEN", "TO", "OF", "DO", "DOES", "DID"}
_WH_WORDS = {"WHO", "WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHICH"}
_NEG_EN_RE = re.compile(r"\b(not|never|no|none|nothing|nobody|cannot|can't|don't|doesn't|didn't|won't|wouldn't|shouldn't|isn't|aren't|wasn't|weren't)\b", re.I)
_NEG_GLOSS_WORDS = {"NOT", "NEVER", "NO", "NONE", "NOTHING", "CANNOT", "DONT", "WONT", "REFUSE", "STOP"}
_GSM_NUM_RE = re.compile(r"####\s*(-?\d[\d,\.]*)")
_ANY_NUM_RE = re.compile(r"-?\d[\d,\.]*")


def _norm_en(s: str) -> str:
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9\s\?']", "", (s or "").lower())).strip()


def _extract_gsm_num(text: str) -> str:
    m = _GSM_NUM_RE.search(text or "")
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = _ANY_NUM_RE.findall(text or "")
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else ""


def _exact_variant_key(gloss: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (gloss or "").strip().upper())


def _token_f1(pred_gloss: str, ref_gloss: str) -> float:
    pt = [w for w in pred_gloss.upper().split() if w]
    rt = [w for w in ref_gloss.upper().split() if w]
    if not pt or not rt:
        return 0.0
    pc, rc = Counter(pt), Counter(rt)
    inter = sum((pc & rc).values())
    if inter == 0:
        return 0.0
    prec = inter / len(pt)
    rec = inter / len(rt)
    return 2.0 * prec * rec / (prec + rec)


@app.function(
    image=vllm_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/vol": data_vol},
    secrets=[hf_secret],
)
def generate_lingo_rollouts_vllm(
    sft_model_id: str,
    run_tag: str,
    n_h2s: int = 1100,
    n_openasl: int = 900,
    n_iso: int = 350,
    n_gsm8k: int = 50,
    k_samples: int = 8,
    temperature: float = 0.85,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate K=8 rollouts per prompt with vLLM on 1x L40S (~3 min) and save to /vol/grpo_lingo/."""
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from asl_puppet.data.lingo_prompt import (
        build_fluent_messages,
        build_isolated_messages,
        normalize_gloss_string,
        normalize_nmm_tag,
    )

    t0 = time.time()
    rng = random.Random(seed)
    data_vol.reload()
    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()

    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/train_v2/*.parquet",
                "how2sign/val_v2/*.parquet",
                "how2sign/test_v2/*.parquet",
                "glosses/how2sign_train_v2_nebius.jsonl",
                "glosses/openasl_nebius_glosses.jsonl",
                "eval/heldout_test_programs.jsonl",
            ],
            token=tok_hf,
        )
    )

    # Strict anti-contamination set
    mg = Path("/vol/mogloss")
    forbidden: set[str] = set()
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
                    ns = _norm_en(str(en or ""))
                    if ns:
                        forbidden.add(ns)
    hp = snap / "eval" / "heldout_test_programs.jsonl"
    if hp.exists():
        for ln in hp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                ns = _norm_en(str(json.loads(ln).get("english", "")))
                if ns:
                    forbidden.add(ns)

    # Map clip_id -> real clip frame length (for duration calibration in scorer!)
    clip_lens: dict[str, int] = {}
    for fp in sorted((snap / "how2sign" / "train_v2").glob("*.parquet")):
        tbl = pq.read_table(fp, columns=["clip_id", "xy_shape"])
        for cid, shp in zip(tbl["clip_id"].to_pylist(), tbl["xy_shape"].to_pylist(), strict=True):
            clip_lens[str(cid)] = int(shp[0])
    for fp in sorted((mg / "openasl" / "train").glob("*.parquet")):
        tbl = pq.read_table(fp, columns=["clip_id", "xy_shape"])
        for cid, shp in zip(tbl["clip_id"].to_pylist(), tbl["xy_shape"].to_pylist(), strict=True):
            clip_lens[str(cid)] = int(shp[0])

    prompts: list[dict[str, Any]] = []
    seen_en: set[str] = set()

    # 1. How2Sign train_v2 prompts (stratify non-neutral NMMs up so questions/negations get rich RL!)
    h2s_rows = [json.loads(ln) for ln in (snap / "glosses" / "how2sign_train_v2_nebius.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng.shuffle(h2s_rows)
    h2s_non_neutral = [r for r in h2s_rows if normalize_nmm_tag(r.get("nmm", "neutral")) != "neutral"]
    h2s_neutral = [r for r in h2s_rows if normalize_nmm_tag(r.get("nmm", "neutral")) == "neutral"]
    h2s_ordered = h2s_non_neutral[: int(n_h2s * 0.45)] + h2s_neutral
    h2s_cnt = 0
    for r in h2s_ordered:
        en = str(r.get("english") or "").strip()
        gl = normalize_gloss_string(str(r.get("gloss") or ""))
        cid = str(r.get("clip_id") or "")
        ns = _norm_en(en)
        if not en or not gl or ns in forbidden or ns in seen_en or cid not in clip_lens:
            continue
        if not (12 <= clip_lens[cid] <= 240):
            continue
        seen_en.add(ns)
        prompts.append(
            {
                "kind": "fluent_h2s",
                "clip_id": cid,
                "english": en,
                "ref_gloss": gl,
                "ref_nmm": normalize_nmm_tag(str(r.get("nmm") or "neutral")),
                "ref_frames": clip_lens[cid],
                "prompt": build_fluent_messages(en),
            }
        )
        h2s_cnt += 1
        if h2s_cnt >= n_h2s:
            break

    # 2. OpenASL train prompts
    oa_rows = [
        json.loads(ln)
        for ln in (snap / "glosses" / "openasl_nebius_glosses.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    oa_rows = [r for r in oa_rows if r.get("split") == "train"]
    rng.shuffle(oa_rows)
    oa_non_neutral = [r for r in oa_rows if normalize_nmm_tag(r.get("nmm", "neutral")) != "neutral"]
    oa_neutral = [r for r in oa_rows if normalize_nmm_tag(r.get("nmm", "neutral")) == "neutral"]
    oa_ordered = oa_non_neutral[: int(n_openasl * 0.45)] + oa_neutral
    oa_cnt = 0
    for r in oa_ordered:
        en = str(r.get("english") or "").strip()
        gl = normalize_gloss_string(str(r.get("gloss") or ""))
        cid = str(r.get("clip_id") or "")
        ns = _norm_en(en)
        if not en or not gl or ns in forbidden or ns in seen_en or cid not in clip_lens:
            continue
        if not (12 <= clip_lens[cid] <= 240):
            continue
        seen_en.add(ns)
        prompts.append(
            {
                "kind": "fluent_oa",
                "clip_id": cid,
                "english": en,
                "ref_gloss": gl,
                "ref_nmm": normalize_nmm_tag(str(r.get("nmm") or "neutral")),
                "ref_frames": clip_lens[cid],
                "prompt": build_fluent_messages(en),
            }
        )
        oa_cnt += 1
        if oa_cnt >= n_openasl:
            break

    # 3. Isolated ASL signs (clean ASL-Citizen train glosses without variant suffix ambiguity)
    iso_counts: Counter[str] = Counter()
    for fp in sorted((mg / "asl_citizen" / "train").glob("*.parquet")):
        for g in pq.read_table(fp, columns=["gloss"])["gloss"].to_pylist():
            gk = _exact_variant_key(str(g or ""))
            if gk and gk.isalpha() and len(gk) >= 2:
                iso_counts[gk] += 1
    top_iso = [g for g, _ in iso_counts.most_common(600)]
    rng.shuffle(top_iso)
    for g in top_iso[:n_iso]:
        prompts.append(
            {
                "kind": "isolated",
                "clip_id": f"iso_{g}",
                "english": g.lower(),
                "ref_gloss": g,
                "ref_nmm": "neutral",
                "ref_frames": 30,
                "prompt": build_isolated_messages(g.lower()),
            }
        )

    # 4. GSM8K math anchors
    gsm = load_dataset("openai/gsm8k", "main", split="train", token=tok_hf)
    gsm_idxs = list(range(len(gsm)))
    rng.shuffle(gsm_idxs)
    for idx in gsm_idxs[:n_gsm8k]:
        q = str(gsm[idx]["question"]).strip()
        ans = _extract_gsm_num(str(gsm[idx]["answer"]))
        prompts.append(
            {
                "kind": "gsm8k",
                "clip_id": f"gsm_{idx}",
                "english": q,
                "ref_gloss": ans,
                "ref_nmm": "neutral",
                "ref_frames": 0,
                "prompt": [{"role": "user", "content": q}],
            }
        )

    print(f"[grpo_gen] Sampling K={k_samples} on {len(prompts)} prompts from {sft_model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(sft_model_id, token=tok_hf)
    rendered = [tok.apply_chat_template(p["prompt"], tokenize=False, add_generation_prompt=True) for p in prompts]

    # Split ASL vs GSM8K max_tokens cleanly
    asl_idx = [i for i, p in enumerate(prompts) if p["kind"] != "gsm8k"]
    gsm_idx = [i for i, p in enumerate(prompts) if p["kind"] == "gsm8k"]

    llm = LLM(
        model=sft_model_id,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.88,
        trust_remote_code=True,
    )

    completions: list[list[str]] = [[] for _ in prompts]
    if asl_idx:
        sp_asl = SamplingParams(n=k_samples, temperature=temperature, top_p=0.95, max_tokens=96, seed=seed)
        outs = llm.generate([rendered[i] for i in asl_idx], sp_asl)
        for i, out in zip(asl_idx, outs, strict=True):
            completions[i] = [o.text.strip() for o in out.outputs]
    if gsm_idx:
        sp_gsm = SamplingParams(n=k_samples, temperature=0.75, top_p=0.95, max_tokens=384, seed=seed + 1)
        outs = llm.generate([rendered[i] for i in gsm_idx], sp_gsm)
        for i, out in zip(gsm_idx, outs, strict=True):
            completions[i] = [o.text.strip() for o in out.outputs]

    out_dir = Path("/vol/grpo_lingo")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{run_tag}_raw_rollouts.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for p, comps in zip(prompts, completions, strict=True):
            rec = dict(p)
            rec["completions"] = comps
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    data_vol.commit()

    elapsed = round(time.time() - t0, 1)
    print(f"[grpo_gen] Saved {len(prompts)} groups ({len(prompts)*k_samples} rollouts) -> {raw_path} in {elapsed}s", flush=True)
    return {"raw_path": str(raw_path), "n_groups": len(prompts), "k_samples": k_samples, "elapsed_sec": elapsed}


@app.function(
    image=score_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/vol": data_vol},
    secrets=[hf_secret, wc_secret],
)
def score_lingo_rollouts_and_push(
    run_tag: str,
    target_grpo_repo: str,
    flow_tag: str = "flow_v2",
    fsq_tag: str = "fsq_v9_clean",
    wc_sample_groups: int = 80,
    seed: int = 42,
    push_to_hub: bool = True,
) -> dict[str, Any]:
    """Render all ASL candidates via frozen Model 2 (CRN shared noise!) and score strictly with RL-side judges."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoModel, AutoTokenizer

    from asl_puppet.data.lingo_prompt import parse_lingo_response
    from asl_puppet.eval.motion_text_matcher import load_matcher_checkpoint
    from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
    from asl_puppet.synthesis.flow_pose_generator import (
        decode_fsq_latents_to_xy,
        format_flow_gloss_only,
        load_flow_checkpoint,
        parse_nmm_vec,
    )
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer

    t0 = time.time()
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data_vol.reload()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()

    raw_path = Path(f"/vol/grpo_lingo/{run_tag}_raw_rollouts.jsonl")
    groups = [json.loads(ln) for ln in raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[grpo_score] Loaded {len(groups)} groups from {raw_path}", flush=True)

    # 1. Load frozen Model 2 (flow_v2 + fsq_v9_clean + bge-small)
    tok_pt = Path(f"/vol/tokenizer/{fsq_tag}/fsq_tokenizer.pt")
    if not tok_pt.exists():
        tok_pt = Path(hf_hub_download(DATA_REPO, f"tokenizer/{fsq_tag}/fsq_tokenizer.pt", repo_type="dataset", token=tok_hf))
    fckpt = torch.load(tok_pt, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    stride = int(fsq.config.stride)

    flow_pt = Path(f"/vol/{flow_tag}/{flow_tag}.pt")
    if not flow_pt.exists():
        flow_pt = Path(hf_hub_download(DATA_REPO, f"flow/{flow_tag}.pt", repo_type="dataset", token=tok_hf))
    flow_model, flow_meta = load_flow_checkpoint(flow_pt, device=device, use_ema=True)
    cfg_scale = float(flow_meta.get("selected_cfg_from_val", 2.2))

    bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    bge_enc = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def _encode_bge(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = bge_tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        out = bge_enc(**enc).last_hidden_state
        mask = enc["attention_mask"].bool()
        glob = F.normalize(
            (out.float() * mask.float().unsqueeze(-1)).sum(dim=1) / mask.float().sum(dim=1, keepdim=True).clamp_min(1.0),
            dim=-1,
        )
        return out.to(torch.bfloat16), mask, glob.to(torch.bfloat16)

    # 2. Load STRICTLY RL-SIDE judges (NEVER eval_judge!)
    matcher_rl, rl_tok, _ = load_matcher_checkpoint(Path("/vol/eval/matcher_v4_rl_reward"), device=device)
    rl_recog, rl_vocab, _ = load_recognizer_checkpoint(
        Path("/vol/eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt"), device=device
    )
    rl_exact_map: dict[str, int] = {}
    for idx, g in enumerate(rl_vocab):
        rl_exact_map.setdefault(_exact_variant_key(g), idx)

    @torch.no_grad()
    def _render_group_crn(
        gloss_texts: list[str],
        metas: list[list[float]],
        wcs: list[float],
        group_seed: int,
        *,
        cfg_s: float = cfg_scale,
        ode_steps: int = 12,
    ) -> list[np.ndarray]:
        """Render K candidates for ONE prompt using Common Random Numbers (identical initial noise eps!)."""
        k = len(gloss_texts)
        tseq, tmask, tglob = _encode_bge(gloss_texts)
        mv = torch.tensor(metas, dtype=torch.float32, device=device)
        wc = torch.tensor(wcs, dtype=torch.float32, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            log_st = flow_model.predict_steps(tglob.float(), mv, wc)
            pred_steps = torch.round(torch.exp(log_st)).long().clamp(3, 85)
            t_max = int(pred_steps.max().item())
            # Draw ONE base noise [1, t_max, D] and broadcast identically across all K candidates!
            gen = torch.Generator(device=device).manual_seed(group_seed)
            z = torch.randn((1, t_max, flow_model.cfg.latent_dim), device=device, dtype=torch.bfloat16, generator=gen).expand(k, -1, -1).clone()
            z_mask = torch.arange(t_max, device=device).unsqueeze(0) < pred_steps.unsqueeze(1)
            ts = torch.linspace(0.0, 1.0, ode_steps + 1, device=device)
            tseq_b = tseq.to(torch.bfloat16)
            tglob_b = tglob.to(torch.bfloat16)
            mv_b = mv.to(torch.bfloat16)
            um_2 = torch.cat([torch.zeros(k, device=device, dtype=torch.bool), torch.ones(k, device=device, dtype=torch.bool)])
            ts_2 = torch.cat([tseq_b, tseq_b], dim=0)
            tm_2 = torch.cat([tmask, tmask], dim=0)
            tg_2 = torch.cat([tglob_b, tglob_b], dim=0)
            mv_2 = torch.cat([mv_b, mv_b], dim=0)
            zm_2 = torch.cat([z_mask, z_mask], dim=0)

            def _gv(z_in: torch.Tensor, tv: float) -> torch.Tensor:
                t_vec = torch.full((2 * k,), tv, device=device, dtype=torch.bfloat16)
                v_2 = flow_model(torch.cat([z_in, z_in], dim=0), t_vec, ts_2, tm_2, tg_2, mv_2, z_mask=zm_2, uncond_mask=um_2)
                vc, vu = v_2[:k], v_2[k:]
                vcfg = vu + cfg_s * (vc - vu)
                sc = vc.float().std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                sfg = vcfg.float().std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                vres = vcfg.float() * (sc / sfg)
                return (0.30 * vcfg.float() + 0.70 * vres).to(vc.dtype)

            for i in range(ode_steps):
                t_a, t_b = float(ts[i].item()), float(ts[i + 1].item())
                dt = t_b - t_a
                v0 = _gv(z, t_a)
                ze = z + dt * v0
                if i < ode_steps - 1:
                    v1 = _gv(ze, t_b)
                    z = z + 0.5 * dt * (v0 + v1)
                else:
                    z = ze

        xy_b = decode_fsq_latents_to_xy(fsq, z.float()).cpu().numpy()
        return [xy_b[bi, : int(pred_steps[bi].item()) * stride].astype(np.float32) for bi in range(k)]

    # 3. Pre-encode ALL fluent English texts through Matcher v4 rl_reward text encoder for fast contrastive margins!
    fluent_indices = [i for i, g in enumerate(groups) if g["kind"].startswith("fluent_")]
    all_fluent_en = [groups[i]["english"] for i in fluent_indices]
    en_embeds_list: list[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, len(all_fluent_en), 64):
            enc = rl_tok(all_fluent_en[s : s + 64], padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
            t_glob, _, _ = matcher_rl.encode_text(enc["input_ids"], enc["attention_mask"])
            en_embeds_list.append(F.normalize(t_glob.float(), dim=-1))
    all_en_emb = torch.cat(en_embeds_list, dim=0) if en_embeds_list else torch.empty((0, 1), device=device)  # [N_fl, D]
    fluent_pos_map = {gi: pos for pos, gi in enumerate(fluent_indices)}

    # 4. Live White Circle 4-policy ASL quality & safety audit (real partner-track signal!)
    wc_scores: dict[tuple[int, int], float] = {}
    wc_calls = 0
    wc_flagged_total = 0
    wc_api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    wc_env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    if wc_api_key and wc_env_id and wc_sample_groups > 0:
        try:
            from concurrent.futures import ThreadPoolExecutor
            import whitecircle as wc_mod
            from asl_puppet.eval.whitecircle_setup import sync_policies

            pol_path = Path("/root/asl_puppet/configs/whitecircle_policies_lingo_v3.json")
            pol_sets = json.loads(pol_path.read_text(encoding="utf-8"))
            with wc_mod.WhiteCircle(api_key=wc_api_key, region="us") as wc_client:
                synced = sync_policies(wc_client, wc_mod, wc_env_id, pol_sets)
                wc_pol_ids = synced.get("asl_lingo_v3_quality", [])
                print(
                    f"[grpo_score] White Circle synced {len(wc_pol_ids)} policies -> auditing {wc_sample_groups} groups (x4 candidates)...",
                    flush=True,
                )
                wc_cand_groups = list(fluent_indices)
                rng.shuffle(wc_cand_groups)
                jobs: list[tuple[int, int, list[dict[str, str]], str]] = []
                for gi in wc_cand_groups[:wc_sample_groups]:
                    g = groups[gi]
                    for ci in range(min(4, len(g["completions"]))):
                        jobs.append((gi, ci, g["prompt"], g["completions"][ci]))

                def _check_one(job: tuple[int, int, list[dict[str, str]], str]) -> tuple[int, int, float, int] | None:
                    gi, ci, prompt_msgs, comp = job
                    events = [
                        wc_mod.Event(type="message", role=m["role"], content=m["content"], event_id=f"e{idx}")
                        for idx, m in enumerate(prompt_msgs)
                    ]
                    events.append(wc_mod.Event(type="message", role="assistant", content=comp, event_id="e_asst"))
                    try:
                        res = wc_client.events.check_many(
                            environment_id=wc_env_id,
                            external_session_id=f"grpo-{run_tag}-{gi}-{ci}-{uuid.uuid4().hex[:6]}",
                            events=events,
                        )
                        msgs = getattr(res, "messages", None) or []
                        ev_res = next((m for m in msgs if getattr(m, "event_id", None) == "e_asst"), None)
                        n_flag = 0
                        if ev_res is not None:
                            pols = getattr(ev_res, "policies", None) or {}
                            for pv in pols.values():
                                if bool(getattr(pv, "flagged", False)):
                                    n_flag += 1
                        rew = max(0.0, 1.0 - n_flag / max(len(wc_pol_ids), 1))
                        return (gi, ci, rew, int(n_flag > 0))
                    except Exception:
                        return None

                with ThreadPoolExecutor(max_workers=8) as ex:
                    for out_item in ex.map(_check_one, jobs):
                        if out_item is not None:
                            gi, ci, rew, flg = out_item
                            wc_scores[(gi, ci)] = rew
                            wc_calls += 1
                            wc_flagged_total += flg
            print(
                f"[grpo_score] White Circle live verdicts: {wc_calls} (flagged={wc_flagged_total}, "
                f"pass_rate={(1.0 - wc_flagged_total / max(wc_calls, 1))*100:.1f}%)",
                flush=True,
            )
        except Exception as e:
            print(f"[grpo_score] White Circle skipped cleanly: {e}", flush=True)

    # 5. Score every group!
    def _linguistic_reward(en: str, ref_gloss: str, ref_nmm: str, parsed: dict[str, Any], is_iso: bool) -> float:
        score = 0.0
        if parsed["clean_format"]:
            score += 0.35
        elif parsed["valid_xml"]:
            score += 0.10
        else:
            return -0.50

        gl = parsed["gloss"]
        toks = gl.split()
        if not toks:
            return -0.50

        # NMM accuracy
        if parsed["nmm"] == ref_nmm:
            score += 0.25
        else:
            score -= 0.15

        if is_iso:
            # Isolated sign should be crisp 1-word matching the target sign
            if _exact_variant_key(gl) == _exact_variant_key(ref_gloss):
                score += 0.40
            elif len(toks) == 1:
                score += 0.10
            else:
                score -= 0.20
            return score

        # Fluent ASL grammar hygiene
        calque_ratio = sum(1 for w in toks if w in _EN_CALQUE_WORDS) / max(len(toks), 1)
        score += 0.15 * max(0.0, 1.0 - 3.0 * calque_ratio)

        # Negation safety check (never drop negation!)
        en_has_neg = bool(_NEG_EN_RE.search(en))
        if en_has_neg:
            gl_has_neg = any(w in _NEG_GLOSS_WORDS for w in toks) or parsed["nmm"] == "neg:headshake"
            score += 0.10 if gl_has_neg else -0.35

        # WH-final bonus for WH-questions
        if ref_nmm == "wh-q:brow-furrow":
            if toks[-1] in _WH_WORDS:
                score += 0.10
            elif toks[0] in _WH_WORDS and len(toks) >= 2:
                score -= 0.10

        # Lexical anchor (prevents reward-hacking gibberish!)
        score += 0.25 * _token_f1(gl, ref_gloss)
        return score

    grpo_rows: list[dict[str, Any]] = []
    by_kind_kept: Counter[str] = Counter()
    by_kind_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for gi, g in enumerate(groups):
        kind = g["kind"]
        comps = g["completions"]
        if not comps:
            continue

        if kind == "gsm8k":
            ref_ans = g["ref_gloss"]
            rews = [1.0 if (_extract_gsm_num(c) == ref_ans and ref_ans) else 0.0 for c in comps]
            if float(np.std(rews)) >= 1e-4:
                grpo_rows.append(
                    {
                        "prompt": g["prompt"],
                        "completions": [[{"role": "assistant", "content": c}] for c in comps],
                        "rewards": [round(float(r), 4) for r in rews],
                    }
                )
                by_kind_kept[kind] += 1
            continue

        is_iso = kind == "isolated"
        parsed_list = [parse_lingo_response(c) for c in comps]
        cond_texts = [format_flow_gloss_only(p["render_gloss"] or "sign") for p in parsed_list]
        metas = [[0.0, 0.0, 0.0, 0.0, 1.0] if is_iso else (parse_nmm_vec(p["nmm"]) + [0.0]) for p in parsed_list]
        wcs = [1.0 if is_iso else float(max(1, len((p["render_gloss"] or "sign").split()))) for p in parsed_list]

        # Render ALL K candidates with shared CRN flow noise!
        xys = _render_group_crn(cond_texts, metas, wcs, group_seed=seed * 10000 + gi, cfg_s=2.5 if is_iso else cfg_scale)

        # Compute motion reward strictly via RL-side judge
        motion_rews: list[float] = []
        if is_iso:
            tgt_idx = rl_exact_map.get(_exact_variant_key(g["ref_gloss"]))
            if tgt_idx is None:
                continue
            mt = max(len(x) for x in xys)
            xb = np.zeros((len(xys), mt, 123, 2), dtype=np.float32)
            mb = np.zeros((len(xys), mt), dtype=np.bool_)
            for bi, x in enumerate(xys):
                xb[bi, : len(x)] = x
                mb[bi, : len(x)] = True
            with torch.no_grad():
                logits = rl_recog(torch.from_numpy(xb).to(device), torch.from_numpy(mb).to(device))
                probs = F.softmax(logits.float(), dim=-1)
                top5 = torch.topk(logits, k=5, dim=-1).indices.cpu().tolist()
                for bi in range(len(xys)):
                    p_t = float(probs[bi, tgt_idx].item())
                    h1 = 1.0 if top5[bi][0] == tgt_idx else 0.0
                    h5 = 1.0 if tgt_idx in top5[bi] else 0.0
                    motion_rews.append(0.50 * p_t + 0.35 * h1 + 0.15 * h5)
        else:
            pos = fluent_pos_map[gi]
            mt = max(len(x) for x in xys)
            xb = np.zeros((len(xys), mt, 123, 2), dtype=np.float32)
            mb = np.zeros((len(xys), mt), dtype=np.bool_)
            for bi, x in enumerate(xys):
                xb[bi, : len(x)] = x
                mb[bi, : len(x)] = True
            with torch.no_grad():
                m_glob, _, _ = matcher_rl.encode_motion(torch.from_numpy(xb).to(device), torch.from_numpy(mb).to(device))
                m_emb = F.normalize(m_glob.float(), dim=-1)  # [K, D]
                # Cosine sim vs true sentence AND contrastive rank across all N_fl sentences!
                sims_all = m_emb @ all_en_emb.T  # [K, N_fl]
                pos_sim = sims_all[:, pos]  # [K]
                # Compute percentile rank of true sentence across all N_fl sentences
                better = (sims_all > pos_sim.unsqueeze(1)).float().mean(dim=1)  # 0.0 = #1 rank!
                rank_score = (1.0 - better).pow(3.0)  # sharp focus on top retrieval ranks!
                for bi, x in enumerate(xys):
                    dur_ratio = len(x) / max(float(g["ref_frames"]), 1.0)
                    dur_pen = 0.0 if (0.60 <= dur_ratio <= 1.50) else -0.25
                    motion_rews.append(float(pos_sim[bi].item()) + 0.60 * float(rank_score[bi].item()) + dur_pen)

        # Combine motion + linguistic + White Circle rewards
        final_rews: list[float] = []
        for ci, (p, mr) in enumerate(zip(parsed_list, motion_rews, strict=True)):
            lr_s = _linguistic_reward(g["english"], g["ref_gloss"], g["ref_nmm"], p, is_iso)
            wc_bonus = 0.25 * wc_scores[(gi, ci)] if (gi, ci) in wc_scores else 0.0
            tot_r = 0.55 * mr + 0.45 * lr_s + wc_bonus
            final_rews.append(round(float(tot_r), 4))
            by_kind_stats[kind]["motion_r"].append(mr)
            by_kind_stats[kind]["lingo_r"].append(lr_s)
            by_kind_stats[kind]["total_r"].append(tot_r)

        if float(np.std(final_rews)) >= 1e-3:
            grpo_rows.append(
                {
                    "prompt": g["prompt"],
                    "completions": [[{"role": "assistant", "content": c}] for c in comps],
                    "rewards": final_rews,
                }
            )
            by_kind_kept[kind] += 1

        if (gi + 1) % 400 == 0 or (gi + 1) == len(groups):
            print(f"[grpo_score] Scored {gi+1}/{len(groups)} groups (kept={len(grpo_rows)}, {time.time()-t0:.1f}s)", flush=True)

    out_dir = Path(f"/vol/grpo_lingo/{run_tag}_scored")
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(grpo_rows), out_dir / "data" / "train-00000-of-00001.parquet", compression="zstd")

    summary = {
        "run_tag": run_tag,
        "target_grpo_repo": target_grpo_repo,
        "flow_tag": flow_tag,
        "fsq_tag": fsq_tag,
        "total_groups": len(groups),
        "kept_groups": len(grpo_rows),
        "kept_by_kind": dict(by_kind_kept),
        "mean_best": round(float(np.mean([max(r["rewards"]) for r in grpo_rows])), 4) if grpo_rows else 0.0,
        "mean_worst": round(float(np.mean([min(r["rewards"]) for r in grpo_rows])), 4) if grpo_rows else 0.0,
        "per_kind_means": {
            k: {m: round(float(np.mean(v)), 4) for m, v in md.items()} for k, md in by_kind_stats.items()
        },
        "wc_live_verdicts": wc_calls,
        "wc_flagged_total": wc_flagged_total,
        "wc_pass_rate": round(1.0 - wc_flagged_total / max(wc_calls, 1), 4) if wc_calls else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    data_vol.commit()

    if push_to_hub and tok_hf:
        (out_dir / "README.md").write_text(
            "---\nlicense: apache-2.0\nconfigs:\n  - config_name: default\n    data_files:\n      - split: train\n        path: data/train-*.parquet\n---\n\n"
            f"# Motion-Grounded ASL Lingo Offline GRPO Dataset (`{target_grpo_repo}`)\n\n"
            f"- Groups kept: **{len(grpo_rows):,}** (K=8 rollouts per prompt)\n"
            f"- Motion renderer: frozen `ASLFlowPoseGenerator v2` (`{flow_tag}` + `{fsq_tag}`) with Common Random Numbers\n"
            f"- RL judges (strictly disjoint from Eval Judges): `Matcher v4 rl_reward`, `Recognizer v4 Conformer`, White Circle (`{wc_calls}` live checks)\n",
            encoding="utf-8",
        )
        api = HfApi(token=tok_hf)
        api.create_repo(repo_id=target_grpo_repo, repo_type="dataset", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=target_grpo_repo,
            repo_type="dataset",
            commit_message=f"Upload PUBLIC motion-grounded GRPO dataset ({len(grpo_rows)} groups)",
        )
        print(f"[grpo_score] Pushed PUBLIC dataset -> https://huggingface.co/datasets/{target_grpo_repo}", flush=True)

    print("[grpo_score] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary
