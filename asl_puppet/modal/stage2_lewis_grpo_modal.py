"""Modal end-to-end Stage-1 v2 SFT + Stage-2 Lewis Signaling-Game Offline GRPO pipeline (`am13480`).

Replaces DTW-to-single-reference (which mathematically collapsed to chest-height waving with R@1 = 1/30)
with a **Lewis Signaling Game**:
  - Speaker: `Ministral-3-8B` emitting Sign-Interleaved `<asl_program>` + `<sign gloss="..." plan="..."> [motion] </sign>`
  - Listener: Independent frozen ASL-Citizen Sign Recognizer trained ONLY on real human poses
  - Reward: `P_listener(true_gloss | decoded_motion)` + rank bonus + phonological plan adherence +
    contrastive centered wrist margin (unmatched - matched) + physical NMM amplitude + clean stop +
    live White Circle 5-policy ASL Quality verdicts!

Functions:
  1. `run_stage1_v2_sft` (4x H200 or 2x H200, untouched Halo 1.3.0 SFT) -> `iamaakar/ministral3-8b-asl-sft-v2`
  2. `eval_intelligibility_modal` (1x H200, runs `eval_intelligibility.py` on Base / SFT-v2 / Lewis-GRPO)
  3. `generate_lewis_rollouts_vllm` (1x H200, vLLM K=8 rollouts across isolated + sentence prompts)
  4. `score_lewis_and_push_grpo` (1x L4, independent Recognizer + Plan + Contrastive + NMM + White Circle)
  5. `run_stage2_lewis_grpo` (2x H200, untouched Halo 1.3.0 Offline GRPO) -> `iamaakar/ministral3-8b-asl-lewis-grpo`
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-lewis-v2"
DATA_REPO = "iamaakar/asl"
SFT_V2_DATA_REPO = "iamaakar/asl-puppet-sft-v2"
GRPO_LEWIS_DATA_REPO = "iamaakar/asl-puppet-grpo-lewis"
SFT_V2_CKPT_VOL = "/mnt/halo/checkpoints/sft-v2-ministral3-8b-asl-interleaved"
GRPO_LEWIS_CKPT_VOL = "/mnt/halo/checkpoints/grpo-lewis-ministral3-8b-asl"
SFT_V2_HUB_MODEL = "iamaakar/ministral3-8b-asl-sft-v2"
GRPO_LEWIS_HUB_MODEL = "iamaakar/ministral3-8b-asl-lewis-grpo"

app = modal.App(APP_NAME)
halo_vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
data_vol = modal.Volume.from_name("asl-puppet-data", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
wc_secret = modal.Secret.from_name("whitecircle-secret")

_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]
_SFT_V2_CFG = _REPO_ASL_PUPPET / "configs" / "sft_ministral3_8b_asl_v2.yaml"
_GRPO_LEWIS_CFG = _REPO_ASL_PUPPET / "configs" / "offline_grpo_ministral3_8b_lewis.yaml"

# Reuse cached Halo 1.3.0 Hopper image layer from existing Modal builds
halo_train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/root:/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
            "TMPDIR": "/tmp",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
    .add_local_file(str(_SFT_V2_CFG), remote_path="/root/sft_ministral3_8b_asl_v2.yaml")
    .add_local_file(str(_GRPO_LEWIS_CFG), remote_path="/root/offline_grpo_ministral3_8b_lewis.yaml")
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "ln -sf $(which python3) /usr/local/bin/python",
        "pip install --no-cache-dir pyarrow huggingface_hub",
    )
    .env(
        {
            "PYTHONPATH": "/root:/workspace",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
            "TMPDIR": "/tmp",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "VLLM_USE_V2_MODEL_RUNNER": "0",
        }
    )
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

score_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "numpy", "scipy", "pyarrow", "huggingface_hub", "whitecircle")
    .env({"PYTHONPATH": "/root", "HF_HOME": "/tmp/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)


def _get_hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")
    return tok


@app.function(
    image=halo_train_image,
    gpu="H200:4",
    volumes={"/mnt/halo": halo_vol},
    secrets=[hf_secret],
    timeout=6 * 3600,
    retries=modal.Retries(max_retries=5, initial_delay=15.0),
)
def run_stage1_v2_sft(
    num_train_epochs: float = 3.0,
    learning_rate: float = 2.5e-5,
    push_to_hub: bool = True,
) -> dict[str, Any]:
    """Run untouched Halo 1.3.0 SFT on Sign-Interleaved `iamaakar/asl-puppet-sft-v2` (nonpreemptible 4x H200, ~1.9h)."""
    import threading
    from huggingface_hub import HfApi

    halo_vol.reload()
    token = _get_hf_token()
    if push_to_hub:
        HfApi(token=token).create_repo(repo_id=SFT_V2_HUB_MODEL, repo_type="model", private=True, exist_ok=True)

    cmd = [
        "halo",
        "launch",
        "sft",
        "/root/sft_ministral3_8b_asl_v2.yaml",
        "-n",
        "4",
        "--",
        f"--output_dir={SFT_V2_CKPT_VOL}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        "--gradient_accumulation_steps=4",
        "--save_steps=100",
        "--save_only_model=false",
        "--save_total_limit=1",
        "--report_to=none",
    ]
    # Auto-resume ONLY if a full checkpoint (with optimizer state) exists from a prior interrupted run
    ckpt_root = Path(SFT_V2_CKPT_VOL)
    if ckpt_root.exists():
        resumable = sorted(
            [
                p
                for p in ckpt_root.iterdir()
                if p.is_dir() and p.name.startswith("checkpoint-") and any(p.rglob("*optim*"))
            ],
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
        )
        if resumable:
            cmd.append(f"--resume_from_checkpoint={resumable[-1]}")
        else:
            # Clear stale/partial non-resumable output dir so Halo's empty-dir check passes cleanly
            shutil.rmtree(ckpt_root, ignore_errors=True)
            halo_vol.commit()
    if push_to_hub:
        cmd.extend([f"--push_to_hub=true", f"--hub_model_id={SFT_V2_HUB_MODEL}", "--hub_private_repo=true"])

    stop_evt = threading.Event()

    def _periodic_commit() -> None:
        while not stop_evt.wait(300.0):
            try:
                halo_vol.commit()
            except Exception:
                pass

    committer = threading.Thread(target=_periodic_commit, daemon=True)
    committer.start()

    os.chdir("/workspace")
    print(f"[sft_v2_train] Launching: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, check=False)
    finally:
        stop_evt.set()
        halo_vol.commit()
    elapsed = round(time.time() - t0, 1)
    if proc.returncode != 0:
        raise RuntimeError(f"Halo Stage-1 v2 SFT failed with code {proc.returncode} after {elapsed}s")

    if push_to_hub:
        run_log = Path(SFT_V2_CKPT_VOL) / "log" / "run.log"
        if run_log.exists():
            HfApi(token=token).upload_file(
                path_or_fileobj=str(run_log),
                path_in_repo="halo_sft_v2_run.log",
                repo_id=SFT_V2_HUB_MODEL,
                repo_type="model",
                commit_message="Upload Halo Stage-1 v2 SFT run.log",
            )
    return {"returncode": 0, "elapsed_sec": elapsed, "output_dir": SFT_V2_CKPT_VOL, "hub_model_id": SFT_V2_HUB_MODEL}


@app.function(
    image=halo_train_image,
    gpu="H200",
    volumes={"/mnt/halo": halo_vol},
    secrets=[hf_secret],
    timeout=3600,
)
def eval_intelligibility_modal(
    model_path: str,
    tag: str,
    tokenizer_repo_path: str = "tokenizer/fsq_v6_full/fsq_tokenizer.pt",
    seed: int = 42,
    temperature: float = 0.4,
    n_isolated: int = 150,
    n_sentences: int = 128,
    n_reverse: int = 100,
    run_lookup_baseline: bool = False,
    lookup_only: bool = False,
) -> dict[str, Any]:
    """Run un-gameable Sign-Intelligibility eval inside stock Halo 1.3.0 image and upload results."""
    from huggingface_hub import HfApi

    halo_vol.reload()
    out_dir = Path(f"/tmp/eval_intel_{tag}_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "/root/asl_puppet/eval/eval_intelligibility.py",
        "--model",
        model_path,
        "--hf-data-repo",
        DATA_REPO,
        "--tokenizer-repo-path",
        tokenizer_repo_path,
        "--backend",
        "hf",
        "--batch-size",
        "32",
        "--n-isolated",
        str(n_isolated),
        "--n-sentences",
        str(n_sentences),
        "--n-reverse",
        str(n_reverse),
        "--temperature",
        str(temperature),
        "--seed",
        str(seed),
        "--output-dir",
        str(out_dir),
    ]
    if run_lookup_baseline:
        cmd.append("--run-lookup-baseline")
    if lookup_only:
        cmd.append("--lookup-only")
    subprocess.run(cmd, check=True)
    summary = json.loads((out_dir / "intelligibility_summary.json").read_text(encoding="utf-8"))
    HfApi(token=_get_hf_token()).upload_folder(
        folder_path=str(out_dir),
        path_in_repo=f"eval/{tag}_s{seed}",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload Sign-Intelligibility eval ({tag}, seed={seed}, headline={summary['headline_sign_intelligibility']})",
    )
    return summary


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/mnt/halo": halo_vol, "/vol": data_vol},
    secrets=[hf_secret],
)
def generate_lewis_rollouts_vllm(
    n_isolated_prompts: int = 350,
    n_sentence_prompts: int = 350,
    n_reverse_prompts: int = 250,
    k_per_prompt: int = 8,
    tokenizer_tag: str = "fsq_v6_full",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate K=8 rollouts per prompt via vLLM on 1x H200 for Lewis Signaling-Game Offline GRPO.

    Covers all 3 locked v5 pillars (Isolated Production across full 2,731 lexicon, Multi-Sign Sentences
    strictly deduped against eval sets via exact + Jaccard>=0.75, and Reverse Sign Reading on `train` signers only!).
    """
    import re
    from collections import defaultdict
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from asl_puppet.data.convert_asl_citizen import extract_phonological_plan
    from asl_puppet.eval.eval_intelligibility import prompt_fluent_sentence, prompt_isolated_sign, prompt_reverse_read
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    rng = random.Random(seed)
    tok_hf = _get_hf_token()
    halo_vol.reload()
    data_vol.reload()

    # Download recognizers (500 + 2731), Nebius train programs, FSQ v6, and held-out eval texts for strict Jaccard>=0.75 dedup
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                f"tokenizer/{tokenizer_tag}/fsq_tokenizer.pt",
                "eval/asl_citizen_recognizer_v2_k500/asl_citizen_recognizer.pt",
                "eval/asl_citizen_recognizer_v3_k2731/asl_citizen_recognizer.pt",
                "glosses/nebius_asl_programs_train_10k.jsonl",
                "how2sign/train_v2/*.parquet",
                "how2sign/val_v2/*.parquet",
                "how2sign/test_v2/*.parquet",
                "eval/heldout_test_programs.jsonl",
            ],
            token=tok_hf,
        )
    )

    def _norm_en(s: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\?']", "", (s or "").lower())).strip()

    forbidden: set[str] = set()
    forb_sets: list[set[str]] = []
    for sp_dir in (snap / "how2sign" / "val_v2", snap / "how2sign" / "test_v2"):
        for c in load_parquet_clips([str(sp_dir)]):
            ns = _norm_en(c.get("english", ""))
            if ns and ns not in forbidden:
                forbidden.add(ns)
                ts = set(ns.split())
                if len(ts) >= 3:
                    forb_sets.append(ts)
    hp = snap / "eval" / "heldout_test_programs.jsonl"
    if hp.exists():
        for line in hp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ns = _norm_en(json.loads(line).get("english", ""))
                if ns and ns not in forbidden:
                    forbidden.add(ns)
                    ts = set(ns.split())
                    if len(ts) >= 3:
                        forb_sets.append(ts)
    inv_idx: dict[str, list[int]] = defaultdict(list)
    for ei, ts in enumerate(forb_sets):
        for w in ts:
            inv_idx[w].append(ei)

    def _is_contaminated(en: str) -> bool:
        ns = _norm_en(en)
        if not ns or ns in forbidden:
            return True
        ts = set(ns.split())
        if len(ts) < 3:
            return False
        cc: dict[int, int] = defaultdict(int)
        for w in ts:
            for ei in inv_idx.get(w, ()):
                cc[ei] += 1
        return any((inter / (len(ts) + len(forb_sets[ei]) - inter)) >= 0.75 for ei, inter in cc.items())

    vocab_500: list[str] = torch.load(
        snap / "eval" / "asl_citizen_recognizer_v2_k500" / "asl_citizen_recognizer.pt", map_location="cpu", weights_only=False
    )["vocab"]
    vocab_full: list[str] = torch.load(
        snap / "eval" / "asl_citizen_recognizer_v3_k2731" / "asl_citizen_recognizer.pt", map_location="cpu", weights_only=False
    )["vocab"]

    # Isolated prompts: 60% Top-500 + 40% long-tail 501..2731 so GRPO sharpens full-lexicon motor precision
    v500_set = set(vocab_500)
    tail_glosses = [g for g in vocab_full if g not in v500_set]
    rng.shuffle(vocab_500)
    rng.shuffle(tail_glosses)
    n_head = min(int(n_isolated_prompts * 0.60), len(vocab_500))
    iso_selected = vocab_500[:n_head] + tail_glosses[: n_isolated_prompts - n_head]

    # Fluent continuous sentence prompts drawn from real How2Sign train_v2 (strictly deduped via exact + Jaccard>=0.75!)
    h2s_tr = [
        c for c in load_parquet_clips([str(snap / "how2sign" / "train_v2")])
        if (c.get("english") or "").strip() and len(c["xy"]) <= 180 and not _is_contaminated(c["english"])
    ]
    rng.shuffle(h2s_tr)
    sent_selected = [{"english": c["english"].strip()} for c in h2s_tr[:n_sentence_prompts]]

    # Reverse Sign Reading prompts strictly from `asl_citizen/train` signers (0 val/test signers!)
    rev_items: list[dict[str, Any]] = []
    if n_reverse_prompts > 0:
        fckpt = torch.load(snap / "tokenizer" / tokenizer_tag / "fsq_tokenizer.pt", map_location="cpu", weights_only=False)
        fsq_cpu = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).eval()
        fsq_cpu.load_state_dict(fckpt["state_dict"])
        cit_train = load_parquet_clips(["/vol/asl_citizen/train"])
        rng.shuffle(cit_train)
        for c in cit_train:
            g = normalize_gloss_key(c.get("gloss", ""))
            if not g or len(c["xy"]) < 8 or len(c["xy"]) > 54:
                continue
            codes = fsq_cpu.encode_clip(c["xy"])
            step_toks = fsq_cpu.codes_to_step_tokens(codes)
            if len(step_toks) < 2:
                continue
            plan_str = extract_phonological_plan(c["xy"])["plan"]
            rev_items.append(
                {
                    "kind": "reverse",
                    "target_gloss": g,
                    "clean_gloss": g,
                    "target_plan": plan_str,
                    "english": g.lower(),
                    "ref_nmm_types": [],
                    "prompt": prompt_reverse_read(f"<motion> {' '.join(step_toks)} </motion>"),
                }
            )
            if len(rev_items) >= n_reverse_prompts:
                break
        del fsq_cpu, cit_train

    items: list[dict[str, Any]] = []
    for g in iso_selected:
        clean_g = normalize_gloss_key(g)
        items.append(
            {
                "kind": "isolated",
                "target_gloss": g.upper(),
                "clean_gloss": clean_g,
                "english": clean_g.lower(),
                "ref_nmm_types": [],
                "prompt": prompt_isolated_sign(clean_g),
            }
        )
    for r in sent_selected:
        items.append(
            {
                "kind": "sentence",
                "target_gloss": "",
                "clean_gloss": "",
                "english": r["english"],
                "ref_nmm_types": [],
                "prompt": prompt_fluent_sentence(r["english"]),
            }
        )
    items.extend(rev_items)

    # Stage checkpoint to local NVMe so safetensors mmap never stalls on FUSE
    local_dir = Path("/tmp/sft_v2_model")
    if local_dir.exists():
        shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(SFT_V2_CKPT_VOL).iterdir()):
        if f.is_file():
            shutil.copy2(f, local_dir / f.name)

    tokenizer = AutoTokenizer.from_pretrained(str(local_dir), trust_remote_code=True)
    rendered = [tokenizer.apply_chat_template(it["prompt"], tokenize=False, add_generation_prompt=True) for it in items]

    llm = LLM(
        model=str(local_dir),
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0},
        trust_remote_code=True,
    )

    sp_lo = SamplingParams(n=k_per_prompt // 2, temperature=0.65, top_p=0.92, max_tokens=950, seed=seed)
    sp_hi = SamplingParams(n=k_per_prompt - k_per_prompt // 2, temperature=0.95, top_p=0.95, max_tokens=950, seed=seed + 999)

    outs_a = llm.generate(rendered, sp_lo, use_tqdm=False)
    outs_b = llm.generate(rendered, sp_hi, use_tqdm=False)

    out_dir = Path("/mnt/halo/grpo_lewis")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rollouts_lewis_raw.jsonl"
    with out_path.open("w", encoding="utf-8") as fout:
        for it, oa, ob in zip(items, outs_a, outs_b, strict=True):
            comps = [o.text for o in oa.outputs] + [o.text for o in ob.outputs]
            fout.write(json.dumps({**it, "completions": comps}) + "\n")
    halo_vol.commit()
    return {"num_prompts": len(items), "k": k_per_prompt, "elapsed_sec": round(time.time() - t0, 1), "path": str(out_path)}


@app.function(
    image=score_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=7200,
    volumes={"/mnt/halo": halo_vol, "/vol": data_vol},
    secrets=[hf_secret, wc_secret],
)
def score_lewis_and_push_grpo(
    tokenizer_tag: str = "fsq_v6_full",
    wc_budget: int = 1000,
    wc_weight: float = 0.20,
    min_reward_spread: float = 0.08,
) -> dict[str, Any]:
    """Score K=8 rollouts with Lewis Signaling Game (frozen ASL-Citizen Recognizer) + Plan + NMM + White Circle."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import whitecircle as wc
    from huggingface_hub import HfApi, snapshot_download

    from asl_puppet.eval.eval_intelligibility import score_plan_adherence
    from asl_puppet.eval.motion_text_matcher import (
        expected_frames_for_english,
        load_matcher_checkpoint,
        score_contrastive_length_matched_reward,
    )
    from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer

    t0 = time.time()
    halo_vol.reload()
    data_vol.reload()
    tok = _get_hf_token()
    device = torch.device("cuda")

    raw_rows = [
        json.loads(l)
        for l in Path("/mnt/halo/grpo_lewis/rollouts_lewis_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                f"tokenizer/{tokenizer_tag}/fsq_tokenizer.pt",
                "eval/asl_citizen_recognizer_v2_k500/asl_citizen_recognizer.pt",
                "eval/asl_citizen_recognizer_v3_k2731/asl_citizen_recognizer.pt",
                "eval/matcher_v2_rl_reward/*",
                "eval/matcher_v2_rl_reward/text_tokenizer/*",
            ],
            token=tok,
        )
    )
    fckpt = torch.load(snap / "tokenizer" / tokenizer_tag / "fsq_tokenizer.pt", map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    # Dual independent frozen Listeners: V2 K=500 (76.5% unseen-test Top-1) + V3 K=2731 (full 2,731-sign coverage!)
    recog_500, vocab_500, _ = load_recognizer_checkpoint(
        snap / "eval" / "asl_citizen_recognizer_v2_k500" / "asl_citizen_recognizer.pt", device=device
    )
    recog_full, vocab_full, _ = load_recognizer_checkpoint(
        snap / "eval" / "asl_citizen_recognizer_v3_k2731" / "asl_citizen_recognizer.pt", device=device
    )
    g2i_500 = {g.upper(): i for i, g in enumerate(vocab_500)}
    norm2i_500 = {normalize_gloss_key(g): i for i, g in enumerate(vocab_500)}
    g2i_full = {g.upper(): i for i, g in enumerate(vocab_full)}
    norm2i_full = {normalize_gloss_key(g): i for i, g in enumerate(vocab_full)}
    recog_norm_set = set(norm2i_full.keys())

    @torch.no_grad()
    def _score_one_listener(model: torch.nn.Module, xy: np.ndarray, tid: int, n_cls: int) -> float:
        t_len = min(len(xy), 48)
        arr = np.zeros((1, 48, 123, 2), dtype=np.float32)
        msk = np.zeros((1, 48), dtype=np.bool_)
        arr[0, :t_len] = xy[:t_len]
        msk[0, :t_len] = True
        logits = model(torch.from_numpy(arr).to(device), torch.from_numpy(msk).to(device))[0]
        probs = torch.softmax(logits, dim=-1)
        logp = torch.log_softmax(logits, dim=-1)
        p_t = float(probs[tid].item())
        lp_norm = float(np.clip((logp[tid].item() + 10.0) / 10.0, 0.0, 1.0))
        top10 = logits.topk(min(10, n_cls)).indices.cpu().tolist()
        rank_bonus = 1.0 if tid == top10[0] else (0.65 if tid in top10[:5] else (0.35 if tid in top10 else 0.0))
        return float(0.45 * p_t + 0.35 * rank_bonus + 0.20 * lp_norm)

    def _lewis_sign_score(xy: np.ndarray, gloss: str) -> float:
        """Mutual-information Lewis signaling score in [0, 1] using V2 K=500 + V3 K=2731 ensemble."""
        if len(xy) < 3:
            return 0.0
        gu = gloss.upper().strip()
        nk = normalize_gloss_key(gu)
        tid_500 = g2i_500.get(gu, norm2i_500.get(nk))
        tid_full = g2i_full.get(gu, norm2i_full.get(nk))
        scores = []
        if tid_500 is not None:
            scores.append(_score_one_listener(recog_500, xy, tid_500, len(vocab_500)))
        if tid_full is not None:
            scores.append(_score_one_listener(recog_full, xy, tid_full, len(vocab_full)))
        return float(np.mean(scores)) if scores else 0.0

    # Disjoint Continuous Fluent ASL Matcher v2 RL Reward (Half A video_ids, DilatedResNet + MiniLM)
    matcher_rl, matcher_rl_tok, _ = load_matcher_checkpoint(snap / "eval" / "matcher_v2_rl_reward", device=device)
    sent_recs_only = [r for r in raw_rows if r["kind"] == "sentence"]
    sent_texts_pool = [r["english"] for r in sent_recs_only]
    pool_exp_lens = [expected_frames_for_english(t) for t in sent_texts_pool]
    pool_t_glob_l, pool_t_tok_l, pool_tok_mask_l = [], [], []
    with torch.no_grad():
        for s in range(0, len(sent_texts_pool), 64):
            enc = matcher_rl_tok(
                sent_texts_pool[s : s + 64], padding="max_length", truncation=True, max_length=40, return_tensors="pt"
            )
            tg, tt, tm = matcher_rl.encode_text(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            pool_t_glob_l.append(tg.cpu())
            pool_t_tok_l.append(tt.cpu())
            pool_tok_mask_l.append(tm.cpu())
    pool_t_glob = torch.cat(pool_t_glob_l, dim=0) if pool_t_glob_l else torch.zeros((0, 256))
    pool_t_tok = torch.cat(pool_t_tok_l, dim=0) if pool_t_tok_l else torch.zeros((0, 40, 256))
    pool_tok_mask = torch.cat(pool_tok_mask_l, dim=0) if pool_tok_mask_l else torch.zeros((0, 40), dtype=torch.bool)
    sent_idx_counter = 0

    import re as _re

    _GLOSS_RE = _re.compile(r"<gloss>(.*?)</gloss>", _re.DOTALL | _re.IGNORECASE)
    _PLAN_KV = _re.compile(r"(hands|hs|loc|mov|palm):([^\s\"<]+)")

    scored_groups: list[dict[str, Any]] = []
    iso_hits_top1 = iso_total = 0

    for rec in raw_rows:
        rewards = []
        cur_sent_idx = sent_idx_counter if rec["kind"] == "sentence" else -1
        if rec["kind"] == "sentence":
            sent_idx_counter += 1

        for comp in rec["completions"]:
            if rec["kind"] == "reverse":
                # Pure ground-truth verifiable reward (zero recognizer needed, un-gameable!):
                gm = _GLOSS_RE.search(comp or "")
                pred_g = normalize_gloss_key(gm.group(1) if gm else (comp.strip().split()[0] if comp.strip() else ""))
                true_g = normalize_gloss_key(rec["target_gloss"])
                g_hit = 1.0 if (pred_g == true_g and bool(true_g)) else 0.0
                tgt_kv = dict(_PLAN_KV.findall(rec.get("target_plan", "")))
                prd_kv = dict(_PLAN_KV.findall(comp or ""))
                p_acc = (sum(1 for k, v in tgt_kv.items() if prd_kv.get(k, "").lower() == v.lower()) / len(tgt_kv)) if tgt_kv else 0.0
                fmt_ok = 1.0 if (gm is not None and "</plan>" in (comp or "").lower()) else 0.0
                r = 0.75 * g_hit + 0.20 * p_acc + 0.05 * fmt_ok
                rewards.append(round(float(np.clip(r, 0.0, 1.0)), 5))
                continue

            if rec["kind"] == "isolated":
                entries, merged, syn = fsq.parse_interleaved_signs(comp)
                if syn["num_steps"] < 2:
                    rewards.append(0.02)
                    continue
                clean_stop = float(syn["has_sign_blocks"] > 0 and syn["valid_tuple_frac"] >= 0.90)
                iso_total += 1
                xy = fsq.decode_clip(merged)
                lewis = _lewis_sign_score(xy, rec["target_gloss"])
                if lewis >= 0.70:
                    iso_hits_top1 += 1
                plan_acc = score_plan_adherence(entries[0]["plan"] if entries else "", xy)["plan_match_acc"]
                dur_ok = 1.0 if (6 <= len(xy) <= 45) else 0.4
                r = 0.60 * lewis + 0.20 * plan_acc + 0.20 * (clean_stop * dur_ok)
                if len(entries) != 1:
                    r *= 0.75
                rewards.append(round(float(np.clip(r, 0.0, 1.0)), 5))
            else:
                # Fluent Continuous ASL Sentence Reward:
                # Contrastive length-matched 32-way softmax/rank reward on Matcher v2 RL Reward x two-sided duration guard!
                # (Zero raw cosine, zero dictionary-sign spotting, zero brow-jitter proxy!)
                codes, syn_m = fsq.text_to_codes(comp)
                if len(codes["torso"]) < 3:
                    _, merged, _ = fsq.parse_interleaved_signs(comp)
                    codes = merged
                if len(codes["torso"]) < 3:
                    rewards.append(0.02)
                    continue
                full_xy = fsq.decode_clip(codes)
                cm = score_contrastive_length_matched_reward(
                    matcher_rl,
                    full_xy,
                    cur_sent_idx,
                    pool_t_glob,
                    pool_t_tok,
                    pool_tok_mask,
                    pool_exp_lens,
                    n_distractors=min(31, max(1, len(sent_texts_pool) - 1)),
                )
                has_clean_motion = float("</motion>" in (comp or "").lower() and syn_m.get("valid_tuple_frac", 1.0) >= 0.90)
                has_gloss_nmm = float("<gloss>" in (comp or "").lower() and "<nmm>" in (comp or "").lower())
                r = 0.85 * cm["reward"] + 0.10 * has_clean_motion + 0.05 * has_gloss_nmm
                rewards.append(round(float(np.clip(r, 0.0, 1.0)), 5))

        scored_groups.append({**rec, "lewis_rewards": rewards})

    # Optional live White Circle 5-policy scoring on sentence groups (partner track integration!)
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    wc_env = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    wc_calls = 0
    if wc_key and wc_env and wc_budget > 0:
        sent_groups = [g for g in scored_groups if g["kind"] == "sentence"]
        sent_groups.sort(key=lambda g: max(g["lewis_rewards"]) - min(g["lewis_rewards"]), reverse=True)
        max_g = min(len(sent_groups), wc_budget // 8)
        with wc.WhiteCircle(api_key=wc_key, region="us") as client:
            for gi, g in enumerate(sent_groups[:max_g]):
                w_list: list[float | None] = []
                for ci, comp in enumerate(g["completions"]):
                    events = [wc.Event(type="message", role=m["role"], content=m["content"], event_id=f"e{j}") for j, m in enumerate(g["prompt"])]
                    aid = f"e{len(events)}"
                    events.append(wc.Event(type="message", role="assistant", content=comp or " ", event_id=aid))
                    val = None
                    try:
                        res = client.events.check_many(
                            environment_id=wc_env,
                            external_session_id=f"lewis-g{gi:04d}-c{ci}-{uuid.uuid4().hex[:5]}",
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
                    time.sleep(0.28)
                g["wc_rewards"] = w_list

    grpo_rows: list[dict[str, Any]] = []
    for g in scored_groups:
        wc_l = g.get("wc_rewards") or [None] * len(g["completions"])
        fin = [
            round(float(np.clip((1.0 - wc_weight) * lr + wc_weight * wr if wr is not None else lr, 0.0, 1.0)), 5)
            for lr, wr in zip(g["lewis_rewards"], wc_l, strict=True)
        ]
        if max(fin) - min(fin) < min_reward_spread:
            continue
        grpo_rows.append(
            {
                "prompt": g["prompt"],
                "completions": [[{"role": "assistant", "content": c}] for c in g["completions"]],
                "rewards": fin,
            }
        )

    out_dir = Path("/tmp/asl_puppet_grpo_lewis_repo")
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(grpo_rows), out_dir / "data" / "train-00000-of-00001.parquet", compression="zstd")

    best_r = [max(r["rewards"]) for r in grpo_rows]
    worst_r = [min(r["rewards"]) for r in grpo_rows]
    summary = {
        "num_groups": len(grpo_rows),
        "mean_best": round(float(np.mean(best_r)), 4) if best_r else 0.0,
        "mean_worst": round(float(np.mean(worst_r)), 4) if worst_r else 0.0,
        "wc_verdicts": wc_calls,
        "iso_strong_hits": iso_hits_top1,
        "iso_total_rollouts": iso_total,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "grpo_lewis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "---\nconfigs:\n  - config_name: default\n    data_files:\n      - split: train\n        path: data/train-*.parquet\n---\n\n"
        f"# ASL Puppet Lewis Signaling-Game GRPO Dataset ({len(grpo_rows)} groups)\n",
        encoding="utf-8",
    )

    api = HfApi(token=tok)
    api.create_repo(repo_id=GRPO_LEWIS_DATA_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=GRPO_LEWIS_DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload Lewis Signaling-Game GRPO dataset ({len(grpo_rows)} groups, {wc_calls} WC verdicts)",
    )
    print("[score_lewis] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=halo_train_image,
    gpu="H200:2",
    volumes={"/mnt/halo": halo_vol},
    secrets=[hf_secret],
    timeout=4 * 3600,
)
def run_stage2_lewis_grpo(
    num_train_epochs: float = 2.0,
    learning_rate: float = 5.0e-6,
    push_to_hub: bool = True,
) -> dict[str, Any]:
    """Run untouched Halo 1.3.0 Offline GRPO on Lewis Signaling-Game groups (2x H200)."""
    from huggingface_hub import HfApi

    halo_vol.reload()
    token = _get_hf_token()
    if push_to_hub:
        HfApi(token=token).create_repo(repo_id=GRPO_LEWIS_HUB_MODEL, repo_type="model", private=True, exist_ok=True)

    cmd = [
        "halo",
        "launch",
        "grpo/offline",
        "/root/offline_grpo_ministral3_8b_lewis.yaml",
        "-n",
        "2",
        "--",
        f"--model_name_or_path={SFT_V2_CKPT_VOL}",
        f"--output_dir={GRPO_LEWIS_CKPT_VOL}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        "--report_to=none",
    ]
    if push_to_hub:
        cmd.extend([f"--push_to_hub=true", f"--hub_model_id={GRPO_LEWIS_HUB_MODEL}", "--hub_private_repo=true"])

    os.chdir("/workspace")
    print(f"[lewis_grpo] Launching: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, check=False)
    halo_vol.commit()
    elapsed = round(time.time() - t0, 1)
    if proc.returncode != 0:
        raise RuntimeError(f"Halo Lewis Offline GRPO failed with code {proc.returncode} after {elapsed}s")

    return {"returncode": 0, "elapsed_sec": elapsed, "output_dir": GRPO_LEWIS_CKPT_VOL, "hub_model_id": GRPO_LEWIS_HUB_MODEL}


@app.function(
    image=halo_train_image,
    gpu="H200",
    volumes={"/mnt/halo": halo_vol},
    secrets=[hf_secret],
    timeout=3600,
)
def check_grpo_tripwire_checkpoints(
    ckpt_root: str = GRPO_LEWIS_CKPT_VOL,
    sft_baseline_ckpt: str = SFT_V2_CKPT_VOL,
    n_val_prompts: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """GRPO Reward-Hacking Tripwire: log BOTH Matchers' length-matched R@1 at SFT + every saved GRPO checkpoint.

    Evaluates strictly on a fixed held-out `how2sign/val_v2` slice (never `test_v2`!).
    Flags `hacking_detected=True` and identifies the best pre-hacking checkpoint if `rl_reward` rises while
    `eval_judge` stays flat or falls.
    """
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from asl_puppet.eval.eval_asl_model import generate_completions_hf
    from asl_puppet.eval.eval_intelligibility import prompt_fluent_sentence
    from asl_puppet.eval.motion_text_matcher import (
        MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1,
        MATCHER_V2_RL_REWARD_HUMAN_VAL_R1,
        eval_penalized_length_matched_retrieval,
        load_matcher_checkpoint,
    )
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    halo_vol.reload()
    device = torch.device("cuda")
    tok_hf = _get_hf_token()
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                "tokenizer/fsq_v6_full/fsq_tokenizer.pt",
                "eval/matcher_v2_eval_judge/*",
                "eval/matcher_v2_eval_judge/text_tokenizer/*",
                "eval/matcher_v2_rl_reward/*",
                "eval/matcher_v2_rl_reward/text_tokenizer/*",
                "how2sign/val_v2/*.parquet",
            ],
            token=tok_hf,
        )
    )
    fckpt = torch.load(snap / "tokenizer" / "fsq_v6_full" / "fsq_tokenizer.pt", map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    m_judge, tk_judge, _ = load_matcher_checkpoint(snap / "eval" / "matcher_v2_eval_judge", device)
    m_rl, tk_rl, _ = load_matcher_checkpoint(snap / "eval" / "matcher_v2_rl_reward", device)

    val_clips = [c for c in load_parquet_clips([str(snap / "how2sign" / "val_v2")]) if (c.get("english") or "").strip()]
    val_clips.sort(key=lambda c: c["clip_id"])
    random.Random(seed).shuffle(val_clips)
    val_sub = val_clips[:n_val_prompts]
    texts = [c["english"] for c in val_sub]
    prompts = [prompt_fluent_sentence(t) for t in texts]

    # Collect SFT baseline + all saved checkpoint-* directories + final GRPO root
    ckpts: list[tuple[str, str]] = [("sft_baseline", sft_baseline_ckpt)]
    root_p = Path(ckpt_root)
    if root_p.exists():
        step_dirs = sorted(
            [p for p in root_p.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
        )
        for sd in step_dirs:
            ckpts.append((sd.name, str(sd)))
        if (root_p / "config.json").exists():
            ckpts.append(("final", str(root_p)))

    curve = []
    for label, path in ckpts:
        if not Path(path).exists():
            continue
        comps = generate_completions_hf(path, prompts, max_new_tokens=900, temperature=0.4, top_p=0.92, batch_size=16, seed=seed)
        xys = []
        for comp in comps:
            codes, _ = fsq.text_to_codes(comp)
            if len(codes["torso"]) < 3:
                _, merged, _ = fsq.parse_interleaved_signs(comp)
                codes = merged
            xys.append(fsq.decode_clip(codes) if len(codes["torso"]) >= 3 else None)
        rj = eval_penalized_length_matched_retrieval(
            m_judge, tk_judge, texts, xys, human_val_r1=MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1, batch_size=32, seed=seed
        )
        rr = eval_penalized_length_matched_retrieval(
            m_rl, tk_rl, texts, xys, human_val_r1=MATCHER_V2_RL_REWARD_HUMAN_VAL_R1, batch_size=32, seed=seed
        )
        curve.append(
            {
                "checkpoint": label,
                "path": path,
                "eval_judge_pen_r1": rj["penalized_len_matched_r1"],
                "rl_reward_pen_r1": rr["penalized_len_matched_r1"],
                "gap_rl_minus_judge": round(rr["penalized_len_matched_r1"] - rj["penalized_len_matched_r1"], 4),
                "mean_dur_pen": rj["mean_dur_pen"],
            }
        )

    hacking_detected = False
    if len(curve) >= 2:
        base = curve[0]
        last = curve[-1]
        d_rl = last["rl_reward_pen_r1"] - base["rl_reward_pen_r1"]
        d_j = last["eval_judge_pen_r1"] - base["eval_judge_pen_r1"]
        if d_rl >= 0.02 and d_j <= 0.0:
            hacking_detected = True

    best_ckpt = max(curve, key=lambda x: x["eval_judge_pen_r1"]) if curve else None
    report = {"n_val_prompts": n_val_prompts, "hacking_detected": hacking_detected, "best_eval_judge_ckpt": best_ckpt, "curve": curve}
    out_p = Path("/tmp/grpo_tripwire_report.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    HfApi(token=tok_hf).upload_file(
        path_or_fileobj=str(out_p),
        path_in_repo="eval/grpo_tripwire_report.json",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload GRPO tripwire report (hacking_detected={hacking_detected})",
    )
    print("\n=== GRPO REWARD-HACKING TRIPWIRE REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.function(
    image=score_image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/halo": halo_vol},
    secrets=[hf_secret],
    timeout=1800,
)
def push_sft_v2_to_hub() -> dict[str, Any]:
    """CPU-only (~$0.02): push the converged top-level Stage-1 v2 SFT model + run.log from halo-runs to private HF repo."""
    from huggingface_hub import HfApi

    t0 = time.time()
    halo_vol.reload()
    tok = _get_hf_token()
    src = Path(SFT_V2_CKPT_VOL)
    if not (src / "model.safetensors.index.json").exists():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {src}")

    api = HfApi(token=tok)
    api.create_repo(repo_id=SFT_V2_HUB_MODEL, repo_type="model", private=True, exist_ok=True)
    # Upload clean top-level model files only (skip checkpoint-* optimizer dirs!)
    api.upload_folder(
        folder_path=str(src),
        repo_id=SFT_V2_HUB_MODEL,
        repo_type="model",
        ignore_patterns=["checkpoint-*", "checkpoint-*/*", "log/*"],
        commit_message="Upload converged Stage-1 v2 SFT Ministral-3-8B (step 1400, ep 2.60, eval_acc=83.43%)",
    )
    run_log = src / "log" / "run.log"
    if run_log.exists():
        api.upload_file(
            path_or_fileobj=str(run_log),
            path_in_repo="halo_sft_v2_run.log",
            repo_id=SFT_V2_HUB_MODEL,
            repo_type="model",
            commit_message="Upload Halo Stage-1 v2 SFT run.log",
        )
    res = {"hub_model_id": SFT_V2_HUB_MODEL, "elapsed_sec": round(time.time() - t0, 1)}
    print("[push_sft_v2] DONE:", json.dumps(res), flush=True)
    return res


@app.local_entrypoint()
def main(action: str = "sft") -> None:
    if action == "sft":
        print(json.dumps(run_stage1_v2_sft.remote(), indent=2), flush=True)
    elif action == "push-sft-v2":
        print(json.dumps(push_sft_v2_to_hub.remote(), indent=2), flush=True)
    elif action == "eval-base":
        print(
            json.dumps(
                eval_intelligibility_modal.remote(
                    model_path="mistralai/Ministral-3-8B-Instruct-2512-BF16",
                    tag="base_intel_v6",
                    run_lookup_baseline=True,
                ),
                indent=2,
            ),
            flush=True,
        )
    elif action == "lookup-baseline":
        print(
            json.dumps(
                eval_intelligibility_modal.remote(
                    model_path="word_lookup_1nn_baseline",
                    tag="lookup_baseline_v6",
                    lookup_only=True,
                ),
                indent=2,
            ),
            flush=True,
        )
    elif action == "eval-sft":
        print(
            json.dumps(
                eval_intelligibility_modal.remote(model_path=SFT_V2_CKPT_VOL, tag="sft_v2_intel_v6"),
                indent=2,
            ),
            flush=True,
        )
    elif action == "tripwire":
        print(json.dumps(check_grpo_tripwire_checkpoints.remote(), indent=2), flush=True)
    elif action == "lewis-grpo":
        s1 = generate_lewis_rollouts_vllm.remote()
        s2 = score_lewis_and_push_grpo.remote()
        s3 = run_stage2_lewis_grpo.remote()
        tw = check_grpo_tripwire_checkpoints.remote()
        best_path = (tw.get("best_eval_judge_ckpt") or {}).get("path", GRPO_LEWIS_CKPT_VOL)
        s4 = eval_intelligibility_modal.remote(model_path=best_path, tag="grpo_lewis_intel_v6")
        print(json.dumps({"rollouts": s1, "scoring": s2, "train": s3, "tripwire": tw, "eval": s4}, indent=2), flush=True)
