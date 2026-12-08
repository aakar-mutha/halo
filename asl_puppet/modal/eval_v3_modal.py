"""Fast, cheap Modal runner for Multi-Corpus v3 Eval (`1x L40S` + vLLM, ~90s / ~$0.06 per checkpoint).

Also exposes `publish_eval_sets_to_hf` to mirror the small untouched held-out eval slices
(`openasl/test_unseen`, native-RTMPose `asl_citizen/val`, `wlasl2000_annotation_cut/val`) to
PUBLIC `iamaakar/asl/eval_sets/` so competition judges & researchers can run
`python -m asl_puppet.eval.eval_intelligibility_v3` standalone with zero Modal volume dependency.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-eval-v3"
DATA_REPO = "iamaakar/asl"
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name("asl-puppet-data", create_if_missing=True)
halo_vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

# Reuse official cached White Circle Halo vLLM image (exact Mistral3ForConditionalGeneration parity!)
eval_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "ln -sf $(which python3) /usr/local/bin/python",
        "pip install --no-cache-dir pyarrow scipy huggingface_hub",
    )
    .env({"PYTHONPATH": "/root:/workspace", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/mnt/halo/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)


cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
)


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={"/vol": data_vol},
    secrets=[hf_secret],
)
def publish_eval_sets_to_hf() -> dict[str, Any]:
    """Upload the 3 small untouched held-out MoGloss eval splits to PUBLIC `iamaakar/asl/eval_sets/`."""
    from huggingface_hub import HfApi

    data_vol.reload()
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    api = HfApi(token=tok)
    if hasattr(api, "update_repo_settings"):
        api.update_repo_settings(repo_id=DATA_REPO, repo_type="dataset", private=True)

    mapping = [
        ("/vol/mogloss/openasl/test_unseen", "eval_sets/openasl_test_unseen"),
        ("/vol/mogloss/asl_citizen/val", "eval_sets/asl_citizen_rtmpose_val"),
        ("/vol/mogloss/wlasl2000_annotation_cut/val", "eval_sets/wlasl2000_val"),
    ]
    uploaded = {}
    for src, dst in mapping:
        p = Path(src)
        if not p.exists():
            uploaded[dst] = "missing"
            continue
        files = sorted(p.glob("*.parquet"))
        api.upload_folder(
            folder_path=str(p),
            path_in_repo=dst,
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=["*.parquet"],
            commit_message=f"Publish untouched held-out eval split {dst} ({len(files)} parquet shards)",
        )
        uploaded[dst] = len(files)
        print(f"[eval_sets] Uploaded {dst}: {len(files)} shards", flush=True)
    return {"repo": DATA_REPO, "uploaded": uploaded}


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/mnt/halo": halo_vol},
    secrets=[hf_secret],
)
def push_checkpoint_to_public_hf(
    vol_ckpt_dir: str,
    hub_model_id: str,
    commit_message: str = "Upload converged public checkpoint",
) -> dict[str, Any]:
    """CPU-only uploader: resolves final `checkpoint-*` if needed and uploads cleanly to PUBLIC HF."""
    from huggingface_hub import HfApi

    halo_vol.reload()
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    api = HfApi(token=tok)
    api.create_repo(repo_id=hub_model_id, repo_type="model", private=False, exist_ok=True)
    if hasattr(api, "update_repo_settings"):
        api.update_repo_settings(repo_id=hub_model_id, repo_type="model", private=False)

    src = Path(vol_ckpt_dir)
    if not (src / "config.json").exists():
        ckpts = sorted(
            [d for d in src.glob("checkpoint-*") if (d / "config.json").exists()],
            key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else -1,
        )
        if not ckpts:
            raise FileNotFoundError(f"No config.json or checkpoint-* found in {src}")
        src = ckpts[-1]
    print(f"[push_hf] Uploading {src} -> PUBLIC https://huggingface.co/{hub_model_id}", flush=True)
    api.upload_folder(
        folder_path=str(src),
        repo_id=hub_model_id,
        repo_type="model",
        ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth"],
        commit_message=commit_message,
    )
    return {"src": str(src), "hub_model_id": hub_model_id, "public": True}


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    timeout=300,
    secrets=[hf_secret],
)
def set_repo_privacy(repo_id: str, repo_type: str = "dataset", private: bool = True) -> dict[str, Any]:
    """Set HF repo visibility cleanly and verify authenticated read access still works."""
    from huggingface_hub import HfApi

    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")
    api = HfApi(token=tok)
    if hasattr(api, "update_repo_settings"):
        api.update_repo_settings(repo_id=repo_id, repo_type=repo_type, private=private)
    elif hasattr(api, "update_repo_visibility"):
        api.update_repo_visibility(repo_id=repo_id, private=private, repo_type=repo_type)
    info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    files_sample = api.list_repo_files(repo_id=repo_id, repo_type=repo_type)[:5]
    return {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "private": bool(getattr(info, "private", False)),
        "auth_read_ok": len(files_sample) > 0,
        "sample_files": files_sample,
    }


@app.function(
    image=eval_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/vol": data_vol, "/mnt/halo": halo_vol},
    secrets=[hf_secret],
)
def run_eval_v3(
    model: str,
    seed: int = 42,
    backend: str = "auto",
    fluent_temperature: float = 0.80,
    fluent_rep_penalty: float = 1.06,
    tag: str = "",
) -> dict[str, Any]:
    """Run full Multi-Corpus v3 Cross-Corpus Evaluation on `1x L40S`."""
    data_vol.reload()
    halo_vol.reload()
    t0 = time.time()
    slug = tag or re_slug(model)
    out_dir = Path(f"/vol/eval/v3_runs/{slug}_seed{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "asl_puppet.eval.eval_intelligibility_v3",
        "--model",
        model,
        "--mogloss-dir",
        "/vol/mogloss",
        "--backend",
        backend,
        "--fluent-temperature",
        str(fluent_temperature),
        "--fluent-rep-penalty",
        str(fluent_rep_penalty),
        "--seed",
        str(seed),
        "--output-dir",
        str(out_dir),
    ]
    print(f"[eval_v3] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"eval_intelligibility_v3 failed with exit code {proc.returncode}")
    data_vol.commit()
    summary = json.loads((out_dir / "intelligibility_v3_summary.json").read_text(encoding="utf-8"))
    summary["modal_elapsed_sec"] = round(time.time() - t0, 1)
    return summary


@app.function(
    image=eval_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=2400,
    volumes={"/vol": data_vol, "/mnt/halo": halo_vol},
    secrets=[hf_secret],
)
def run_step3_diagnostics(
    model: str = "/mnt/halo/checkpoints/sft-v3-ministral3-8b-asl-multicorpus/checkpoint-875",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Step 3 cheap diagnostics (3a, 3b, 3c) on `1x L40S` using clean subprocess vLLM."""
    data_vol.reload()
    halo_vol.reload()
    t0 = time.time()
    out_json = Path("/vol/eval/step3_diagnostics_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "asl_puppet.eval.run_sft_v3_diagnostics",
        "--model",
        model,
        "--mogloss-dir",
        "/vol/mogloss",
        "--vol-root",
        "/vol",
        "--seed",
        str(seed),
        "--out-json",
        str(out_json),
    ]
    print(f"[step3_diag] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"run_sft_v3_diagnostics failed with exit code {proc.returncode}")
    data_vol.commit()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    report["modal_elapsed_sec"] = round(time.time() - t0, 1)
    return report


@app.function(
    image=eval_image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/vol": data_vol, "/mnt/halo": halo_vol},
    secrets=[hf_secret],
)
def run_grpo_gate_diagnostics(
    model: str = "/mnt/halo/checkpoints/sft-v3-ministral3-8b-asl-multicorpus/checkpoint-875",
    n_test_per_corpus: int = 256,
    k_rollouts: int = 8,
    seed: int = 42,
    reuse_cache: bool = False,
) -> dict[str, Any]:
    """Run Diagnostics A (Best-of-8 transfer) & B (3c spread decomposition) on `1x L40S`."""
    data_vol.reload()
    halo_vol.reload()
    t0 = time.time()
    out_json = Path("/vol/eval/diag_ab_grpo_gate_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "asl_puppet.eval.run_grpo_gate_diagnostics",
        "--model",
        model,
        "--mogloss-dir",
        "/vol/mogloss",
        "--vol-root",
        "/vol",
        "--n-test-per-corpus",
        str(n_test_per_corpus),
        "--k-rollouts",
        str(k_rollouts),
        "--seed",
        str(seed),
        "--out-json",
        str(out_json),
    ]
    if reuse_cache:
        cmd.append("--reuse-cache")
    print(f"[diag_ab] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"run_grpo_gate_diagnostics failed with exit code {proc.returncode}")
    data_vol.commit()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    report["modal_elapsed_sec"] = round(time.time() - t0, 1)
    return report


@app.function(
    image=eval_image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=900,
    volumes={"/vol": data_vol, "/mnt/halo": halo_vol},
    secrets=[hf_secret],
)
def diagnose_isolated_sft_v3(
    model: str = "/mnt/halo/checkpoints/sft-v3-ministral3-8b-asl-multicorpus/checkpoint-875",
    n_samples: int = 12,
) -> dict[str, Any]:
    """Print 12 actual isolated + 12 actual reverse-isolated SFT v3 outputs + Recognizer top-5 + real FSQ roundtrip check!"""
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from asl_puppet.eval.eval_intelligibility import prompt_isolated_sign, prompt_reverse_read, score_plan_adherence
    from asl_puppet.eval.eval_intelligibility_v3 import _load_mogloss_or_parquet_dir
    from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer

    data_vol.reload()
    halo_vol.reload()
    device = torch.device("cuda")

    fckpt = torch.load("/vol/tokenizer/fsq_v8_handsharp/fsq_tokenizer.pt", map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    rec_rl, vocab_rl, _ = load_recognizer_checkpoint("/vol/eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt", device=device)
    rec_ev, vocab_ev, _ = load_recognizer_checkpoint("/vol/eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt", device=device)
    norm2i_rl = {normalize_gloss_key(g): i for i, g in enumerate(vocab_rl)}
    norm2i_ev = {normalize_gloss_key(g): i for i, g in enumerate(vocab_ev)}

    cit_val = _load_mogloss_or_parquet_dir(Path("/vol/mogloss/asl_citizen/val"))
    cit_val = [c for c in cit_val if normalize_gloss_key(c["gloss"]) in norm2i_rl and 9 <= len(c["xy"]) <= 60]
    rng = __import__("random").Random(42)
    rng.shuffle(cit_val)
    iso_s = cit_val[:n_samples]
    rev_s = cit_val[n_samples : 2 * n_samples]

    # Quick sanity check: verify FSQ roundtrip on the EXACT SAME 12 real clips scores ~60%+ on rec_rl!
    def _rec_pred(rec, vocab, norm2i, xy, true_g):
        if xy is None or len(xy) < 3:
            return {"ok": False}
        tl = min(len(xy), 48)
        arr = np.zeros((1, 48, 123, 2), dtype=np.float32)
        msk = np.zeros((1, 48), dtype=np.bool_)
        arr[0, :tl] = xy[:tl]
        msk[0, :tl] = True
        with torch.no_grad():
            logits = rec(torch.from_numpy(arr).to(device), torch.from_numpy(msk).to(device))[0]
            probs = torch.softmax(logits, dim=-1)
        top5_i = logits.topk(5).indices.cpu().tolist()
        tid = norm2i.get(normalize_gloss_key(true_g), -1)
        rank = int((logits > logits[tid]).sum().item()) + 1 if tid >= 0 else -1
        return {
            "top5": [(vocab[i], round(float(probs[i].item()), 3)) for i in top5_i],
            "true_rank": rank,
            "true_prob": round(float(probs[tid].item()), 4) if tid >= 0 else 0.0,
        }

    rt_hits = 0
    for c in iso_s:
        xy_rt = fsq.decode_clip(fsq.encode_clip(c["xy"]))
        if _rec_pred(rec_rl, vocab_rl, norm2i_rl, xy_rt, c["gloss"])["true_rank"] == 1:
            rt_hits += 1

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, trust_remote_code=True)

    iso_prompts = [tok.apply_chat_template(prompt_isolated_sign(normalize_gloss_key(c["gloss"])), tokenize=False, add_generation_prompt=True) for c in iso_s]
    rev_prompts = [tok.apply_chat_template(prompt_reverse_read(fsq.codes_to_text(fsq.encode_clip(c["xy"]))), tokenize=False, add_generation_prompt=True) for c in rev_s]

    iso_out = [o.outputs[0].text.strip() for o in llm.generate(iso_prompts, SamplingParams(temperature=0.25, top_p=0.92, repetition_penalty=1.03, max_tokens=450, seed=42))]
    rev_out = [o.outputs[0].text.strip() for o in llm.generate(rev_prompts, SamplingParams(temperature=0.0, max_tokens=160, seed=42))]

    iso_diag = []
    for c, comp in zip(iso_s, iso_out, strict=True):
        entries, merged, st = fsq.parse_interleaved_signs(comp)
        codes = merged if len(merged["torso"]) >= 2 else fsq.text_to_codes(comp)[0]
        xy = fsq.decode_clip(codes) if len(codes["torso"]) >= 2 else None
        pa = score_plan_adherence(entries[0]["plan"] if entries else "", xy) if xy is not None else {}
        iso_diag.append({
            "true_gloss": c["gloss"],
            "norm_gloss": normalize_gloss_key(c["gloss"]),
            "real_frames": len(c["xy"]),
            "pred_frames": len(xy) if xy is not None else 0,
            "pred_steps": int(len(codes["torso"])),
            "parse_stats": st,
            "plan_adherence": pa,
            "completion_head": comp[:240],
            "rec_rl_conformer": _rec_pred(rec_rl, vocab_rl, norm2i_rl, xy, c["gloss"]),
            "rec_ev_resnet": _rec_pred(rec_ev, vocab_ev, norm2i_ev, xy, c["gloss"]),
        })

    rev_diag = []
    for c, comp in zip(rev_s, rev_out, strict=True):
        rev_diag.append({
            "true_gloss": c["gloss"],
            "norm_gloss": normalize_gloss_key(c["gloss"]),
            "real_frames": len(c["xy"]),
            "completion": comp[:240],
        })

    return {
        "real_fsq_roundtrip_rec_rl_top1": f"{rt_hits}/{n_samples}",
        "iso_diag": iso_diag,
        "rev_diag": rev_diag,
    }


def re_slug(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s).strip("_")[:60]


@app.local_entrypoint()
def main(model: str = "iamaakar/ministral3-8b-asl-sft-v3", seed: int = 42, backend: str = "auto") -> None:
    res = run_eval_v3.remote(model=model, seed=seed, backend=backend)
    print(json.dumps(res, indent=2), flush=True)
