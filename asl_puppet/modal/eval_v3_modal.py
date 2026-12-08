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
    .env({"PYTHONPATH": "/root:/workspace", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/mnt/halo/hf"})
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
        api.update_repo_settings(repo_id=DATA_REPO, repo_type="dataset", private=False)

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


def re_slug(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s).strip("_")[:60]


@app.local_entrypoint()
def main(model: str = "iamaakar/ministral3-8b-asl-sft-v3", seed: int = 42, backend: str = "auto") -> None:
    res = run_eval_v3.remote(model=model, seed=seed, backend=backend)
    print(json.dumps(res, indent=2), flush=True)
