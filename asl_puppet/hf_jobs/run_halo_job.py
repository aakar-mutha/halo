"""Untouched Halo 1.3.0 Runner for Hugging Face Jobs (`1x H200` / `2x H200`).

Runs stock `halo launch sft` or `halo launch grpo/offline` inside
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, writes a competition Model Card,
and uploads the final converged model checkpoint directly to a PUBLIC Hugging Face repo.

Example (HF Jobs):
    hf jobs run --detach --flavor h200 --timeout 2h --secrets HF_TOKEN \\
        -v ./asl_puppet:/asl_puppet \\
        public.ecr.aws/whitecircle/halo:hopper-1.3.0 \\
        python3 /asl_puppet/hf_jobs/run_halo_job.py \\
            --method sft \\
            --config /asl_puppet/configs/sft_ministral3_3b_lingo.yaml \\
            --hub-model-id iamaakar/ministral3-3b-asl-lingo-sft \\
            --base-model mistralai/Ministral-3-3B-Instruct-2512-BF16 \\
            --dataset-id iamaakar/asl-lingo-sft-v1 \\
            --track ft-mistral
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _ensure_halo_deps() -> None:
    """Install tiny runtime upgrades needed by Halo 1.3.0 container when running fresh."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--upgrade",
            "typing_extensions>=4.14",
            "aiohttp>=3.12",
            "whitehalo==1.3.0",
        ],
        check=True,
    )


def _find_final_model_dir(out_dir: Path) -> Path:
    if (out_dir / "config.json").exists():
        return out_dir
    ckpts = sorted(
        [p for p in out_dir.glob("checkpoint-*") if p.is_dir() and (p / "config.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    if ckpts:
        return ckpts[-1]
    raise FileNotFoundError(f"No saved Hugging Face checkpoint found under {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run untouched Halo 1.3.0 SFT / Offline GRPO on HF Jobs")
    ap.add_argument("--method", required=True, choices=["sft", "grpo/offline"])
    ap.add_argument("--config", required=True, help="Path to Halo YAML config")
    ap.add_argument("--hub-model-id", required=True, help="Target PUBLIC HF model repo (e.g. iamaakar/...)")
    ap.add_argument("--base-model", required=True, help="Base model ID for Model Card")
    ap.add_argument("--dataset-id", required=True, help="Training dataset ID for Model Card")
    ap.add_argument("--track", required=True, choices=["ft-mistral", "ft-hf"])
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--out-dir", default="/tmp/halo/out_ckpt")
    ap.add_argument("--extra-args", nargs="*", default=[])
    args = ap.parse_args()

    t0 = time.time()
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required.")

    _ensure_halo_deps()
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=args.hub_model_id, repo_type="model", private=False, exist_ok=True)
    if hasattr(api, "update_repo_settings"):
        api.update_repo_settings(repo_id=args.hub_model_id, repo_type="model", private=False)
    print(f"[hf_job] Ensured PUBLIC HF repo: https://huggingface.co/{args.hub_model_id}", flush=True)

    out_dir = Path(args.out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
        }
    )

    cmd = [
        "halo",
        "launch",
        args.method,
        args.config,
        "-n",
        str(args.num_gpus),
        "--",
        f"--output_dir={out_dir}",
        *args.extra_args,
    ]
    print(f"[hf_job] Launching untouched Halo 1.3.0: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Halo command exited with code {rc}")

    elapsed = round(time.time() - t0, 1)
    model_dir = _find_final_model_dir(out_dir)
    stage_label = "SFT" if args.method == "sft" else "Offline GRPO"

    card = f"""---
license: apache-2.0
base_model: {args.base_model}
datasets:
- {args.dataset_id}
tags:
- asl
- sign-language
- halo-competition
- {args.track}
---

# {args.hub_model_id} ({stage_label})

Post-trained from `{args.base_model}` using untouched **White Circle Halo 1.3.0** (`halo launch {args.method}`)
on Hugging Face Jobs (`{args.num_gpus}x H200`, {elapsed:.1f}s) for the **White Circle Halo Post-Training Competition (`{args.track}` track)**.

## Role in Two-Stage Neural ASL Puppet Architecture
- **Model 1 (this checkpoint):** Translates English sentences & concepts into concise ASL linguistic programs (`<gloss>...</gloss>` + `<nmm>...</nmm>`).
- **Model 2 (frozen neural renderer):** `ASLFlowPoseGenerator v2` (57M Rectified-Flow DiT-1D + `fsq_v9_clean` 0%-glitch WholeBody decoder) renders `<gloss> + <nmm>` into smooth 60 FPS articulated 123-point ASL puppet motion in ~16 ms/clip.
"""
    (model_dir / "README.md").write_text(card, encoding="utf-8")

    print(f"[hf_job] Uploading {model_dir} -> PUBLIC https://huggingface.co/{args.hub_model_id} ...", flush=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=args.hub_model_id,
        repo_type="model",
        ignore_patterns=["checkpoint-*", "checkpoint-*/*", "optimizer.pt", "scheduler.pt"],
        commit_message=f"Upload public {stage_label} checkpoint via untouched Halo 1.3.0 ({elapsed:.1f}s)",
    )
    print(f"[hf_job] DONE! https://huggingface.co/{args.hub_model_id} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
