"""Modal Stage-1 SFT runner for Halo 1.3.0 (``mistralai/Ministral-3-8B-Instruct-2512-BF16``).

Follows ``human-docs/modal.md`` verbatim:
- Prebuilt official image ``public.ecr.aws/whitecircle/halo:hopper-1.3.0`` (zero Docker build).
- Modal Volume v2 ``halo-runs`` for checkpoints + HF cache.
- Runs 2x H200 (141 GB each) with FSDP2 + FA3 + packed text SFT (~20-25 min for 2 epochs).
- Pre-creates ``iamaakar/ministral3-8b-asl-puppet-sft`` as PRIVATE before launching so the
  trained checkpoint pushes privately while working (flipped public only right before cutoff).

Deploy & spawn (survives laptop sleep):
  modal deploy asl_puppet/modal/train_halo_sft_modal.py
  python -c "import modal; print(modal.Function.from_name('asl-puppet-halo-sft', 'run_stage1_sft').spawn().object_id)"
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-halo-sft"
DEFAULT_HUB_MODEL_ID = "iamaakar/ministral3-8b-asl-puppet-sft"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

_SFT_CONFIG_LOCAL = Path(__file__).resolve().parents[1] / "configs" / "sft_ministral3_8b_asl.yaml"

image = (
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
        }
    )
    .add_local_file(str(_SFT_CONFIG_LOCAL), remote_path="/root/sft_ministral3_8b_asl.yaml")
)


@app.function(
    image=image,
    gpu="H200:2",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=4 * 3600,
)
def run_stage1_sft(
    hub_model_id: str = DEFAULT_HUB_MODEL_ID,
    num_train_epochs: float = 2.0,
    learning_rate: float = 1.0e-5,
    max_steps: int = -1,
    push_to_hub: bool = True,
) -> dict[str, Any]:
    from huggingface_hub import HfApi

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if push_to_hub:
        if not token:
            raise RuntimeError("HF_TOKEN missing from huggingface-secret.")
        # Pre-create repo as PRIVATE so checkpoint never accidentally publishes before submission
        HfApi(token=token).create_repo(repo_id=hub_model_id, repo_type="model", private=True, exist_ok=True)
        print(f"[halo_sft] Ensured PRIVATE HF model repo: {hub_model_id}", flush=True)

    out_dir = "/mnt/halo/checkpoints/sft-ministral3-8b-asl-puppet"
    cmd = [
        "halo",
        "launch",
        "sft",
        "/root/sft_ministral3_8b_asl.yaml",
        "-n",
        "2",
        "--",
        f"--output_dir={out_dir}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        "--report_to=none",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if push_to_hub:
        cmd.extend(
            [
                "--push_to_hub=true",
                f"--hub_model_id={hub_model_id}",
                "--hub_private_repo=true",
            ]
        )

    os.chdir("/workspace")
    print(f"[halo_sft] Launching: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, check=False)
    volume.commit()
    elapsed = round(time.time() - t0, 1)
    if proc.returncode != 0:
        raise RuntimeError(f"Halo SFT exited with code {proc.returncode} after {elapsed}s (check {out_dir}/log/run.log)")

    # Ensure final checkpoint is cleanly pushed even if trainer push_to_hub skipped any metadata
    if push_to_hub:
        api = HfApi(token=token)
        # Upload run.log alongside model for full reproducibility / artifacts
        run_log = Path(out_dir) / "log" / "run.log"
        if run_log.exists():
            api.upload_file(
                path_or_fileobj=str(run_log),
                path_in_repo="halo_sft_run.log",
                repo_id=hub_model_id,
                repo_type="model",
                commit_message="Upload Halo Stage-1 SFT run.log",
            )

    return {
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "output_dir": out_dir,
        "hub_model_id": hub_model_id if push_to_hub else None,
    }
