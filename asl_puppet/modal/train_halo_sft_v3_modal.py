"""Modal Stage-1 v3 Multi-Corpus SFT runner (`2x H100`, untouched Halo 1.3.0) -> PUBLIC `iamaakar/ministral3-8b-asl-sft-v3`.

Trains `mistralai/Ministral-3-8B-Instruct-2512-BF16` on PUBLIC `iamaakar/asl-puppet-sft-v3`
(150k multi-corpus FSQ-v8 rows: 75k fluent continuous across 5 ASL corpora + 22k native-RTMPose
isolated + 30k isolated & continuous reverse reading + 3k XML programs + 20k fresh general/GSM8K replay).

Runs on `2x H100` (cheapest Halo Hopper GPU, $7.90/hr, ~1.8-2.1 hrs = ~$15-$16.50) and pushes
the converged model directly to PUBLIC `iamaakar/ministral3-8b-asl-sft-v3`!
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-halo-sft-v3"
DEFAULT_HUB_MODEL_ID = "iamaakar/ministral3-8b-asl-sft-v3"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

_SFT_V3_CFG = Path(__file__).resolve().parents[1] / "configs" / "sft_ministral3_8b_asl_v3.yaml"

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
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
        }
    )
    .add_local_file(str(_SFT_V3_CFG), remote_path="/root/sft_ministral3_8b_asl_v3.yaml")
)


@app.function(
    image=image,
    gpu="H100:2",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=4 * 3600,
)
def run_stage1_v3_sft(
    hub_model_id: str = DEFAULT_HUB_MODEL_ID,
    num_train_epochs: float = 1.5,
    learning_rate: float = 2.0e-5,
    push_to_hub: bool = True,
) -> dict[str, Any]:
    from huggingface_hub import HfApi

    t0 = time.time()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if push_to_hub:
        if not token:
            raise RuntimeError("HF_TOKEN missing from huggingface-secret.")
        api = HfApi(token=token)
        api.create_repo(repo_id=hub_model_id, repo_type="model", private=False, exist_ok=True)
        if hasattr(api, "update_repo_settings"):
            api.update_repo_settings(repo_id=hub_model_id, repo_type="model", private=False)
        elif hasattr(api, "update_repo_visibility"):
            api.update_repo_visibility(repo_id=hub_model_id, private=False, repo_type="model")
        print(f"[sft_v3] Ensured PUBLIC HF model repo: {hub_model_id}", flush=True)

    out_dir = "/mnt/halo/checkpoints/sft-v3-ministral3-8b-asl-multicorpus"
    # Keep log OUTSIDE out_dir and clear any stale empty run dir so Halo's non-empty check passes!
    shutil.rmtree(out_dir, ignore_errors=True)
    log_path = Path("/mnt/halo/checkpoints/halo_sft_v3_run.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "halo",
        "launch",
        "sft",
        "/root/sft_ministral3_8b_asl_v3.yaml",
        "-n",
        "2",
        "--",
        f"--output_dir={out_dir}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
    ]
    print(f"[sft_v3] Launching untouched Halo 1.3.0 SFT: {' '.join(cmd)}", flush=True)

    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            print(line, end="", flush=True)
        rc = proc.wait()
    volume.commit()
    if rc != 0:
        raise RuntimeError(f"Halo SFT v3 exited with code {rc}")

    elapsed = round(time.time() - t0, 1)
    if push_to_hub:
        # Write model card with Halo Competition & dataset attribution
        card = f"""---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
datasets:
- iamaakar/asl-puppet-sft-v3
tags:
- asl
- sign-language
- halo-competition
- ft-mistral
---

# Ministral-3-8B ASL Multi-Corpus SFT v3 (`{hub_model_id}`)

Post-trained from `mistralai/Ministral-3-8B-Instruct-2512-BF16` using untouched **Halo 1.3.0 SFT**
(`sft_ministral3_8b_asl_v3.yaml`) on 150,000 multi-corpus native-RTMPose ASL rows tokenized with
`fsq_v8_handsharp` (8 ASL corpora: How2Sign, OpenASL, YouTube-ASL, YouTube-SL-25, ASL STEM Wiki,
ASL-Citizen, WLASL-2000, ASL Signbank + UltraChat/GSM8K replay).

Built for the **White Circle Halo Post-Training Competition (`ft-mistral` track)**.
"""
        (Path(out_dir) / "README.md").write_text(card, encoding="utf-8")
        print(f"[sft_v3] Uploading {out_dir} to PUBLIC {hub_model_id}...", flush=True)
        HfApi(token=token).upload_folder(
            folder_path=out_dir,
            repo_id=hub_model_id,
            repo_type="model",
            ignore_patterns=["checkpoint-*", "checkpoint-*/*"],
            commit_message=f"Upload public Ministral-3-8B Multi-Corpus SFT v3 (FSQ v8, {num_train_epochs} ep, {elapsed}s)",
        )
        print(f"[sft_v3] Uploaded cleanly to https://huggingface.co/{hub_model_id}", flush=True)

    return {"hub_model_id": hub_model_id, "public": True, "elapsed_sec": elapsed, "out_dir": out_dir}


_orch_image = modal.Image.debian_slim(python_version="3.11")


@app.function(image=_orch_image, cpu=0.25, memory=512, timeout=5 * 3600)
def orchestrate_overnight_sft_v3(
    build_fc_id: str = "",
    num_train_epochs: float = 1.5,
    learning_rate: float = 2.0e-5,
) -> dict[str, Any]:
    """Server-side cloud orchestrator so training + eval run end-to-end in Modal cloud.

    1. Optionally awaits `flip_public_and_build_sft_v3` (`build_fc_id`) if provided.
    2. Spawns & awaits Halo `Ministral-3-8B` SFT v3 (`2x H100`) -> PUBLIC `iamaakar/ministral3-8b-asl-sft-v3`.
    3. Automatically runs Multi-Corpus v3 Eval (`1x L40S`) on the newly uploaded SFT v3 model!
    """
    build_res = None
    if build_fc_id:
        print(f"[overnight] Waiting server-side on dataset build {build_fc_id}...", flush=True)
        build_res = modal.FunctionCall.from_id(build_fc_id).get(timeout=3600)
        print(f"[overnight] Dataset build complete: {build_res}", flush=True)

    print("[overnight] Spawning Halo Ministral-3-8B SFT v3 (2x H100)...", flush=True)
    sft_fc = run_stage1_v3_sft.spawn(
        hub_model_id=DEFAULT_HUB_MODEL_ID,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        push_to_hub=True,
    )
    print(f"[overnight] SFT_V3_ID: {sft_fc.object_id}", flush=True)
    sft_res = sft_fc.get(timeout=4 * 3600)
    print(f"[overnight] SFT v3 complete & uploaded: {sft_res}", flush=True)

    print("[overnight] Launching automatic Multi-Corpus v3 Eval on SFT v3 (1x L40S)...", flush=True)
    eval_fn = modal.Function.from_name("asl-puppet-eval-v3", "run_eval_v3")
    eval_res = eval_fn.remote(model=DEFAULT_HUB_MODEL_ID, seed=42, tag="sft_v3_multicorpus")
    print(f"[overnight] Eval complete! Headline={eval_res.get('headline_multicorpus_v3')}", flush=True)
    return {"build": build_res, "sft": sft_res, "eval_v3": eval_res}


@app.local_entrypoint()
def main(epochs: float = 1.5, lr: float = 2.0e-5) -> None:
    res = run_stage1_v3_sft.remote(num_train_epochs=epochs, learning_rate=lr)
    print(res, flush=True)
