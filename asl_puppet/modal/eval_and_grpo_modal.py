"""Modal evaluation & Stage-2 Offline GRPO pipeline on ``am13480`` using the cached Halo 1.3.0 Hopper image.

Reuses the exact prebuilt ``public.ecr.aws/whitecircle/halo:hopper-1.3.0`` image already cached on
``am13480`` so startup takes seconds. Provides:
  1. ``eval_base_vs_sft`` (1x H200, ~3 min): Evaluates Base Ministral-3-8B vs. Stage-1 SFT on unseen
     How2Sign ``test_v2`` (kinematics, anti-slop loop & cross-prompt diversity, live White Circle
     5-policy verdicts, and 30 side-by-side D3 viewer clips), uploading to ``iamaakar/asl/eval/``.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-eval-grpo"
DATA_REPO = "iamaakar/asl"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
SFT_MODEL = "/mnt/halo/checkpoints/sft-ministral3-8b-asl-puppet"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
wc_secret = modal.Secret.from_name("whitecircle-secret")

_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

# Identical base layers to train_halo_sft_modal.py so Modal reuses the cached 45 GB image with zero rebuild
image = (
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
)


def _run_eval_cmd(
    model_id: str,
    out_dir: Path,
    *,
    max_clips: int,
    seed: int,
    temperature: float = 0.75,
    top_p: float = 0.92,
    run_whitecircle: bool,
    whitecircle_samples: int = 50,
    batch_size: int = 16,
) -> dict[str, Any]:
    cmd = [
        "python",
        "/root/asl_puppet/eval/eval_asl_model.py",
        "--model",
        model_id,
        "--hf-data-repo",
        DATA_REPO,
        "--backend",
        "hf",
        "--batch-size",
        str(batch_size),
        "--max-clips",
        str(max_clips),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--seed",
        str(seed),
        "--output-dir",
        str(out_dir),
        "--max-viewer-clips",
        "30",
    ]
    if run_whitecircle:
        cmd.extend(["--whitecircle", "--whitecircle-samples", str(whitecircle_samples)])
    subprocess.run(cmd, check=True)
    return json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret, wc_secret],
    timeout=3600,
)
def eval_model_on_test(
    model_id: str = SFT_MODEL,
    tag: str = "sft_stage1_v1",
    max_clips: int = 120,
    seed: int = 42,
    temperature: float = 0.75,
    top_p: float = 0.92,
    run_whitecircle: bool = True,
    whitecircle_samples: int = 40,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run eval_asl_model.py on 1x H200 and upload summary + samples + D3 viewer JSONs to HF."""
    from huggingface_hub import HfApi

    for subdir in ("hf", "hf/datasets", "tmp"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    out_dir = Path(f"/tmp/eval_{tag}_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = _run_eval_cmd(
        model_id,
        out_dir,
        max_clips=max_clips,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        run_whitecircle=run_whitecircle,
        whitecircle_samples=whitecircle_samples,
        batch_size=batch_size,
    )

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if token:
        HfApi(token=token).upload_folder(
            folder_path=str(out_dir),
            path_in_repo=f"eval/{tag}_s{seed}",
            repo_id=DATA_REPO,
            repo_type="dataset",
            commit_message=f"Upload {tag} seed={seed} eval ({max_clips} test_v2 clips)",
        )
    volume.commit()
    return summary


@app.local_entrypoint()
def main(
    max_clips: int = 120,
    seed: int = 42,
    temperature: float = 0.75,
    top_p: float = 0.92,
    tag: str = "sft_stage1_t075",
    eval_base: bool = False,
) -> None:
    """Evaluate Stage-1 SFT (and optionally Base) on Modal H200."""
    f_sft = eval_model_on_test.spawn(
        model_id=SFT_MODEL,
        tag=tag,
        max_clips=max_clips,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        run_whitecircle=True,
        whitecircle_samples=40,
        batch_size=16,
    )
    f_base = (
        eval_model_on_test.spawn(
            model_id=BASE_MODEL,
            tag="base_ministral3_8b",
            max_clips=min(max_clips, 64),
            seed=seed,
            run_whitecircle=True,
            whitecircle_samples=20,
            batch_size=16,
        )
        if eval_base
        else None
    )

    res: dict[str, Any] = {"sft_stage1_v1": f_sft.get()}
    if f_base is not None:
        res["base_ministral3_8b"] = f_base.get()
    print("\n=== BASE vs STAGE-1 SFT (UNSEEN test_v2) ===")
    print(json.dumps(res, indent=2))
