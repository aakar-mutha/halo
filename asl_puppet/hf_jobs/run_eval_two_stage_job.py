"""Run reproducible 3-seed `eval_two_stage.py` inside untouched `halo:hopper-1.3.0` on HF Jobs `1x H200`.

Verifies our exact competition `finetune.eval_command` (zero extra installs, zero API keys for eval!)
and uploads the resulting 3-seed JSON + side-by-side viewer clips to `iamaakar/asl/eval_two_stage/`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="e.g. ft_mistral_3b or ft_hf_qwen3_4b")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", default=["42", "43", "44"])
    args = ap.parse_args()

    out_dir = Path("/tmp/eval_two_stage") / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.tag}_3seed.json"
    viewer_dir = out_dir / "viewer"

    env = os.environ.copy()
    env["PYTHONPATH"] = "/code:/workspace"
    # Run with HF_TOKEN stripped during eval to prove 100% public reproducibility!
    eval_env = {k: v for k, v in env.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "WHITECIRCLE_API_KEY")}

    cmd = [
        sys.executable,
        "-m",
        "asl_puppet.eval.eval_two_stage",
        "--models",
        *args.models,
        "--seeds",
        *args.seeds,
        "--out-json",
        str(out_json),
        "--save-viewer-dir",
        str(viewer_dir),
    ]
    print(f"[eval_job] Running exact competition eval_command (zero tokens): {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=eval_env)

    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
        api.upload_folder(
            folder_path=str(out_dir),
            path_in_repo=f"eval_two_stage/{args.tag}",
            repo_id="iamaakar/asl",
            repo_type="dataset",
            commit_message=f"Upload 3-seed eval_two_stage results ({args.tag})",
        )
        print(f"[eval_job] Uploaded results -> iamaakar/asl/eval_two_stage/{args.tag}", flush=True)


if __name__ == "__main__":
    main()
