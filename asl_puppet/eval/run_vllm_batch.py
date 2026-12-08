"""Clean standalone subprocess runner for batched vLLM generation (zero prior CUDA/pyarrow/datasets init).

Usage:
    python -m asl_puppet.eval.run_vllm_batch \
        --model /mnt/halo/checkpoints/.../checkpoint-875 \
        --groups-json /tmp/groups.json \
        --out-json /tmp/outs.json \
        --seed 42

Input JSON schema (list of groups):
    [
      {
        "name": "fluent",
        "prompts": [[{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], ...],
        "k": 8,
        "sampling": {"temperature": 0.88, "top_p": 0.94, "repetition_penalty": 1.06, "max_tokens": 650}
      }
    ]

Output JSON schema:
    {
      "<group_name>": [["comp_0", ..., "comp_{k-1}"], ...],
      "_meta": {"model": "...", "elapsed_sec": 123.4, "counts": {"fluent": [120, 8]}}
    }
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

# CRITICAL: Force 'spawn' (never 'fork') for vLLM V1 EngineCore so Rust tokenizer / HF threads never deadlock!
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean subprocess vLLM batch generator.")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--groups-json", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    groups: list[dict[str, Any]] = json.loads(args.groups_json.read_text(encoding="utf-8"))

    # Import ONLY tokenizer + vLLM in a clean process with spawn multiprocessing.
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    print(
        f"[run_vllm_batch] Loading vLLM model={args.model} (spawn, enforce_eager={args.enforce_eager})",
        flush=True,
    )
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        enforce_eager=bool(args.enforce_eager),
        trust_remote_code=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"[run_vllm_batch] Model + tokenizer ready in {time.time() - t0:.1f}s", flush=True)

    results: dict[str, Any] = {}
    counts: dict[str, list[int]] = {}
    for g_idx, g in enumerate(groups):
        name = str(g["name"])
        prompts = g.get("prompts") or []
        k = max(1, int(g.get("k", 1)))
        sp_raw = dict(g.get("sampling") or {})
        if not prompts:
            results[name] = []
            counts[name] = [0, k]
            continue

        tg = time.time()
        rendered = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts]
        if k == 1:
            sp = SamplingParams(
                n=1,
                temperature=float(sp_raw.get("temperature", 0.0)),
                top_p=float(sp_raw.get("top_p", 0.92)),
                repetition_penalty=float(sp_raw.get("repetition_penalty", 1.0)),
                max_tokens=int(sp_raw.get("max_tokens", 512)),
                seed=args.seed + g_idx * 10007,
            )
            outs = llm.generate(rendered, sp)
            results[name] = [[o.outputs[0].text.strip()] for o in outs]
        else:
            # Replicate each prompt k times with n=1 and distinct seeds (keeps full KV prefix caching).
            exp_prompts = [p for p in rendered for _ in range(k)]
            base_cfg = {
                "temperature": float(sp_raw.get("temperature", 0.80)),
                "top_p": float(sp_raw.get("top_p", 0.94)),
                "repetition_penalty": float(sp_raw.get("repetition_penalty", 1.06)),
                "max_tokens": int(sp_raw.get("max_tokens", 512)),
            }
            exp_sps = [
                SamplingParams(n=1, seed=args.seed + g_idx * 10007 + r * 1009 + ki, **base_cfg)
                for ki in range(len(rendered))
                for r in range(k)
            ]
            outs = llm.generate(exp_prompts, exp_sps)
            grouped: list[list[str]] = []
            for j in range(len(rendered)):
                grouped.append([outs[j * k + r].outputs[0].text.strip() for r in range(k)])
            results[name] = grouped

        counts[name] = [len(rendered), k]
        print(
            f"[run_vllm_batch] Group '{name}': {len(rendered)} x K={k} DONE in {time.time() - tg:.1f}s",
            flush=True,
        )

    results["_meta"] = {
        "model": args.model,
        "elapsed_sec": round(time.time() - t0, 1),
        "counts": counts,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results), encoding="utf-8")
    print(f"[run_vllm_batch] Wrote {args.out_json} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
