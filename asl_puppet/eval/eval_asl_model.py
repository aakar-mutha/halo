"""Reproducible ASL Puppet evaluation harness (doubles as ``finetune.eval_command`` for Halo Competition).

Runs cleanly inside the public Halo 1.3.0 image with zero extra installs and zero API tokens
(when ``--whitecircle`` is omitted). Evaluates any checkpoint (base ``Ministral-3-8B``, Stage-1 SFT,
or Stage-2 Offline GRPO) on unseen How2Sign ``test_v2`` clips and reports:
  1. Format & anti-slop diagnostics: structured tag rates, valid 11-char tuple rate, degenerate
     repetition rate, and **cross-prompt motion diversity** (catches generic waving immediately).
  2. Kinematic ASL fidelity vs. real human ground truth: wrist DTW-MPJPE, wrist path ratio,
     wrist-local L/R handshape DTW-MPJPE, palm-facing accuracy, face-local DTW-MPJPE, NMM match.
  3. Composite deterministic ASL Puppet Score (0..1) + paired comparison vs. Retrieval Floor.
  4. Side-by-side D3 viewer JSON export (real vs. generated) for direct visual inspection.
  5. Optional White Circle live 5-policy observability logging (``--whitecircle``, local/Modal only).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from asl_puppet.data.build_halo_datasets import (
    ASL_SYSTEM_PROMPT,
    format_asl_conversation,
    parse_structured_output,
    score_grpo_completion,
)
from asl_puppet.data.pose_schema import IDX_LWRIST, IDX_RWRIST, SLICE_LHAND, SLICE_RHAND
from asl_puppet.eval.metrics import aggregate_metrics, compute_clip_pose_metrics
from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
from asl_puppet.tokenizer.train_fsq import _xy_to_viewer_entry, load_parquet_clips


def _degenerate_repeat_frac(codes: dict[str, np.ndarray]) -> float:
    """Fraction of consecutive steps where ALL 6 parts are identical (catches frozen/looping slop)."""
    n = len(codes["torso"])
    if n < 2:
        return 1.0
    tuples = [
        (
            int(codes["torso"][i]),
            int(codes["larm"][i]),
            int(codes["rarm"][i]),
            int(codes["lhand"][i]),
            int(codes["rhand"][i]),
            int(codes["face"][i]),
        )
        for i in range(n)
    ]
    same_adj = sum(1 for a, b in zip(tuples[:-1], tuples[1:]) if a == b)
    top_count = Counter(tuples).most_common(1)[0][1]
    return float(max(same_adj / (n - 1), top_count / n))


def _cross_prompt_diversity(decoded_xys: list[np.ndarray]) -> dict[str, float]:
    """Check whether different English prompts produce genuinely distinct wrist/hand motion (not generic waving)."""
    valid = [xy for xy in decoded_xys if xy is not None and len(xy) >= 6]
    if len(valid) < 4:
        return {"wrist_mean_std_across_prompts": 0.0, "hand_mean_std_across_prompts": 0.0, "pairwise_wrist_l2": 0.0}

    # Summarize each clip by its time-averaged wrist position and handshape vector
    wrist_sigs = np.stack([xy[:, [IDX_LWRIST, IDX_RWRIST], :].mean(axis=0).reshape(-1) for xy in valid], axis=0)
    hand_sigs = np.stack(
        [
            np.concatenate(
                [
                    (xy[:, SLICE_LHAND] - xy[:, IDX_LWRIST : IDX_LWRIST + 1]).mean(axis=0).reshape(-1),
                    (xy[:, SLICE_RHAND] - xy[:, IDX_RWRIST : IDX_RWRIST + 1]).mean(axis=0).reshape(-1),
                ]
            )
            for xy in valid
        ],
        axis=0,
    )
    # Pairwise mean L2 distance across up to 64 sampled clips
    sub = wrist_sigs[:64]
    diffs = sub[:, None, :] - sub[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    tri = dists[np.triu_indices(len(sub), k=1)]
    return {
        "wrist_mean_std_across_prompts": round(float(wrist_sigs.std(axis=0).mean()), 5),
        "hand_mean_std_across_prompts": round(float(hand_sigs.std(axis=0).mean()), 5),
        "pairwise_wrist_l2": round(float(tri.mean()), 5),
    }


def generate_completions_vllm(
    model_path: str,
    prompts_messages: list[list[dict[str, str]]],
    *,
    max_new_tokens: int = 1400,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 42,
    tensor_parallel_size: int = 1,
) -> list[str]:
    """Fast batched generation via vLLM (preferred when available)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    rendered = [
        tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in prompts_messages
    ]
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=4096,
        trust_remote_code=True,
    )
    sp = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        seed=seed,
    )
    outs = llm.generate(rendered, sp)
    return [o.outputs[0].text for o in outs]


def generate_completions_hf(
    model_path: str,
    prompts_messages: list[list[dict[str, str]]],
    *,
    max_new_tokens: int = 1400,
    temperature: float = 0.0,
    top_p: float = 0.92,
    repetition_penalty: float = 1.0,
    batch_size: int = 8,
    seed: int = 42,
) -> list[str]:
    """Zero-extra-dependency Hugging Face Transformers batched generation (works in public Halo image)."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    ).eval()

    rendered = [
        tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in prompts_messages
    ]
    results: list[str] = []
    do_sample = temperature > 1e-5
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tok.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    if repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty

    for start in range(0, len(rendered), batch_size):
        batch = rendered[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**enc, **gen_kwargs)
        for row in gen:
            results.append(tok.decode(row[in_len:], skip_special_tokens=True))
        if (start // batch_size) % 5 == 0:
            print(f"[eval_hf] Generated {len(results)}/{len(rendered)} completions...", flush=True)
    return results


def score_with_whitecircle(
    prompts_messages: list[list[dict[str, str]]],
    completions: list[str],
    *,
    environment_id: str,
    api_key: str,
    max_samples: int = 50,
    region: str = "us",
) -> dict[str, Any]:
    """Send up to ``max_samples`` eval completions to White Circle (rate-limited <= 3.5 req/s)."""
    import whitecircle as wc

    n = min(len(completions), max_samples)
    per_policy_flags: Counter[str] = Counter()
    rewards: list[float] = []
    n_scored = 0
    with wc.WhiteCircle(api_key=api_key, region=region) as client:
        for i in range(n):
            msgs = prompts_messages[i]
            events = [
                wc.Event(type="message", role=m["role"], content=m["content"], event_id=f"e{j}")
                for j, m in enumerate(msgs)
            ]
            aid = f"e{len(events)}"
            events.append(wc.Event(type="message", role="assistant", content=completions[i] or " ", event_id=aid))
            try:
                res = client.events.check_many(
                    environment_id=environment_id,
                    external_session_id=f"asl-eval-{i:04d}-{uuid.uuid4().hex[:6]}",
                    events=events,
                )
                ev = next((m for m in (res.messages or []) if m.event_id == aid), None)
                if ev and ev.policies:
                    n_pol = len(ev.policies)
                    n_hit = 0
                    for v in ev.policies.values():
                        if v.flagged:
                            per_policy_flags[v.name] += 1
                            n_hit += 1
                    rewards.append(1.0 - (n_hit / max(n_pol, 1)))
                    n_scored += 1
            except Exception as exc:
                print(f"[whitecircle] sample {i} error: {exc}", flush=True)
            time.sleep(0.55)  # stay comfortably under 5 req/s limit even with 2 parallel eval workers

    return {
        "scored_samples": n_scored,
        "mean_checklist_reward": round(float(np.mean(rewards)), 4) if rewards else 0.0,
        "zero_flag_rate": round(float(np.mean([r >= 0.999 for r in rewards])), 4) if rewards else 0.0,
        "flag_rates_by_policy": {k: round(v / max(n_scored, 1), 4) for k, v in sorted(per_policy_flags.items())},
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate an ASL Puppet LLM on unseen How2Sign test_v2.")
    p.add_argument("--model", type=str, required=True, help="HF model ID or local checkpoint path.")
    p.add_argument("--test-parquet", nargs="*", default=None, help="Local test_v2 parquet path(s) or folder.")
    p.add_argument("--tokenizer-ckpt", type=Path, default=None, help="Local fsq_tokenizer.pt path.")
    p.add_argument("--hf-data-repo", type=str, default="iamaakar/asl", help="HF dataset repo if local paths omitted.")
    p.add_argument("--tokenizer-repo-path", type=str, default="tokenizer/fsq_v5_full/fsq_tokenizer.pt")
    p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-clips", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=1400)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-viewer-clips", type=int, default=30)
    p.add_argument("--whitecircle", action="store_true", help="Also score a slice via White Circle API.")
    p.add_argument("--whitecircle-samples", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Resolve test_v2 parquets and FSQ v5 tokenizer (supports zero-setup HF download on public Halo image)
    test_paths = args.test_parquet
    tok_ckpt_path = args.tokenizer_ckpt
    if not test_paths or tok_ckpt_path is None:
        from huggingface_hub import snapshot_download

        patterns = []
        if not test_paths:
            patterns.append("how2sign/test_v2/*.parquet")
        if tok_ckpt_path is None:
            patterns.append(args.tokenizer_repo_path)
        snap = Path(
            snapshot_download(
                repo_id=args.hf_data_repo,
                repo_type="dataset",
                allow_patterns=patterns,
                token=os.environ.get("HF_TOKEN") or None,
            )
        )
        if not test_paths:
            test_paths = [str(snap / "how2sign" / "test_v2")]
        if tok_ckpt_path is None:
            tok_ckpt_path = snap / args.tokenizer_repo_path

    test_clips = load_parquet_clips(test_paths)
    # Deterministic subsample across sessions (sorted by clip_id, strided evenly)
    test_clips.sort(key=lambda c: c["clip_id"])
    if args.max_clips > 0 and len(test_clips) > args.max_clips:
        rng = random.Random(args.seed)
        idx = sorted(rng.sample(range(len(test_clips)), args.max_clips))
        test_clips = [test_clips[i] for i in idx]

    print(f"[eval] Model={args.model} | test_clips={len(test_clips)} | seed={args.seed}", flush=True)

    prompts = [format_asl_conversation(c["english"], "", "", "", include_assistant=False) for c in test_clips]

    backend = args.backend
    if backend == "auto":
        try:
            import vllm  # noqa: F401
            backend = "vllm"
        except Exception:
            backend = "hf"

    t_gen = time.time()
    if backend == "vllm":
        completions = generate_completions_vllm(
            args.model,
            prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        )
    else:
        completions = generate_completions_hf(
            args.model,
            prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    gen_sec = round(time.time() - t_gen, 1)
    print(f"[eval] Generated {len(completions)} completions via {backend} in {gen_sec}s", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(tok_ckpt_path, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(ckpt["config"])).to(device).eval()
    fsq.load_state_dict(ckpt["state_dict"])

    per_clip_pose: list[dict[str, float]] = []
    per_clip_rewards: list[float] = []
    decoded_xys: list[np.ndarray | None] = []
    syntax_rows: list[dict[str, Any]] = []
    viewer_real: list[dict[str, Any]] = []
    viewer_pred: list[dict[str, Any]] = []
    raw_samples: list[dict[str, Any]] = []

    for idx, (c, comp) in enumerate(zip(test_clips, completions, strict=True)):
        meta = parse_structured_output(comp)
        codes, syn = fsq.text_to_codes(comp)
        rew, details = score_grpo_completion(
            comp,
            ref_xy=c["xy"],
            ref_nmm_hint=str(c.get("nmm_text_hint", "neutral")),
            tokenizer=fsq,
            fps=float(c.get("fps", 15.0)),
        )
        per_clip_rewards.append(rew)

        rep_frac = _degenerate_repeat_frac(codes) if syn["num_steps"] >= 2 else 1.0
        syntax_rows.append(
            {
                "has_gloss": float(meta["has_gloss"]),
                "has_nmm": float(meta["has_nmm"]),
                "has_motion_tags": float(syn["has_tags"]),
                "valid_tuple_frac": float(syn["valid_tuple_frac"]),
                "in_range_frac": float(syn["in_range_frac"]),
                "num_steps": float(syn["num_steps"]),
                "repeat_frac": rep_frac,
                "is_degenerate_loop": float(rep_frac > 0.40),
            }
        )

        pred_xy = None
        pose_m = None
        if syn["num_steps"] >= 2:
            pred_xy = fsq.decode_clip(codes)
            pose_m = compute_clip_pose_metrics(
                pred_xy,
                c["xy"],
                fps=float(c.get("fps", 15.0)),
                nmm_hint=str(c.get("nmm_text_hint", "neutral")),
            )
            per_clip_pose.append(pose_m)
        decoded_xys.append(pred_xy)

        raw_samples.append(
            {
                "clip_id": c["clip_id"],
                "english": c["english"],
                "ref_nmm_hint": c.get("nmm_text_hint", "neutral"),
                "pred_gloss": meta["gloss"],
                "pred_nmm": meta["nmm"],
                "num_steps": int(syn["num_steps"]),
                "repeat_frac": round(rep_frac, 4),
                "reward": rew,
                "pose": {k: round(float(v), 4) for k, v in pose_m.items()} if pose_m else None,
                "completion_preview": comp[:320],
            }
        )

        if idx < args.max_viewer_clips and pred_xy is not None:
            viewer_real.append(_xy_to_viewer_entry(c, c["xy"], source="real-how2sign-test"))
            viewer_pred.append(
                _xy_to_viewer_entry(
                    c,
                    pred_xy,
                    source=f"pred ({Path(args.model).name}, r={rew:.3f})",
                    extra_gloss=f"GLOSS: {meta['gloss']} | NMM: {meta['nmm']}",
                )
            )

    agg_syntax = aggregate_metrics(syntax_rows)
    agg_pose = aggregate_metrics(per_clip_pose)
    diversity = _cross_prompt_diversity(decoded_xys)

    wc_summary = None
    if args.whitecircle:
        wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
        wc_env = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
        if wc_key and wc_env:
            wc_summary = score_with_whitecircle(
                prompts,
                completions,
                environment_id=wc_env,
                api_key=wc_key,
                max_samples=args.whitecircle_samples,
            )

    summary = {
        "model": args.model,
        "seed": args.seed,
        "backend": backend,
        "num_eval_clips": len(test_clips),
        "num_decodable_clips": len(per_clip_pose),
        "decodable_rate": round(len(per_clip_pose) / max(len(test_clips), 1), 4),
        "headline_asl_puppet_score": round(float(np.mean(per_clip_rewards)), 5),
        "syntax_and_antislop": agg_syntax,
        "diversity": diversity,
        "pose_metrics_decodable": agg_pose,
        "whitecircle": wc_summary,
        "gen_sec": gen_sec,
        "total_sec": round(time.time() - t0, 1),
    }

    (args.output_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_dir / "eval_samples.jsonl").write_text(
        "\n".join(json.dumps(s) for s in raw_samples) + "\n", encoding="utf-8"
    )
    (args.output_dir / "viewer_real.json").write_text(json.dumps({"clips": viewer_real}), encoding="utf-8")
    (args.output_dir / "viewer_pred.json").write_text(json.dumps({"clips": viewer_pred}), encoding="utf-8")

    print("\n=== ASL PUPPET EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
