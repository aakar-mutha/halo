"""Modal Stage-2 Offline GRPO pipeline (deployed server-side on ``am13480``).

Specifically engineered to eliminate the two remaining Stage-1 SFT bugs caught by our anti-slop
evaluator and White Circle:
  1. 89% truncation / 2-step resting oscillation (``White Circle · Degenerate repetition or
     truncated motion = 81.6%``, ``has_motion_tags = 10.9%``, ``duration_ratio = 4.51x``).
  2. Timid arm amplitude (``wrist_path_ratio = 0.453``) and dampened facial NMM dynamics.

End-to-end server-side pipeline (``orchestrate_stage2``):
  1. ``generate_rollouts_vllm`` (1x H200, ``halo:vllm-0.32.0-1.3.0``, ~3 min):
     Generates K=8 rollouts across 600 diverse deduped ``train_v2`` prompts (4 at rep_pen=1.00 +
     4 at rep_pen=1.08 so every group contains clean-stopping expressive completions alongside
     oscillating/truncated negatives).
  2. ``score_and_push_grpo`` (1x L4, ~10 min):
     Scores all 4,800 rollouts with deterministic D3 kinematics + hard clean-stop ``</motion>``
     gate + 2-step oscillation detector + live **White Circle 5-policy checklist** (rate-limited
     cleanly at <= 3.5 req/s), filters to high-signal groups, pushes private ``iamaakar/asl-puppet-grpo``.
  3. ``run_stage2_offline_grpo`` (2x H200, cached ``halo:hopper-1.3.0``, ~15-20 min):
     Runs untouched **Halo 1.3.0 Offline GRPO** (``loss_type: grpo``, ``best_completion_emphasis: 2.0``,
     ``kl_beta: 0.02``) and pushes private ``iamaakar/ministral3-8b-asl-puppet-grpo``.
  4. ``eval_stage2_on_test`` (1x H200, ~4 min):
     Evaluates Stage-2 GRPO on the EXACT same unseen ``test_v2`` split at ``temp=0.75, rep_pen=1.0``
     (zero inference hacks!) + live White Circle 5-policy check + 30 D3 viewer clips.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-stage2-grpo"
DATA_REPO = "iamaakar/asl"
SFT_DATA_REPO = "iamaakar/asl-puppet-sft"
GRPO_DATA_REPO = "iamaakar/asl-puppet-grpo"
SFT_CKPT_VOL = "/mnt/halo/checkpoints/sft-ministral3-8b-asl-puppet"
GRPO_CKPT_VOL = "/mnt/halo/checkpoints/grpo-ministral3-8b-asl-puppet"
GRPO_HUB_MODEL_ID = "iamaakar/ministral3-8b-asl-puppet-grpo"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
wc_secret = modal.Secret.from_name("whitecircle-secret")

_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]
_GRPO_CONFIG_LOCAL = _REPO_ASL_PUPPET / "configs" / "offline_grpo_ministral3_8b_asl.yaml"

# 1. Prebuilt Halo vLLM image for ultra-fast K=8 rollout generation (~5k tok/s on H200)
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

# 2. Lightweight PyTorch + White Circle image for kinematic + White Circle reward scoring on L4
score_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "scipy", "pyarrow", "huggingface_hub", "whitecircle")
    .env({"PYTHONPATH": "/root", "HF_HOME": "/tmp/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)

# 3. Cached Halo 1.3.0 Hopper training image (reuses existing cached layer on am13480!)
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
    .add_local_file(str(_GRPO_CONFIG_LOCAL), remote_path="/root/offline_grpo_ministral3_8b_asl.yaml")
)


def _get_hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")
    return tok


def _unique_step_ratio(codes: dict[str, Any]) -> float:
    """Fraction of distinct 6-part steps in a clip (catches BOTH 1-step and 2-step resting oscillations)."""
    n = len(codes["torso"])
    if n < 2:
        return 0.0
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
    # Also detect 2-step ping-pong oscillations (a, b, a, b, ...)
    same_lag2 = sum(1 for i in range(2, n) if tuples[i] == tuples[i - 2]) / max(n - 2, 1)
    uniq = len(set(tuples)) / n
    return float(min(uniq, 1.0 - same_lag2))


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
)
def generate_rollouts_vllm(
    num_prompts: int = 600,
    k_per_prompt: int = 8,
    seed: int = 42,
    max_tokens: int = 1100,
) -> dict[str, Any]:
    """Generate K=8 diverse rollouts per prompt via vLLM on 1x H200 and save to Modal Volume."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from asl_puppet.data.build_halo_datasets import format_asl_conversation

    t0 = time.time()
    rng = random.Random(seed)
    token = _get_hf_token()

    # Load clean deduplicated ASL train prompts from iamaakar/asl-puppet-sft (0% eval overlap guaranteed)
    sft_pq = hf_hub_download(
        repo_id=SFT_DATA_REPO,
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
        token=token,
    )
    tbl = pq.read_table(sft_pq, columns=["clip_id", "source", "english", "gloss", "nmm", "num_motion_steps"])
    asl_rows = [
        r for r in tbl.to_pylist()
        if r["source"] == "asl" and 6 <= int(r["num_motion_steps"]) <= 65 and (r.get("english") or "").strip()
    ]

    # Stratify: upsample questions & negations (35%) + diverse normal signing (65%)
    nmm_rich = [r for r in asl_rows if r.get("nmm") and r["nmm"] != "neutral"]
    neutral_rows = [r for r in asl_rows if not r.get("nmm") or r["nmm"] == "neutral"]
    rng.shuffle(nmm_rich)
    rng.shuffle(neutral_rows)
    n_rich = min(int(num_prompts * 0.35), len(nmm_rich))
    selected = nmm_rich[:n_rich] + neutral_rows[: num_prompts - n_rich]
    rng.shuffle(selected)
    print(
        f"[rollouts] Selected {len(selected)} prompts ({n_rich} NMM-rich, {len(selected) - n_rich} neutral) "
        f"from {len(asl_rows)} eligible train clips",
        flush=True,
    )

    volume.reload()

    # Copy top-level checkpoint files to fast local NVMe so safetensors mmap never stalls on FUSE Volume.
    import shutil

    local_model_dir = Path("/tmp/sft_model")
    if local_model_dir.exists():
        shutil.rmtree(local_model_dir)
    local_model_dir.mkdir(parents=True, exist_ok=True)
    t_cp = time.time()
    src_dir = Path(SFT_CKPT_VOL)
    copied_bytes = 0
    for item in sorted(src_dir.iterdir()):
        if item.is_file():
            shutil.copy2(item, local_model_dir / item.name)
            copied_bytes += item.stat().st_size
    print(
        f"[rollouts] Staged {copied_bytes / 1e9:.2f} GB checkpoint to {local_model_dir} in {time.time() - t_cp:.1f}s",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(str(local_model_dir), trust_remote_code=True)
    prompt_msgs = [format_asl_conversation(r["english"], "", "", "", include_assistant=False) for r in selected]
    rendered = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompt_msgs]

    t_init = time.time()
    llm = LLM(
        model=str(local_model_dir),
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0},
        trust_remote_code=True,
    )
    print(f"[rollouts] vLLM engine ready in {time.time() - t_init:.1f}s", flush=True)

    k_plain = k_per_prompt // 2
    k_reppen = k_per_prompt - k_plain

    sp_plain = SamplingParams(
        n=k_plain,
        temperature=0.85,
        top_p=0.95,
        repetition_penalty=1.0,
        max_tokens=max_tokens,
        seed=seed,
    )
    sp_reppen = SamplingParams(
        n=k_reppen,
        temperature=0.85,
        top_p=0.95,
        repetition_penalty=1.08,
        max_tokens=max_tokens,
        seed=seed + 1000,
    )

    def _chunked_generate(tag: str, sp: Any, chunk_size: int = 150) -> list[Any]:
        all_outs: list[Any] = []
        n_chunks = (len(rendered) + chunk_size - 1) // chunk_size
        t_pass = time.time()
        for ci in range(n_chunks):
            sl = rendered[ci * chunk_size : (ci + 1) * chunk_size]
            tc = time.time()
            chunk_outs = llm.generate(sl, sp, use_tqdm=False)
            all_outs.extend(chunk_outs)
            n_toks = sum(len(o.token_ids) for req in chunk_outs for o in req.outputs)
            dt = max(time.time() - tc, 1e-3)
            print(
                f"[rollouts] {tag} chunk {ci + 1}/{n_chunks}: {len(chunk_outs)} prompts, "
                f"{n_toks} tok in {dt:.1f}s ({n_toks / dt:.0f} tok/s, elapsed={time.time() - t_pass:.1f}s)",
                flush=True,
            )
        return all_outs

    t_gen = time.time()
    outs_a = _chunked_generate("rep=1.00", sp_plain)
    outs_b = _chunked_generate("rep=1.08", sp_reppen)
    gen_sec = round(time.time() - t_gen, 1)

    out_dir = Path("/mnt/halo/grpo")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rollouts_r1_raw.jsonl"

    closed_plain = closed_reppen = total_plain = total_reppen = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for r, msgs, oa, ob in zip(selected, prompt_msgs, outs_a, outs_b, strict=True):
            comps_a = [o.text for o in oa.outputs]
            comps_b = [o.text for o in ob.outputs]
            closed_plain += sum("</motion>" in c.lower() for c in comps_a)
            closed_reppen += sum("</motion>" in c.lower() for c in comps_b)
            total_plain += len(comps_a)
            total_reppen += len(comps_b)
            rec = {
                "clip_id": r["clip_id"],
                "english": r["english"],
                "ref_gloss": r["gloss"],
                "ref_nmm": r["nmm"],
                "ref_steps": int(r["num_motion_steps"]),
                "prompt": msgs,
                "completions": comps_a + comps_b,
            }
            fout.write(json.dumps(rec) + "\n")

    volume.commit()
    summary = {
        "num_prompts": len(selected),
        "k_per_prompt": k_per_prompt,
        "total_completions": total_plain + total_reppen,
        "closed_motion_rate_plain": round(closed_plain / max(total_plain, 1), 4),
        "closed_motion_rate_reppen108": round(closed_reppen / max(total_reppen, 1), 4),
        "gen_sec": gen_sec,
        "total_sec": round(time.time() - t0, 1),
        "rollouts_path": str(out_path),
    }
    print("[rollouts] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=score_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=7200,
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret, wc_secret],
)
def score_and_push_grpo(
    wc_budget: int = 1600,
    wc_weight: float = 0.25,
    min_reward_spread: float = 0.08,
) -> dict[str, Any]:
    """Score K=8 rollouts with D3 kinematics + clean-stop/anti-oscillation gates + live White Circle."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import whitecircle as wc
    from huggingface_hub import HfApi, snapshot_download

    from asl_puppet.data.build_halo_datasets import score_grpo_completion
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    volume.reload()
    raw_path = Path("/mnt/halo/grpo/rollouts_r1_raw.jsonl")
    raw_rows = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    needed_ids = {r["clip_id"] for r in raw_rows}
    print(f"[score_grpo] Loaded {len(raw_rows)} prompt groups ({sum(len(r['completions']) for r in raw_rows)} rollouts)", flush=True)

    token = _get_hf_token()
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=["how2sign/train_v2/*.parquet", "tokenizer/fsq_v5_full/fsq_tokenizer.pt"],
            token=token,
        )
    )

    device = torch.device("cuda")
    ckpt = torch.load(snap / "tokenizer" / "fsq_v5_full" / "fsq_tokenizer.pt", map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(ckpt["config"])).to(device).eval()
    fsq.load_state_dict(ckpt["state_dict"])

    # Load only the ~600 ground-truth clips we need (fast, tiny RAM)
    ref_map: dict[str, dict[str, Any]] = {}
    for pf in sorted((snap / "how2sign" / "train_v2").glob("*.parquet")):
        tbl = pq.read_table(pf, columns=["clip_id", "fps", "xy_f16", "xy_shape", "nmm_text_hint"])
        for row in tbl.to_pylist():
            cid = row["clip_id"]
            if cid in needed_ids:
                shape = tuple(row["xy_shape"])
                xy = np.frombuffer(row["xy_f16"], dtype=np.float16).reshape(shape).astype(np.float32)
                ref_map[cid] = {
                    "xy": xy,
                    "fps": float(row.get("fps", 15.0)),
                    "nmm_text_hint": str(row.get("nmm_text_hint", "neutral")),
                }
    print(f"[score_grpo] Matched {len(ref_map)}/{len(needed_ids)} reference pose clips", flush=True)

    # Pass 1: Deterministic D3 kinematic + hard clean-stop + anti-oscillation score for all rollouts
    kin_scored: list[dict[str, Any]] = []
    n_clean_stop = 0
    n_total = 0
    for rec in raw_rows:
        ref = ref_map.get(rec["clip_id"])
        if ref is None:
            continue
        k_rewards = []
        meta_flags = []
        for comp in rec["completions"]:
            n_total += 1
            codes, syn = fsq.text_to_codes(comp)
            base_rew, det = score_grpo_completion(
                comp,
                ref_xy=ref["xy"],
                ref_nmm_hint=ref["nmm_text_hint"],
                tokenizer=fsq,
                fps=ref["fps"],
            )
            has_close = bool(syn["has_tags"])
            uniq_r = _unique_step_ratio(codes) if syn["num_steps"] >= 2 else 0.0
            if has_close:
                n_clean_stop += 1

            # Sharp anti-slop reward shaping:
            # 1. Hard penalty for failing to close </motion> (kills 81.6% truncation bug!)
            # 2. Hard penalty for 1-step or 2-step resting oscillation
            # 3. Extra bonus for full expressive wrist_path_ratio + calibrated duration
            r_shaped = base_rew
            if not has_close:
                r_shaped *= 0.35
            if uniq_r < 0.35:
                r_shaped *= 0.45
            else:
                r_shaped = min(1.0, r_shaped + 0.06 * min(uniq_r, 0.85))
            if has_close and det.get("dur_score", 0.0) >= 0.65 and det.get("path_score", 0.0) >= 0.65:
                r_shaped = min(1.0, r_shaped + 0.08)

            k_rewards.append(round(float(np.clip(r_shaped, 0.0, 1.0)), 5))
            meta_flags.append({"has_close": has_close, "uniq_r": round(uniq_r, 3), "base": base_rew})

        kin_scored.append({**rec, "kin_rewards": k_rewards, "meta_flags": meta_flags})

    print(
        f"[score_grpo] Pass 1 kinematic done in {time.time() - t0:.1f}s | "
        f"clean_stop={n_clean_stop}/{n_total} ({n_clean_stop/max(n_total,1):.1%})",
        flush=True,
    )

    # Pass 2: Live White Circle 5-policy checklist scoring on up to wc_budget rollouts
    # Prioritize complete groups (all K=8 of each group so within-group White Circle comparison is apples-to-apples!)
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    wc_env = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    wc_scored_groups = 0
    wc_total_calls = 0
    wc_policy_flags: Counter[str] = Counter()

    # Sort groups so groups with at least 1 clean stop come first for White Circle budget
    kin_scored.sort(key=lambda g: (sum(m["has_close"] for m in g["meta_flags"]) > 0, max(g["kin_rewards"]) - min(g["kin_rewards"])), reverse=True)

    if wc_key and wc_env and wc_budget > 0:
        max_wc_groups = wc_budget // max(len(kin_scored[0]["completions"]), 1) if kin_scored else 0
        print(f"[score_grpo] Pass 2: Scoring {min(max_wc_groups, len(kin_scored))} full K=8 groups via White Circle (<=3.5 req/s)...", flush=True)
        with wc.WhiteCircle(api_key=wc_key, region="us") as client:
            for g_idx, g in enumerate(kin_scored[:max_wc_groups]):
                wc_scores: list[float | None] = []
                for c_idx, comp in enumerate(g["completions"]):
                    events = [
                        wc.Event(type="message", role=m["role"], content=m["content"], event_id=f"e{j}")
                        for j, m in enumerate(g["prompt"])
                    ]
                    aid = f"e{len(events)}"
                    events.append(wc.Event(type="message", role="assistant", content=comp or " ", event_id=aid))
                    score_val: float | None = None
                    try:
                        res = client.events.check_many(
                            environment_id=wc_env,
                            external_session_id=f"asl-grpo-g{g_idx:04d}-c{c_idx}-{uuid.uuid4().hex[:5]}",
                            events=events,
                        )
                        ev = next((m for m in (res.messages or []) if m.event_id == aid), None)
                        if ev and ev.policies:
                            n_pol = len(ev.policies)
                            n_hit = 0
                            for v in ev.policies.values():
                                if v.flagged:
                                    wc_policy_flags[v.name] += 1
                                    n_hit += 1
                            score_val = 1.0 - (n_hit / max(n_pol, 1))
                            wc_total_calls += 1
                    except Exception as exc:
                        if wc_total_calls < 5:
                            print(f"[whitecircle] warn g={g_idx} c={c_idx}: {exc}", flush=True)
                    wc_scores.append(score_val)
                    time.sleep(0.30)
                g["wc_rewards"] = wc_scores
                wc_scored_groups += 1
                if (g_idx + 1) % 25 == 0:
                    print(f"[whitecircle] Scored {g_idx + 1}/{min(max_wc_groups, len(kin_scored))} groups ({wc_total_calls} calls)", flush=True)

    # Blend rewards and emit exact Halo Offline GRPO format: (prompt, completions, rewards)
    grpo_rows: list[dict[str, Any]] = []
    dropped_low_spread = 0
    for g in kin_scored:
        final_rewards = []
        wc_list = g.get("wc_rewards") or [None] * len(g["completions"])
        for kr, wr in zip(g["kin_rewards"], wc_list, strict=True):
            if wr is not None:
                r_blend = (1.0 - wc_weight) * kr + wc_weight * wr
            else:
                r_blend = kr
            final_rewards.append(round(float(np.clip(r_blend, 0.0, 1.0)), 5))

        if (max(final_rewards) - min(final_rewards)) < min_reward_spread:
            dropped_low_spread += 1
            continue

        grpo_rows.append(
            {
                "prompt": g["prompt"],
                "completions": [[{"role": "assistant", "content": c}] for c in g["completions"]],
                "rewards": final_rewards,
            }
        )

    out_dir = Path("/tmp/asl_puppet_grpo_repo")
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(grpo_rows), out_dir / "data" / "train-00000-of-00001.parquet", compression="zstd")

    all_r = [r for row in grpo_rows for r in row["rewards"]]
    best_r = [max(row["rewards"]) for row in grpo_rows]
    worst_r = [min(row["rewards"]) for row in grpo_rows]
    summary = {
        "num_grpo_groups": len(grpo_rows),
        "dropped_low_spread": dropped_low_spread,
        "total_rollouts_kept": len(all_r),
        "clean_stop_rate_raw": round(n_clean_stop / max(n_total, 1), 4),
        "mean_reward": round(float(np.mean(all_r)), 4) if all_r else 0.0,
        "mean_group_best_reward": round(float(np.mean(best_r)), 4) if best_r else 0.0,
        "mean_group_worst_reward": round(float(np.mean(worst_r)), 4) if worst_r else 0.0,
        "whitecircle_scored_groups": wc_scored_groups,
        "whitecircle_total_verdicts": wc_total_calls,
        "whitecircle_flag_rates": {k: round(v / max(wc_total_calls, 1), 4) for k, v in sorted(wc_policy_flags.items())},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "grpo_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "---\n"
        "configs:\n"
        "  - config_name: default\n"
        "    data_files:\n"
        "      - split: train\n"
        "        path: data/train-*.parquet\n"
        "---\n\n"
        "# ASL Puppet Stage-2 Offline GRPO Dataset (White Circle Halo Competition)\n\n"
        f"- **Prompt groups:** {len(grpo_rows)} (`K=8` rollouts per prompt, `{len(all_r)}` scored completions)\n"
        f"- **Reward spread:** worst `{summary['mean_group_worst_reward']:.3f}` → best `{summary['mean_group_best_reward']:.3f}`\n"
        f"- **White Circle live policy verdicts:** `{wc_total_calls}` completions across `{wc_scored_groups}` full groups\n",
        encoding="utf-8",
    )

    api = HfApi(token=token)
    api.create_repo(repo_id=GRPO_DATA_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=GRPO_DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload Stage-2 Offline GRPO dataset ({len(grpo_rows)} groups, {wc_total_calls} White Circle verdicts)",
    )
    print("[score_grpo] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=halo_train_image,
    gpu="H200:2",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=4 * 3600,
)
def run_stage2_offline_grpo(
    hub_model_id: str = GRPO_HUB_MODEL_ID,
    num_train_epochs: float = 2.0,
    learning_rate: float = 5.0e-6,
    push_to_hub: bool = True,
) -> dict[str, Any]:
    """Run untouched Halo 1.3.0 Offline GRPO on 2x H200 and push private final checkpoint."""
    from huggingface_hub import HfApi

    volume.reload()
    token = _get_hf_token()
    if push_to_hub:
        HfApi(token=token).create_repo(repo_id=hub_model_id, repo_type="model", private=True, exist_ok=True)

    cmd = [
        "halo",
        "launch",
        "grpo/offline",
        "/root/offline_grpo_ministral3_8b_asl.yaml",
        "-n",
        "2",
        "--",
        f"--model_name_or_path={SFT_CKPT_VOL}",
        f"--output_dir={GRPO_CKPT_VOL}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        "--report_to=none",
    ]
    if push_to_hub:
        cmd.extend(
            [
                "--push_to_hub=true",
                f"--hub_model_id={hub_model_id}",
                "--hub_private_repo=true",
            ]
        )

    os.chdir("/workspace")
    print(f"[halo_grpo] Launching: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, check=False)
    volume.commit()
    elapsed = round(time.time() - t0, 1)
    if proc.returncode != 0:
        raise RuntimeError(f"Halo Offline GRPO exited with code {proc.returncode} after {elapsed}s")

    if push_to_hub:
        run_log = Path(GRPO_CKPT_VOL) / "log" / "run.log"
        if run_log.exists():
            HfApi(token=token).upload_file(
                path_or_fileobj=str(run_log),
                path_in_repo="halo_grpo_run.log",
                repo_id=hub_model_id,
                repo_type="model",
                commit_message="Upload Halo Stage-2 Offline GRPO run.log",
            )

    return {"returncode": 0, "elapsed_sec": elapsed, "output_dir": GRPO_CKPT_VOL, "hub_model_id": hub_model_id}


@app.function(
    image=halo_train_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret, wc_secret],
    timeout=3600,
)
def eval_stage2_on_test(
    max_clips: int = 120,
    seed: int = 42,
    temperature: float = 0.75,
    top_p: float = 0.92,
    tag: str = "grpo_stage2_r1_t075",
) -> dict[str, Any]:
    """Evaluate Stage-2 Offline GRPO on unseen test_v2 at pure temp=0.75, rep_pen=1.0 (no inference hacks!)."""
    from huggingface_hub import HfApi

    volume.reload()
    out_dir = Path(f"/tmp/eval_{tag}_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "/root/asl_puppet/eval/eval_asl_model.py",
        "--model",
        GRPO_CKPT_VOL,
        "--hf-data-repo",
        DATA_REPO,
        "--backend",
        "hf",
        "--batch-size",
        "16",
        "--max-clips",
        str(max_clips),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--repetition-penalty",
        "1.0",
        "--seed",
        str(seed),
        "--output-dir",
        str(out_dir),
        "--max-viewer-clips",
        "30",
        "--whitecircle",
        "--whitecircle-samples",
        "40",
    ]
    subprocess.run(cmd, check=True)
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))

    HfApi(token=_get_hf_token()).upload_folder(
        folder_path=str(out_dir),
        path_in_repo=f"eval/{tag}_s{seed}",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload Stage-2 GRPO eval ({tag}, seed={seed}, {max_clips} test_v2 clips)",
    )
    return summary


@app.function(
    image=score_image,
    cpu=2,
    memory=2048,
    timeout=14400,
    secrets=[hf_secret, wc_secret],
)
def orchestrate_stage2(
    num_prompts: int = 600,
    k_per_prompt: int = 8,
    wc_budget: int = 1600,
    grpo_epochs: float = 2.0,
    eval_clips: int = 120,
) -> dict[str, Any]:
    """Full server-side Stage-2 pipeline (survives laptop sleep): Rollouts -> Score+WC -> Halo GRPO -> Eval."""
    s1 = generate_rollouts_vllm.remote(num_prompts=num_prompts, k_per_prompt=k_per_prompt)
    s2 = score_and_push_grpo.remote(wc_budget=wc_budget)
    s3 = run_stage2_offline_grpo.remote(num_train_epochs=grpo_epochs)
    s4 = eval_stage2_on_test.remote(max_clips=eval_clips, seed=42, temperature=0.75, top_p=0.92)
    return {"rollouts": s1, "scoring": s2, "grpo_train": s3, "stage2_eval": s4}
