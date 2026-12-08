"""Cheap (~$0.10, ~90s on 1x H200) forensic diagnosis of Stage-1 v2 SFT on VAL splits ONLY.

Never touches how2sign/test_v2. Diagnoses:
  1. Fluent Task 4 decoding collapse sweep (temp / rep_pen / freq_pen) on 64 how2sign/val_v2 clips
  2. Task 2 (<interleaved_motion>) performance on those exact same 64 how2sign/val_v2 clips
  3. 30 raw Reverse-Reading completions (greedy temp=0.0 vs temp=0.4) on asl_citizen/val
  4. All 20 General MCQ completions (greedy temp=0.0 vs temp=0.4)
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-diag-sft-v2"
DATA_REPO = "iamaakar/asl"
SFT_V2_CKPT_VOL = "/mnt/halo/checkpoints/sft-v2-ministral3-8b-asl-interleaved"

app = modal.App(APP_NAME)
halo_vol = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1] / "asl_puppet"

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


def _resolve_model_dir(ckpt_root: Path) -> str:
    if (ckpt_root / "config.json").exists():
        return str(ckpt_root)
    cands = sorted(ckpt_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    for p in reversed(cands):
        if (p / "config.json").exists() and list(p.glob("*.safetensors")):
            return str(p)
    return "iamaakar/ministral3-8b-asl-sft-v2"


@app.function(
    image=vllm_image,
    gpu="H200:1",
    cpu=8,
    memory=49152,
    timeout=600,
    volumes={"/mnt/halo": halo_vol},
    secrets=[hf_secret],
)
def run_diag(seed: int = 42) -> dict[str, Any]:
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from asl_puppet.eval.eval_intelligibility import (
        _GENERAL_MCQS,
        _GLOSS_TAG_RE,
        _extract_mcq_letter_strict,
        prompt_fluent_sentence,
        prompt_reverse_read,
        prompt_sentence_asl,
        score_asl_program_quality,
        score_plan_adherence,
    )
    from asl_puppet.eval.motion_text_matcher import (
        MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1,
        eval_penalized_length_matched_retrieval,
        load_matcher_checkpoint,
    )
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    halo_vol.reload()
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()

    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                "tokenizer/fsq_v6_full/fsq_tokenizer.pt",
                "eval/matcher_v2_eval_judge/*",
                "eval/matcher_v2_eval_judge/text_tokenizer/*",
                "eval/asl_citizen_eval_judge_k2731/asl_citizen_recognizer.pt",
                "how2sign/val_v2/*.parquet",
                "asl_citizen/val/*.parquet",
            ],
            token=tok,
        )
    )

    device = torch.device("cuda")
    fckpt = torch.load(snap / "tokenizer/fsq_v6_full/fsq_tokenizer.pt", map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])

    matcher_judge, matcher_judge_tok, _ = load_matcher_checkpoint(snap / "eval/matcher_v2_eval_judge", device=device)
    jckpt = torch.load(snap / "eval/asl_citizen_eval_judge_k2731/asl_citizen_recognizer.pt", map_location="cpu", weights_only=False)
    judge_vocab = jckpt["vocab"]
    lexicon_norm = {normalize_gloss_key(g) for g in judge_vocab}

    # 64 untouched how2sign/val_v2 sentences (ZERO test_v2 access!)
    h2s_val = load_parquet_clips([str(snap / "how2sign/val_v2")])
    rng = random.Random(seed)
    rng.shuffle(h2s_val)
    val_sents = [c for c in h2s_val if len((c.get("english") or "").split()) >= 3][:64]
    val_texts = [c["english"] for c in val_sents]
    real_m = eval_penalized_length_matched_retrieval(
        matcher_judge,
        matcher_judge_tok,
        val_texts,
        [c["xy"] for c in val_sents],
        human_val_r1=MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1,
        batch_size=32,
        seed=seed,
    )
    print(f"[diag] Real human anchor on exact same 64 val_v2 clips: raw_len_r1={real_m['raw_len_matched_r1']} pen_len_r1={real_m['penalized_len_matched_r1']} dur_ratio={real_m['mean_duration_ratio']}", flush=True)

    # 30 untouched asl_citizen/val clips for reverse reading
    val_cit = load_parquet_clips([str(snap / "asl_citizen/val")])
    in_vocab_val = [c for c in val_cit if c.get("gloss", "").upper() in set(judge_vocab)]
    rng.shuffle(in_vocab_val)
    rev_clips = in_vocab_val[:40]
    rev_prompts = [prompt_reverse_read(fsq.codes_to_text(fsq.encode_clip(c["xy"]))) for c in rev_clips]

    mcq_prompts = [[{"role": "user", "content": q}] for q, _ in _GENERAL_MCQS]

    model_path = _resolve_model_dir(Path(SFT_V2_CKPT_VOL))
    print(f"[diag] Loading vLLM model: {model_path}", flush=True)
    hf_tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=0.80,
        enforce_eager=True,
        trust_remote_code=True,
    )

    def _gen(msgs_list: list[list[dict[str, str]]], *, max_tokens: int, temperature: float, top_p: float = 0.92, rep_pen: float = 1.0, freq_pen: float = 0.0, pres_pen: float = 0.0) -> list[str]:
        rendered = [hf_tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
        sp = SamplingParams(
            temperature=temperature,
            top_p=1.0 if temperature == 0.0 else top_p,
            repetition_penalty=rep_pen,
            frequency_penalty=freq_pen,
            presence_penalty=pres_pen,
            max_tokens=max_tokens,
            seed=seed,
        )
        return [o.outputs[0].text for o in llm.generate(rendered, sp)]

    def _eval_sent_comps(comps: list[str], label: str, check_prog: bool = False) -> dict[str, Any]:
        xys: list[np.ndarray | None] = []
        vels, fzs, lens = [], [], []
        close_tag_hits = 0
        prog_valid = 0
        for comp in comps:
            if "</motion>" in comp or "</interleaved_motion>" in comp:
                close_tag_hits += 1
            entries, merged, _ = fsq.parse_interleaved_signs(comp)
            codes = merged if len(merged["torso"]) >= 3 else fsq.text_to_codes(comp)[0]
            xy = fsq.decode_clip(codes) if len(codes["torso"]) >= 3 else None
            xys.append(xy)
            if xy is not None:
                lens.append(len(xy))
                dp = np.linalg.norm(np.diff(xy, axis=0), axis=-1).mean(axis=-1)
                vels.append(float(dp.mean()))
                fzs.append(float((dp < 0.005).mean()))
        if check_prog:
            for c, comp in zip(val_sents, comps, strict=True):
                if score_asl_program_quality(comp, ref_english=c["english"], lexicon_norm=lexicon_norm)["valid_program"] > 0:
                    prog_valid += 1
        m = eval_penalized_length_matched_retrieval(
            matcher_judge,
            matcher_judge_tok,
            val_texts,
            xys,
            human_val_r1=MATCHER_V2_EVAL_JUDGE_HUMAN_VAL_R1,
            batch_size=32,
            seed=seed,
        )
        res = {
            "label": label,
            "decodable": sum(x is not None for x in xys) / len(xys),
            "closed_tag_rate": round(close_tag_hits / len(comps), 4),
            "mean_T": round(float(np.mean(lens)) if lens else 0.0, 1),
            "mean_vel": round(float(np.mean(vels)) if vels else 0.0, 5),
            "frozen_frac": round(float(np.mean(fzs)) if fzs else 1.0, 4),
            "raw_len_r1": m["raw_len_matched_r1"],
            "raw_rand_r1": m["raw_random_r1"],
            "pen_len_r1": m["penalized_len_matched_r1"],
            "norm_fluent": m["normalized_fluent_score"],
            "dur_ratio": m["mean_duration_ratio"],
            "dur_pen": m["mean_dur_pen"],
            "mean_sim": m["mean_sim"],
            "sample0": comps[0][:360],
            "sample1": comps[1][:360],
        }
        if check_prog:
            res["program_valid_rate"] = round(prog_valid / len(comps), 4)
        print(f"\n[{label}] " + json.dumps({k: v for k, v in res.items() if not k.startswith("sample")}), flush=True)
        print(f"  sample0: {res['sample0']!r}", flush=True)
        print(f"  sample1: {res['sample1']!r}", flush=True)
        return res

    # 1. Task 4 Fluent Sweep
    fluent_prompts = [prompt_fluent_sentence(c["english"]) for c in val_sents]
    fluent_results = []
    for lbl, cfg in [
        ("fluent_t0.4_default", dict(temperature=0.4, rep_pen=1.0, freq_pen=0.0)),
        ("fluent_t0.75", dict(temperature=0.75, rep_pen=1.0, freq_pen=0.0)),
        ("fluent_t0.80_rep1.08", dict(temperature=0.80, rep_pen=1.08, freq_pen=0.0)),
        ("fluent_t0.85_freq0.35", dict(temperature=0.85, rep_pen=1.0, freq_pen=0.35)),
        ("fluent_t0.95_rep1.12", dict(temperature=0.95, rep_pen=1.12, freq_pen=0.0)),
    ]:
        comps = _gen(fluent_prompts, max_tokens=900, **cfg)
        fluent_results.append(_eval_sent_comps(comps, lbl))

    # 2. Task 2 Interleaved (<asl_program> + <interleaved_motion>) on SAME 64 val_v2 sentences!
    inter_prompts = [prompt_sentence_asl(c["english"]) for c in val_sents]
    inter_results = []
    for lbl, cfg in [
        ("interleaved_t0.4", dict(temperature=0.4, rep_pen=1.0, freq_pen=0.0)),
        ("interleaved_t0.75_rep1.05", dict(temperature=0.75, rep_pen=1.05, freq_pen=0.0)),
    ]:
        comps = _gen(inter_prompts, max_tokens=1100, **cfg)
        inter_results.append(_eval_sent_comps(comps, lbl, check_prog=True))

    # 3. Reverse Reading diagnostics (greedy vs t=0.4)
    rev_summary = {}
    for lbl, temp in [("rev_t0.0", 0.0), ("rev_t0.4", 0.4)]:
        rcomps = _gen(rev_prompts, max_tokens=120, temperature=temp)
        hits = 0
        plan_accs = []
        samples = []
        for c, comp in zip(rev_clips, rcomps, strict=True):
            gm = _GLOSS_TAG_RE.search(comp or "")
            pred_g = normalize_gloss_key(gm.group(1) if gm else (comp.strip().split()[0] if comp.strip() else ""))
            true_g = normalize_gloss_key(c["gloss"])
            ok = int(pred_g == true_g and bool(true_g))
            hits += ok
            pm = re.search(r"<plan>(.*?)</plan>", comp or "", re.DOTALL | re.IGNORECASE)
            if pm:
                pa = score_plan_adherence(pm.group(1), c["xy"])
                if pa["plan_fields"] > 0:
                    plan_accs.append(pa["plan_match_acc"])
            if len(samples) < 12:
                samples.append({"true": true_g, "pred": pred_g, "ok": ok, "raw": comp[:120]})
        rev_summary[lbl] = {
            "top1": round(hits / len(rev_clips), 4),
            "plan_acc": round(float(np.mean(plan_accs)) if plan_accs else 0.0, 4),
            "samples": samples,
        }
        print(f"\n[{lbl}] top1={rev_summary[lbl]['top1']} plan_acc={rev_summary[lbl]['plan_acc']}", flush=True)
        for s in samples:
            print(" ", s, flush=True)

    # 4. General MCQ diagnostics (greedy vs t=0.4)
    mcq_summary = {}
    for lbl, temp in [("mcq_t0.0", 0.0), ("mcq_t0.4", 0.4)]:
        mcomps = _gen(mcq_prompts, max_tokens=64, temperature=temp)
        hits = 0
        misses = []
        for (q, ans), comp in zip(_GENERAL_MCQS, mcomps, strict=True):
            got = _extract_mcq_letter_strict(comp)
            if got == ans:
                hits += 1
            else:
                misses.append({"q": q[:55], "ans": ans, "got": got, "raw": comp[:100]})
        mcq_summary[lbl] = {"acc": round(hits / len(_GENERAL_MCQS), 4), "misses": misses}
        print(f"\n[{lbl}] acc={mcq_summary[lbl]['acc']} misses={misses}", flush=True)

    out = {
        "model_path": model_path,
        "elapsed_sec": round(time.time() - t0, 1),
        "real_human_anchor_64": real_m,
        "fluent_sweep": fluent_results,
        "interleaved_sweep": inter_results,
        "reverse_diag": rev_summary,
        "mcq_diag": mcq_summary,
    }
    Path("/mnt/halo/diag_sft_v2_val.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    halo_vol.commit()
    print(f"\n[diag] DONE in {out['elapsed_sec']}s", flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    res = run_diag.remote()
    Path("eval/diag_sft_v2_val.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Saved eval/diag_sft_v2_val.json", flush=True)
