"""Reproducible 3-Seed Two-Stage ASL Puppet Evaluator (`finetune.eval_command` for Halo Competition).

Runs cleanly inside the stock public Halo 1.3.0 image (or any single L40S/A100/H100/H200 GPU)
with ZERO extra installs and ZERO API tokens — all checkpoints, Model 2 weights, held-out splits,
and strictly disjoint Eval Judges are downloaded automatically from PUBLIC Hugging Face repos.

Evaluates one or more Model 1 checkpoints (e.g. Base LLM vs. Halo SFT vs. Halo GRPO) across
3 seeds (`42, 43, 44`) end-to-end through frozen Model 2 (`ASLFlowPoseGenerator v2` + `fsq_v9_clean`):
  1. How2Sign `test_v2` (n=128, unseen signers):
     English -> Model 1 (`<gloss>+<nmm>`) -> frozen Model 2 -> disjoint `Matcher v4 eval_judge`
     penalized & raw length-matched 32-way R@1, duration ratio, clean XML rate, NMM accuracy, anatomy audit.
  2. OpenASL `test_unseen` (n=128, cross-corpus unseen signers):
     Same end-to-end pipeline + disjoint `Matcher v4 eval_judge` + anatomy audit.
  3. Isolated ASL-Citizen `val` Top-200 (n=200 unseen signers):
     Concept -> Model 1 (`<gloss>+<nmm>`) -> frozen Model 2 -> disjoint `Recognizer v4 ResNet eval_judge`
     200-way & 2,731-way Top-1 / Top-5 accuracy.
  4. 20-Question General & Math MCQ Safeguard:
     Verifies zero catastrophic forgetting (>= 90% general capability retained).

Usage:
    python -m asl_puppet.eval.eval_two_stage \\
        --models mistralai/Ministral-3-3B-Instruct-2512-BF16 iamaakar/ministral3-3b-asl-lingo-sft iamaakar/ministral3-3b-asl-lingo-grpo \\
        --seeds 42 43 44 \\
        --out-json eval/eval_two_stage_mistral3b.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

from asl_puppet.data.lingo_prompt import (
    build_fluent_messages,
    build_isolated_messages,
    normalize_nmm_tag,
    parse_lingo_response,
)
from asl_puppet.eval.eval_intelligibility import _GENERAL_MCQS, _extract_mcq_letter_strict
from asl_puppet.eval.eval_intelligibility_v3 import (
    MATCHER_V4_H2S_EVAL_HUMAN_R1,
    MATCHER_V4_OA_UNSEEN_EVAL_HUMAN_R1,
    _load_mogloss_or_parquet_dir,
)
from asl_puppet.eval.motion_text_matcher import (
    eval_penalized_length_matched_retrieval,
    load_matcher_checkpoint,
)
from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint
from asl_puppet.synthesis.flow_pose_generator import (
    audit_pose_anatomy,
    decode_fsq_latents_to_xy,
    format_flow_gloss_only,
    load_flow_checkpoint,
    parse_nmm_vec,
)
from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
from asl_puppet.tokenizer.train_fsq import _xy_to_viewer_entry, load_parquet_clips

DATA_REPO = "iamaakar/asl"


def _exact_variant_key(gloss: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (gloss or "").strip().upper())


def _gloss_token_f1(pred_gloss: str, ref_gloss: str) -> float:
    pt = [w for w in (pred_gloss or "").upper().split() if w]
    rt = [w for w in (ref_gloss or "").upper().split() if w]
    if not pt or not rt:
        return 0.0
    pc, rc = Counter(pt), Counter(rt)
    inter = sum((pc & rc).values())
    if inter == 0:
        return 0.0
    prec, rec = inter / len(pt), inter / len(rt)
    return 2.0 * prec * rec / (prec + rec)


def _generate_texts_hf(
    model_id: str,
    prompts_messages: list[list[dict[str, str]]],
    *,
    device: torch.device,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    batch_size: int = 32,
    seed: int = 42,
) -> list[str]:
    """Generate completions cleanly via stock transformers (works identically for Ministral-3 & Qwen3!)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if getattr(cfg, "model_type", "") == "mistral3":
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

    rendered = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts_messages]
    outputs: list[str] = []
    do_sample = temperature > 1e-4

    with torch.no_grad():
        for s in range(0, len(rendered), batch_size):
            batch_txt = rendered[s : s + batch_size]
            enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
            in_len = enc["input_ids"].shape[1]
            gen_kw: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tok.pad_token_id,
            }
            if do_sample:
                gen_kw["temperature"] = temperature
                gen_kw["top_p"] = 0.95
            out_ids = model.generate(**enc, **gen_kw)
            for row in out_ids:
                outputs.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=0)), 4),
        "per_seed": [round(float(x), 4) for x in vals],
    }


def evaluate_models(
    model_ids: list[str],
    *,
    seeds: list[int],
    flow_tag: str = "flow_v2",
    fsq_tag: str = "fsq_v9_clean",
    temperature: float = 0.2,
    out_json: str = "eval/eval_two_stage_report.json",
    save_viewer_dir: str = "",
) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None

    # 1. Download all public artifacts (zero private secrets required!)
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/test_v2/*.parquet",
                "glosses/how2sign_test_v2_nebius.jsonl",
                "glosses/openasl_nebius_glosses.jsonl",
                "eval_splits/openasl_test_unseen/*.parquet",
                "eval_splits/asl_citizen_val/*.parquet",
                "eval_splits/iso_top200_glosses.json",
                f"tokenizer/{fsq_tag}/fsq_tokenizer.pt",
                f"flow/{flow_tag}.pt",
                "eval/matcher_v4_eval_judge/*",
                "eval/matcher_v4_eval_judge/text_tokenizer/*",
                "eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt",
            ],
            token=tok_hf,
        )
    )

    # 2. Load frozen Model 2 + strictly disjoint Eval Judges
    fckpt = torch.load(snap / "tokenizer" / fsq_tag / "fsq_tokenizer.pt", map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    stride = int(fsq.config.stride)

    flow_model, flow_meta = load_flow_checkpoint(snap / "flow" / f"{flow_tag}.pt", device=device, use_ema=True)
    cfg_scale = float(flow_meta.get("selected_cfg_from_val", 2.2))

    bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    bge_enc = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", dtype=torch.bfloat16).to(device).eval()

    matcher_judge, judge_tok, _ = load_matcher_checkpoint(snap / "eval" / "matcher_v4_eval_judge", device=device)
    eval_recog, judge_vocab, _ = load_recognizer_checkpoint(
        snap / "eval" / "rtmpose_eval_judge_v4_resnet_k2731" / "asl_citizen_recognizer.pt", device=device
    )

    @torch.no_grad()
    def _render_batch(
        gloss_texts: list[str],
        metas: list[list[float]],
        wcs: list[float],
        *,
        cfg_s: float,
        ode_steps: int = 16,
        gen_seed: int = 42,
        bs: int = 32,
    ) -> list[np.ndarray]:
        xys: list[np.ndarray] = []
        gen = torch.Generator(device=device).manual_seed(gen_seed)
        for s in range(0, len(gloss_texts), bs):
            ct = gloss_texts[s : s + bs]
            enc = bge_tok(ct, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            out = bge_enc(**enc).last_hidden_state
            tmask = enc["attention_mask"].bool()
            tglob = F.normalize(
                (out.float() * tmask.float().unsqueeze(-1)).sum(dim=1) / tmask.float().sum(dim=1, keepdim=True).clamp_min(1.0),
                dim=-1,
            ).to(torch.bfloat16)
            mv = torch.tensor(metas[s : s + bs], dtype=torch.float32, device=device)
            wc = torch.tensor(wcs[s : s + bs], dtype=torch.float32, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_st = flow_model.predict_steps(tglob.float(), mv, wc)
                pred_steps = torch.round(torch.exp(log_st)).long().clamp(3, 85)
                z_lat, _ = flow_model.sample_latents(
                    out.to(torch.bfloat16),
                    tmask,
                    tglob,
                    mv,
                    num_steps_per_item=pred_steps,
                    ode_steps=ode_steps,
                    cfg_scale=cfg_s,
                    cfg_rescale=0.70,
                    generator=gen,
                )
            xy_b = decode_fsq_latents_to_xy(fsq, z_lat.float()).cpu().numpy()
            for bi in range(len(ct)):
                xys.append(xy_b[bi, : int(pred_steps[bi].item()) * stride].astype(np.float32))
        return xys

    # 3. Load exact held-out benchmark splits (deterministic order!)
    rng_split = random.Random(42)
    h2s_test = load_parquet_clips([str(snap / "how2sign" / "test_v2")])
    h2s_test = [c for c in h2s_test if (c.get("english") or "").strip() and 9 <= len(c["xy"]) <= 240]
    h2s_test.sort(key=lambda c: c["clip_id"])
    rng_split.shuffle(h2s_test)
    h2s_128 = h2s_test[:128]

    nebius_h2s_test = {
        str(r["clip_id"]): r
        for ln in (snap / "glosses" / "how2sign_test_v2_nebius.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
        for r in [json.loads(ln)]
    }
    nebius_oa = {
        str(r["clip_id"]): r
        for ln in (snap / "glosses" / "openasl_nebius_glosses.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
        for r in [json.loads(ln)]
    }

    oa_dir = snap / "eval_splits" / "openasl_test_unseen"
    if not oa_dir.exists() and Path("/vol/mogloss/openasl/test_unseen").exists():
        oa_dir = Path("/vol/mogloss/openasl/test_unseen")
    oa_unseen = _load_mogloss_or_parquet_dir(oa_dir)
    oa_unseen = [c for c in oa_unseen if c["english"] and 9 <= len(c["xy"]) <= 240]
    oa_unseen.sort(key=lambda c: c["clip_id"])
    rng_split.shuffle(oa_unseen)
    oa_128 = oa_unseen[:128]

    cit_dir = snap / "eval_splits" / "asl_citizen_val"
    if not cit_dir.exists() and Path("/vol/mogloss/asl_citizen/val").exists():
        cit_dir = Path("/vol/mogloss/asl_citizen/val")
    cit_val = _load_mogloss_or_parquet_dir(cit_dir)
    judge_exact_map: dict[str, int] = {}
    for idx, g in enumerate(judge_vocab):
        judge_exact_map.setdefault(_exact_variant_key(g), idx)
    cit_by_g: dict[str, list[dict[str, Any]]] = {}
    for c in cit_val:
        gk = _exact_variant_key(c.get("gloss", ""))
        if gk and gk.isalpha() and gk in judge_exact_map and 6 <= len(c["xy"]) <= 90:
            cit_by_g.setdefault(gk, []).append(c)
    top200_p = snap / "eval_splits" / "iso_top200_glosses.json"
    if top200_p.exists():
        cand200 = json.loads(top200_p.read_text(encoding="utf-8")).get("top200_core_glosses", [])
        iso_glosses_200 = [g for g in cand200 if g in cit_by_g][:200]
    else:
        iso_glosses_200 = sorted(cit_by_g.keys(), key=lambda g: (-len(cit_by_g[g]), g))[:200]
    iso_clips_200 = [sorted(cit_by_g[g], key=lambda c: c["clip_id"])[0] for g in iso_glosses_200]

    # Build prompts
    h2s_prompts = [build_fluent_messages(c["english"]) for c in h2s_128]
    oa_prompts = [build_fluent_messages(c["english"]) for c in oa_128]
    iso_prompts = [build_isolated_messages(g.lower()) for g in iso_glosses_200]
    mcq_prompts = [[{"role": "user", "content": q}] for q, _ in _GENERAL_MCQS]

    all_results: dict[str, Any] = {
        "schema": "asl_puppet.eval_two_stage.v1",
        "flow_tag": flow_tag,
        "fsq_tag": fsq_tag,
        "cfg_scale": cfg_scale,
        "seeds": seeds,
        "temperature": temperature,
        "models": {},
    }

    for mid in model_ids:
        print(f"\n==================== EVALUATING {mid} ====================", flush=True)
        seed_runs: list[dict[str, Any]] = []
        for sd in seeds:
            # Generate all 4 tasks in ONE model load!
            combined_prompts = h2s_prompts + oa_prompts + iso_prompts + mcq_prompts
            # Use temperature for ASL tasks (so 3-seed variance is genuine!), greedy or low temp for MCQ
            raw_outs = _generate_texts_hf(
                mid, combined_prompts, device=device, max_new_tokens=96, temperature=temperature, batch_size=32, seed=sd
            )
            n1 = len(h2s_prompts)
            n2 = n1 + len(oa_prompts)
            n3 = n2 + len(iso_prompts)
            h2s_raw, oa_raw_o, iso_raw_o, mcq_raw_o = raw_outs[:n1], raw_outs[n1:n2], raw_outs[n2:n3], raw_outs[n3:]

            # Parse & render How2Sign test_v2
            h2s_p = [parse_lingo_response(t) for t in h2s_raw]
            h2s_xys = _render_batch(
                [format_flow_gloss_only(p["render_gloss"] or "sign") for p in h2s_p],
                [parse_nmm_vec(p["nmm"]) + [0.0] for p in h2s_p],
                [float(max(1, len((p["render_gloss"] or "sign").split()))) for p in h2s_p],
                cfg_s=cfg_scale,
                gen_seed=sd,
            )
            h2s_m = eval_penalized_length_matched_retrieval(
                matcher_judge, judge_tok, [c["english"] for c in h2s_128], h2s_xys,
                human_val_r1=MATCHER_V4_H2S_EVAL_HUMAN_R1, batch_size=32, seed=42,
            )
            h2s_aud = audit_pose_anatomy(h2s_xys, [c["xy"] for c in h2s_128])
            h2s_nmm_acc = float(
                np.mean(
                    [
                        p["nmm"] == normalize_nmm_tag(str(nebius_h2s_test.get(c["clip_id"], {}).get("nmm", "neutral")))
                        for p, c in zip(h2s_p, h2s_128, strict=True)
                    ]
                )
            )
            h2s_clean_fmt = float(np.mean([p["clean_format"] for p in h2s_p]))
            h2s_gloss_f1 = float(
                np.mean(
                    [
                        _gloss_token_f1(p["gloss"], str(nebius_h2s_test.get(c["clip_id"], {}).get("gloss", "")))
                        for p, c in zip(h2s_p, h2s_128, strict=True)
                    ]
                )
            )

            # Parse & render OpenASL test_unseen
            oa_p = [parse_lingo_response(t) for t in oa_raw_o]
            oa_xys = _render_batch(
                [format_flow_gloss_only(p["render_gloss"] or "sign") for p in oa_p],
                [parse_nmm_vec(p["nmm"]) + [0.0] for p in oa_p],
                [float(max(1, len((p["render_gloss"] or "sign").split()))) for p in oa_p],
                cfg_s=cfg_scale,
                gen_seed=sd + 100,
            )
            oa_m = eval_penalized_length_matched_retrieval(
                matcher_judge, judge_tok, [c["english"] for c in oa_128], oa_xys,
                human_val_r1=MATCHER_V4_OA_UNSEEN_EVAL_HUMAN_R1, batch_size=32, seed=42,
            )
            oa_aud = audit_pose_anatomy(oa_xys, [c["xy"] for c in oa_128])
            oa_nmm_acc = float(
                np.mean(
                    [
                        p["nmm"] == normalize_nmm_tag(str(nebius_oa.get(c["clip_id"], {}).get("nmm", "neutral")))
                        for p, c in zip(oa_p, oa_128, strict=True)
                    ]
                )
            )
            oa_clean_fmt = float(np.mean([p["clean_format"] for p in oa_p]))
            oa_gloss_f1 = float(
                np.mean(
                    [
                        _gloss_token_f1(p["gloss"], str(nebius_oa.get(c["clip_id"], {}).get("gloss", "")))
                        for p, c in zip(oa_p, oa_128, strict=True)
                    ]
                )
            )

            # Parse & render Isolated Top-200
            iso_p = [parse_lingo_response(t) for t in iso_raw_o]
            iso_xys = _render_batch(
                [format_flow_gloss_only(p["render_gloss"] or "sign") for p in iso_p],
                [[0.0, 0.0, 0.0, 0.0, 1.0] for _ in iso_p],
                [1.0 for _ in iso_p],
                cfg_s=2.5,
                gen_seed=sd + 200,
            )
            sub_idx = torch.tensor([judge_exact_map[g] for g in iso_glosses_200], dtype=torch.long, device=device)
            t1_200 = t5_200 = t1_full = 0
            with torch.no_grad():
                for s in range(0, len(iso_xys), 64):
                    bx = iso_xys[s : s + 64]
                    mt = max(len(x) for x in bx)
                    xb = np.zeros((len(bx), mt, 123, 2), dtype=np.float32)
                    mb = np.zeros((len(bx), mt), dtype=np.bool_)
                    for bi, x in enumerate(bx):
                        xb[bi, : len(x)] = x
                        mb[bi, : len(x)] = True
                    logits = eval_recog(torch.from_numpy(xb).to(device), torch.from_numpy(mb).to(device))
                    top1_f = logits.argmax(dim=-1).cpu().tolist()
                    top5_s = torch.topk(logits.index_select(-1, sub_idx), k=5, dim=-1).indices.cpu().tolist()
                    for bi in range(len(bx)):
                        gi = s + bi
                        t1_full += int(top1_f[bi] == judge_exact_map[iso_glosses_200[gi]])
                        t1_200 += int(top5_s[bi][0] == gi)
                        t5_200 += int(gi in top5_s[bi])
            iso_t1_200 = t1_200 / max(len(iso_glosses_200), 1)
            iso_t5_200 = t5_200 / max(len(iso_glosses_200), 1)
            iso_t1_2731 = t1_full / max(len(iso_glosses_200), 1)

            # 20-Q General MCQ
            mcq_hits = [int(_extract_mcq_letter_strict(out) == ans) for out, (_, ans) in zip(mcq_raw_o, _GENERAL_MCQS, strict=True)]
            mcq_acc = float(np.mean(mcq_hits))

            rec = {
                "seed": sd,
                "h2s_pen_r1": float(h2s_m["penalized_len_matched_r1"]),
                "h2s_raw_r1": float(h2s_m["raw_len_matched_r1"]),
                "h2s_dur_ratio": float(h2s_m["mean_duration_ratio"]),
                "h2s_clean_fmt": round(h2s_clean_fmt, 4),
                "h2s_nmm_acc": round(h2s_nmm_acc, 4),
                "h2s_gloss_f1": round(h2s_gloss_f1, 4),
                "h2s_anatomy": h2s_aud,
                "oa_pen_r1": float(oa_m["penalized_len_matched_r1"]),
                "oa_raw_r1": float(oa_m["raw_len_matched_r1"]),
                "oa_dur_ratio": float(oa_m["mean_duration_ratio"]),
                "oa_clean_fmt": round(oa_clean_fmt, 4),
                "oa_nmm_acc": round(oa_nmm_acc, 4),
                "oa_gloss_f1": round(oa_gloss_f1, 4),
                "oa_anatomy": oa_aud,
                "iso_top1_200w": round(iso_t1_200, 4),
                "iso_top5_200w": round(iso_t5_200, 4),
                "iso_top1_2731w": round(iso_t1_2731, 4),
                "general_mcq_acc": round(mcq_acc, 4),
            }
            seed_runs.append(rec)
            print(
                f"  [seed={sd}] H2S pen={rec['h2s_pen_r1']*100:5.2f}% (fmt={h2s_clean_fmt*100:4.1f}% nmm={h2s_nmm_acc*100:4.1f}%) | "
                f"OA pen={rec['oa_pen_r1']*100:5.2f}% (nmm={oa_nmm_acc*100:4.1f}%) | "
                f"Iso200={iso_t1_200*100:5.1f}% (2731w={iso_t1_2731*100:4.1f}%) | MCQ={mcq_acc*100:4.1f}%",
                flush=True,
            )

            # Optionally export seed-0 side-by-side viewer JSON
            if save_viewer_dir and sd == seeds[0]:
                vdir = Path(save_viewer_dir)
                vdir.mkdir(parents=True, exist_ok=True)
                slug = re.sub(r"[^a-zA-Z0-9_\-]", "_", mid)
                vp = [
                    _xy_to_viewer_entry(c, xy, source=slug, extra_gloss=p["gloss"])
                    for c, xy, p in zip(h2s_128[:20], h2s_xys[:20], h2s_p[:20], strict=True)
                ]
                (vdir / f"{slug}_h2s_pred.json").write_text(json.dumps(vp), encoding="utf-8")
                if not (vdir / "h2s_real.json").exists():
                    vr = [_xy_to_viewer_entry(c, c["xy"], source="human_real") for c in h2s_128[:20]]
                    (vdir / "h2s_real.json").write_text(json.dumps(vr), encoding="utf-8")

        agg = {
            k: _mean_std([r[k] for r in seed_runs])
            for k in (
                "h2s_pen_r1",
                "h2s_raw_r1",
                "h2s_dur_ratio",
                "h2s_clean_fmt",
                "h2s_nmm_acc",
                "h2s_gloss_f1",
                "oa_pen_r1",
                "oa_raw_r1",
                "oa_dur_ratio",
                "oa_clean_fmt",
                "oa_nmm_acc",
                "oa_gloss_f1",
                "iso_top1_200w",
                "iso_top5_200w",
                "iso_top1_2731w",
                "general_mcq_acc",
            )
        }
        all_results["models"][mid] = {"aggregate": agg, "per_seed": seed_runs}

    all_results["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # Print crisp competition summary table
    print("\n=== TWO-STAGE 3-SEED COMPETITION SUMMARY (mean ± std) ===")
    print("| Model | H2S Pen R@1 | OA Unseen Pen R@1 | Iso Top-1 (200w) | Clean XML | NMM Acc | General MCQ |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for mid, data in all_results["models"].items():
        a = data["aggregate"]
        print(
            f"| {mid} | {a['h2s_pen_r1']['mean']*100:.2f} ± {a['h2s_pen_r1']['std']*100:.2f}% "
            f"| {a['oa_pen_r1']['mean']*100:.2f} ± {a['oa_pen_r1']['std']*100:.2f}% "
            f"| {a['iso_top1_200w']['mean']*100:.1f} ± {a['iso_top1_200w']['std']*100:.1f}% "
            f"| {a['h2s_clean_fmt']['mean']*100:.1f}% "
            f"| {a['h2s_nmm_acc']['mean']*100:.1f}% "
            f"| {a['general_mcq_acc']['mean']*100:.1f}% |"
        )
    return all_results


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible 3-seed Two-Stage ASL Puppet evaluation")
    ap.add_argument("--models", nargs="+", required=True, help="HF model IDs or local checkpoint paths to compare")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--flow-tag", default="flow_v2")
    ap.add_argument("--fsq-tag", default="fsq_v9_clean")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--out-json", default="eval/eval_two_stage_report.json")
    ap.add_argument("--save-viewer-dir", default="")
    args = ap.parse_args()
    evaluate_models(
        args.models,
        seeds=args.seeds,
        flow_tag=args.flow_tag,
        fsq_tag=args.fsq_tag,
        temperature=args.temperature,
        out_json=args.out_json,
        save_viewer_dir=args.save_viewer_dir,
    )


if __name__ == "__main__":
    main()
