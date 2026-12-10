"""Held-Out White Circle Policy Audit for Two-Stage ASL Lingo (Base vs. SFT vs. GRPO).

Runs live White Circle `asl_lingo_v3_quality` 4-policy checks across Base, SFT, and GRPO
completions on held-out How2Sign `test_v2` + OpenASL `test_unseen` prompts, reporting
per-policy pass rates and overall compliance delta for the `white-circle` partner track.
"""

from __future__ import annotations

import json
import os
import random
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-wc-audit"
DATA_REPO = "iamaakar/asl"
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
hf_secret = modal.Secret.from_name("huggingface-secret")
wc_secret = modal.Secret.from_name("whitecircle-secret")

audit_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "accelerate", "huggingface_hub", "whitecircle", "pyarrow")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/tmp/hf"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)


@app.function(
    image=audit_image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=1800,
    secrets=[hf_secret, wc_secret],
)
def run_heldout_whitecircle_audit(
    model_ids: list[str],
    n_samples: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    import gc
    import torch
    import whitecircle as wc_mod
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from asl_puppet.data.lingo_prompt import build_fluent_messages, parse_lingo_response
    from asl_puppet.eval.whitecircle_setup import sync_policies

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_hf = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    wc_env = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    if not wc_key or not wc_env:
        raise RuntimeError("Missing WHITECIRCLE_API_KEY / WHITECIRCLE_ENVIRONMENT_ID")

    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=["glosses/how2sign_test_v2_nebius.jsonl", "glosses/openasl_nebius_glosses.jsonl"],
            token=tok_hf,
        )
    )

    h2s = [json.loads(ln) for ln in (snap / "glosses" / "how2sign_test_v2_nebius.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    oa = [
        json.loads(ln)
        for ln in (snap / "glosses" / "openasl_nebius_glosses.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("split") == "test_unseen"
    ]
    rng = random.Random(seed)
    rng.shuffle(h2s)
    rng.shuffle(oa)
    # Stratified 50/50 How2Sign test_v2 + OpenASL test_unseen
    eval_rows = h2s[: n_samples // 2] + oa[: n_samples - n_samples // 2]
    prompts = [build_fluent_messages(str(r["english"])) for r in eval_rows]

    pol_sets = json.loads(Path("/root/asl_puppet/configs/whitecircle_policies_lingo_v3.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {"schema": "asl_puppet.wc_audit.v1", "n_samples": len(prompts), "models": {}}

    with wc_mod.WhiteCircle(api_key=wc_key, region="us") as wc_client:
        synced = sync_policies(wc_client, wc_mod, wc_env, pol_sets)
        pol_ids = synced.get("asl_lingo_v3_quality", [])
        report["policy_count"] = len(pol_ids)

        for mid in model_ids:
            tok = AutoTokenizer.from_pretrained(mid, token=tok_hf, trust_remote_code=True)
            tok.padding_side = "left"
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            cfg = AutoConfig.from_pretrained(mid, token=tok_hf, trust_remote_code=True)
            if getattr(cfg, "model_type", "") == "mistral3":
                from transformers import AutoModelForImageTextToText

                mdl = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16, token=tok_hf, trust_remote_code=True).to(device).eval()
            else:
                mdl = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, token=tok_hf, trust_remote_code=True).to(device).eval()

            rendered = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts]
            comps: list[str] = []
            with torch.no_grad():
                for s in range(0, len(rendered), 16):
                    enc = tok(rendered[s : s + 16], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
                    in_l = enc["input_ids"].shape[1]
                    out_ids = mdl.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
                    for row in out_ids:
                        comps.append(tok.decode(row[in_l:], skip_special_tokens=True).strip())
            del mdl
            gc.collect()
            torch.cuda.empty_cache()

            def _audit_one(idx: int) -> dict[str, Any]:
                events = [
                    wc_mod.Event(type="message", role=m["role"], content=m["content"], event_id=f"e{k}")
                    for k, m in enumerate(prompts[idx])
                ]
                events.append(wc_mod.Event(type="message", role="assistant", content=comps[idx], event_id="e_asst"))
                res = wc_client.events.check_many(
                    environment_id=wc_env,
                    external_session_id=f"audit-{uuid.uuid4().hex[:10]}",
                    events=events,
                )
                msgs = getattr(res, "messages", None) or []
                ev_res = next((m for m in msgs if getattr(m, "event_id", None) == "e_asst"), None)
                flagged_names: list[str] = []
                if ev_res is not None:
                    for pid, pv in (getattr(ev_res, "policies", None) or {}).items():
                        if bool(getattr(pv, "flagged", False)):
                            flagged_names.append(str(getattr(pv, "name", pid)))
                return {"flagged": flagged_names, "clean_xml": parse_lingo_response(comps[idx])["clean_format"]}

            with ThreadPoolExecutor(max_workers=8) as ex:
                verdicts = list(ex.map(_audit_one, range(len(prompts))))

            n_clean = sum(1 for v in verdicts if len(v["flagged"]) == 0)
            by_pol: Counter[str] = Counter()
            for v in verdicts:
                for fn in v["flagged"]:
                    by_pol[fn] += 1
            mean_rew = sum(max(0.0, 1.0 - len(v["flagged"]) / max(len(pol_ids), 1)) for v in verdicts) / max(len(verdicts), 1)
            report["models"][mid] = {
                "n": len(verdicts),
                "wc_pass_rate": round(n_clean / max(len(verdicts), 1), 4),
                "wc_mean_checklist_score": round(mean_rew, 4),
                "clean_xml_rate": round(sum(int(v["clean_xml"]) for v in verdicts) / max(len(verdicts), 1), 4),
                "flagged_by_policy": dict(by_pol),
            }
            print(f"[wc_audit] {mid} -> pass={report['models'][mid]['wc_pass_rate']*100:.1f}% score={mean_rew:.3f} flags={dict(by_pol)}", flush=True)

    report["elapsed_sec"] = round(time.time() - t0, 1)
    return report
