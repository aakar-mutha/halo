"""Cheap (~2 min, ~$0.04 on 1x L4) Oracle Ceiling Test for FSQ v7 across Recognizer v4 & Matcher v3.

Measures exact **Real vs. FSQ-v7 Round-Trip** performance on all held-out validation/unseen splits:
  1. Recognizer v4 (`rl_reward` + `eval_judge`) on `asl_citizen/val` (10,296 clips) & `wlasl2000/val`
  2. Matcher v3 (`rl_reward` + `eval_judge`) on `how2sign/val_v2`, `openasl/val`, `openasl/test_unseen`, `youtube_asl/val`

This establishes the exact upper bound of any `Ministral-3-8B -> FSQ v7` system BEFORE spending H100
hours on SFT v3, and tells us immediately whether FSQ v7's hand quantization needs an FSQ v8 pass.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-fsq-v7-ceiling"
VOL_NAME = "asl-puppet-data"
DATA_REPO = "iamaakar/asl"
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "numpy", "scipy", "pyarrow", "huggingface_hub")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/tmp/hf"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)


def _get_hf_token() -> str:
    return (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=1800,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def run_fsq_v7_ceiling_test(tokenizer_tag: str = "fsq_v7_multicorpus") -> dict[str, Any]:
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from torch.utils.data import DataLoader, Dataset

    from asl_puppet.eval.motion_text_matcher import (
        encode_corpus,
        eval_batched_retrieval,
        load_matcher_checkpoint,
    )
    from asl_puppet.eval.sign_recognizer import load_recognizer_checkpoint, mirror_canonical_pose
    from asl_puppet.synthesis.sign_composer import normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    device = torch.device("cuda")
    vol.reload()
    tok = _get_hf_token()

    # 1. Load FSQ v7 tokenizer
    tok_pt = Path("/vol/tokenizer") / tokenizer_tag / "fsq_tokenizer.pt"
    fckpt = torch.load(tok_pt, map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    print(f"[ceiling] Loaded {tokenizer_tag}: stride={fsq.config.stride}, hidden={fsq.config.hidden_dim}", flush=True)

    @torch.no_grad()
    def _fsq_roundtrip_batch(xys: list[np.ndarray], bs: int = 128) -> list[np.ndarray]:
        """Fast length-bucketed batched FSQ encode->decode round-trip (~10x faster than 1-by-1)."""
        from asl_puppet.tokenizer.fsq_tokenizer import PART_NAMES, merge_canonical_parts, split_canonical_parts

        n = len(xys)
        order = sorted(range(n), key=lambda i: len(xys[i]))
        out: list[np.ndarray | None] = [None] * n
        for s in range(0, n, bs):
            idxs = order[s : s + bs]
            max_t = max(len(xys[i]) for i in idxs)
            buf = np.zeros((len(idxs), max_t, 123, 2), dtype=np.float32)
            for bi, i in enumerate(idxs):
                tl = len(xys[i])
                buf[bi, :tl] = xys[i]
                if tl < max_t:
                    buf[bi, tl:] = xys[i][-1:]
            t_in = torch.from_numpy(buf).to(device)
            parts = split_canonical_parts(t_in)
            dec = {}
            for name in PART_NAMES:
                _, code_idx = fsq.parts[name].encode(parts[name])
                dec[name] = fsq.parts[name].decode_indices(code_idx, target_len=max_t)
            merged = merge_canonical_parts(dec).cpu().numpy().astype(np.float32)
            for bi, i in enumerate(idxs):
                out[i] = merged[bi, : len(xys[i])]
        return [x for x in out if x is not None]

    # =========================================================================
    # PART A: RECOGNIZER V4 CEILING (ASL-Citizen val + WLASL-2000 val)
    # =========================================================================
    mg = Path("/vol/mogloss")
    cit_val = load_parquet_clips([str(mg / "asl_citizen" / "val")])
    wlasl_val = load_parquet_clips([str(mg / "wlasl2000_annotation_cut" / "val")])

    print(f"[ceiling] Round-tripping {len(cit_val)} ASL-Citizen val + {len(wlasl_val)} WLASL val through FSQ v7...", flush=True)
    t_rt = time.time()
    cit_val_rt = _fsq_roundtrip_batch([c["xy"] for c in cit_val])
    wlasl_val_rt = _fsq_roundtrip_batch([c["xy"] for c in wlasl_val])
    print(f"[ceiling] Isolated round-trip done in {time.time() - t_rt:.1f}s", flush=True)

    # Measure palm-scale statistics on ASL-Citizen vs How2Sign to diagnose any hand MPJPE drop
    def _median_palm(xys: list[np.ndarray]) -> float:
        vals = []
        for xy in xys[:500]:
            lp = np.linalg.norm(xy[:, 13 + 9] - xy[:, 13], axis=-1)
            rp = np.linalg.norm(xy[:, 34 + 9] - xy[:, 34], axis=-1)
            vals.append(float(np.median(np.maximum(lp, rp))))
        return round(float(np.median(vals)), 4)

    class _EvalDS(Dataset):
        def __init__(self, xys: list[np.ndarray], labels: list[int], max_frames: int = 64) -> None:
            self.xys = xys
            self.labels = labels
            self.max_frames = max_frames

        def __len__(self) -> int:
            return len(self.xys)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
            clip = self.xys[idx]
            if len(clip) > self.max_frames:
                idx_g = np.linspace(0, len(clip) - 1, self.max_frames).round().astype(np.int64)
                clip = clip[idx_g]
            t_len = len(clip)
            out = np.zeros((self.max_frames, 123, 2), dtype=np.float32)
            mask = np.zeros((self.max_frames,), dtype=np.bool_)
            out[:t_len] = clip
            mask[:t_len] = True
            return torch.from_numpy(out), torch.from_numpy(mask), self.labels[idx]

    @torch.no_grad()
    def _eval_recog(model: torch.nn.Module, vocab: list[str], clips: list[dict[str, Any]], xys: list[np.ndarray]) -> dict[str, Any]:
        g2i = {g: i for i, g in enumerate(vocab)}
        filt_xys, filt_y = [], []
        for c, xy in zip(clips, xys, strict=True):
            g = normalize_gloss_key(c.get("gloss", ""))
            if g in g2i:
                filt_xys.append(xy)
                filt_y.append(g2i[g])
        loader = DataLoader(_EvalDS(filt_xys, filt_y), batch_size=256, shuffle=False, num_workers=2)
        c1 = c5 = c10 = total = 0
        for xy, mask, y in loader:
            xy_d = xy.to(device)
            m_d = mask.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xy_d, m_d).float()
                xy_m = torch.from_numpy(mirror_canonical_pose(xy.numpy())).to(device)
                logits = logits + model(xy_m, m_d).float()
                logits = logits + 0.5 * model(xy_d * 0.95, m_d).float()
                logits = logits + 0.5 * model(xy_d * 1.05, m_d).float()
                logits = logits / 3.0
            y = y.to(device)
            c1 += int((logits.argmax(dim=-1) == y).sum())
            c5 += int((logits.topk(5, dim=-1).indices == y.unsqueeze(-1)).any(dim=-1).sum())
            c10 += int((logits.topk(10, dim=-1).indices == y.unsqueeze(-1)).any(dim=-1).sum())
            total += len(y)
        return {
            "top1": round(c1 / max(total, 1), 4),
            "top5": round(c5 / max(total, 1), 4),
            "top10": round(c10 / max(total, 1), 4),
            "n": total,
        }

    recog_results: dict[str, Any] = {}
    recog_specs = [
        ("rl_reward_v4_conformer", "/vol/eval/rtmpose_recognizer_v4_rl_k2731/asl_citizen_recognizer.pt"),
        ("eval_judge_v4_resnet", "/vol/eval/rtmpose_eval_judge_v4_resnet_k2731/asl_citizen_recognizer.pt"),
        ("eval_judge_v4_conformer", "/vol/eval/rtmpose_eval_judge_v4_k2731/asl_citizen_recognizer.pt"),
    ]
    for role, sub in recog_specs:
        if not Path(sub).exists():
            continue
        rm, vocab, _ = load_recognizer_checkpoint(sub, device=device)
        cit_real = _eval_recog(rm, vocab, cit_val, [c["xy"] for c in cit_val])
        cit_fsq = _eval_recog(rm, vocab, cit_val, cit_val_rt)
        wl_real = _eval_recog(rm, vocab, wlasl_val, [c["xy"] for c in wlasl_val])
        wl_fsq = _eval_recog(rm, vocab, wlasl_val, wlasl_val_rt)
        recog_results[role] = {
            "asl_citizen_val": {
                "real": cit_real,
                "fsq_v7_roundtrip": cit_fsq,
                "top1_retention": round(cit_fsq["top1"] / max(cit_real["top1"], 1e-6), 4),
                "top1_drop_pts": round((cit_fsq["top1"] - cit_real["top1"]) * 100, 2),
            },
            "wlasl2000_val": {
                "real": wl_real,
                "fsq_v7_roundtrip": wl_fsq,
                "top1_retention": round(wl_fsq["top1"] / max(wl_real["top1"], 1e-6), 4),
                "top1_drop_pts": round((wl_fsq["top1"] - wl_real["top1"]) * 100, 2),
            },
        }
        print(
            f"[ceiling] Recognizer {role:14s} | Citizen: {cit_real['top1']:.2%} -> {cit_fsq['top1']:.2%} "
            f"(ret={recog_results[role]['asl_citizen_val']['top1_retention']:.1%}) | "
            f"WLASL: {wl_real['top1']:.2%} -> {wl_fsq['top1']:.2%} "
            f"(ret={recog_results[role]['wlasl2000_val']['top1_retention']:.1%})",
            flush=True,
        )
        del rm
        torch.cuda.empty_cache()

    # =========================================================================
    # PART B: MATCHER V3 CEILING (How2Sign val_v2, OpenASL val, OpenASL unseen, YouTube-ASL val)
    # =========================================================================
    snap = Path(snapshot_download(repo_id=DATA_REPO, repo_type="dataset", allow_patterns=["how2sign/val_v2/*.parquet"], token=tok))
    h2s_val = [c for c in load_parquet_clips([str(snap / "how2sign" / "val_v2")]) if (c.get("english") or "").strip()]
    openasl_val = [c for c in load_parquet_clips([str(mg / "openasl" / "val")]) if (c.get("english") or "").strip()]
    openasl_unseen = [c for c in load_parquet_clips([str(mg / "openasl" / "test_unseen")]) if (c.get("english") or "").strip()]
    yt_val = [c for c in load_parquet_clips([str(mg / "youtube_asl" / "val")]) if (c.get("english") or "").strip()]

    cont_splits = {
        "how2sign_val_v2": h2s_val,
        "openasl_val": openasl_val,
        "openasl_test_unseen": openasl_unseen,
        "youtube_asl_val": yt_val,
    }
    cont_rt: dict[str, list[np.ndarray]] = {}
    for k, clist in cont_splits.items():
        cont_rt[k] = _fsq_roundtrip_batch([c["xy"] for c in clist])

    palm_diag = {
        "how2sign_val_median_palm_sw": _median_palm([c["xy"] for c in h2s_val]),
        "openasl_val_median_palm_sw": _median_palm([c["xy"] for c in openasl_val]),
        "asl_citizen_val_median_palm_sw": _median_palm([c["xy"] for c in cit_val]),
        "wlasl_val_median_palm_sw": _median_palm([c["xy"] for c in wlasl_val]),
    }
    print(f"[ceiling] Palm scale diagnostic (shoulder-width units): {palm_diag}", flush=True)

    matcher_results: dict[str, Any] = {}
    for role, mdir in (
        ("eval_judge_v3", "/vol/eval/matcher_v3_eval_judge"),
        ("rl_reward_v3", "/vol/eval/matcher_v3_rl_reward"),
    ):
        mm, mtok, _ = load_matcher_checkpoint(mdir, device=device)
        m_out: dict[str, Any] = {}
        for sp_name, clist in cont_splits.items():
            txts = [c["english"] for c in clist]
            real_xys = [c["xy"] for c in clist]
            rt_xys = cont_rt[sp_name]
            lens = [len(x) for x in real_xys]
            l_idx = list(np.argsort(lens).astype(int))
            r_idx = list(range(len(clist)))
            random.Random(42).shuffle(r_idx)

            emb_real = encode_corpus(mm, mtok, txts, real_xys)
            emb_rt = encode_corpus(mm, mtok, txts, rt_xys)
            res_real_len = eval_batched_retrieval(mm, emb_real, l_idx, batch_size=32)
            res_rt_len = eval_batched_retrieval(mm, emb_rt, l_idx, batch_size=32)
            res_real_rand = eval_batched_retrieval(mm, emb_real, r_idx, batch_size=32)
            res_rt_rand = eval_batched_retrieval(mm, emb_rt, r_idx, batch_size=32)
            m_out[sp_name] = {
                "len32_real_r1": res_real_len["r1"],
                "len32_fsq_r1": res_rt_len["r1"],
                "len32_retention": round(res_rt_len["r1"] / max(res_real_len["r1"], 1e-6), 4),
                "len32_real_r5": res_real_len["r5"],
                "len32_fsq_r5": res_rt_len["r5"],
                "rand32_real_r1": res_real_rand["r1"],
                "rand32_fsq_r1": res_rt_rand["r1"],
                "mean_sim_real": res_real_len["mean_sim"],
                "mean_sim_fsq": res_rt_len["mean_sim"],
            }
            print(
                f"[ceiling] Matcher {role:14s} | {sp_name:20s}: len32 R@1 {res_real_len['r1']:.2%} -> {res_rt_len['r1']:.2%} "
                f"(ret={m_out[sp_name]['len32_retention']:.1%}) | R@5 {res_real_len['r5']:.2%} -> {res_rt_len['r5']:.2%}",
                flush=True,
            )
        matcher_results[role] = m_out
        del mm
        torch.cuda.empty_cache()

    report = {
        "tokenizer_tag": tokenizer_tag,
        "palm_scale_diagnostic": palm_diag,
        "recognizer_v4_ceiling": recog_results,
        "matcher_v3_ceiling": matcher_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = Path("/vol/tokenizer") / tokenizer_tag / "fsq_v7_ceiling_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    vol.commit()
    return report


@app.local_entrypoint()
def main(tokenizer_tag: str = "fsq_v7_multicorpus") -> None:
    res = run_fsq_v7_ceiling_test.remote(tokenizer_tag=tokenizer_tag)
    print(json.dumps(res, indent=2), flush=True)
