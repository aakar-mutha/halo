"""Train Axis-Aligned FSQ v6 Motion Tokenizer jointly on How2Sign + ASL-Citizen (70k+ clips, 46+ signers).

Fixes the two root tokenizer bottlenecks identified in our 30x30 permutation audit:
  1. Axis-aligned serialization (`encoding_mode="axis_aligned"`):
     - `larm`, `rarm`, `lhand`, `rhand`: `(8, 7, 7)` (392 codes = 8 x 49 -> digit = d0, letter = d1*7 + d2)
     - `face`: `(8, 4, 4, 3)` (384 codes = 8 x 48 -> digit = d0, letter = d1*12 + d2*3 + d3)
     - `torso`: `(4, 4, 3)` (48 codes -> 1 letter)
     Zero base-52 scrambling! Stepping +1 along d0 increments ONLY the digit; stepping along (d1, d2)
     moves ONLY the letter. Exact 11 Tekken tokens/step with zero vocab resize.
  2. Multi-dataset training on BOTH How2Sign `train_v2` (30.5k deduped clips) AND ASL-Citizen `train`
     (40.1k clips, 35 Deaf signers, 2,731 glosses) so handshape minimal pairs stay razor-sharp.
  3. Runs BOTH:
     - Frozen 13/13 Ceiling Test B numeric gates on How2Sign `val_v2` & `test_v2`
     - Independent ASL-Citizen Sign-Recognizer round-trip intelligibility gate (`Real` vs `FSQ-v6`)!

Usage (from `halo-private` root):
  modal run asl_puppet/modal/train_fsq_v6_modal.py --stride 3 --epochs 60
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-fsq-v6"
VOLUME_NAME = "asl-puppet-data"
VOL_MOUNT = "/vol"
DATA_REPO = "iamaakar/asl"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
_REPO_ASL_PUPPET = Path(__file__).resolve().parents[1]

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "scipy", "pyarrow", "huggingface_hub")
    .env({"PYTHONPATH": "/root", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_HOME": "/tmp/hf"})
    .add_local_dir(str(_REPO_ASL_PUPPET), remote_path="/root/asl_puppet")
)


def _get_hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")
    return tok


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=8,
    memory=32768,
    timeout=4 * 3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def train_fsq_v6(
    stride: int = 3,
    epochs: int = 55,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    crop_frames: int = 96,
    seed: int = 42,
    tag: str = "fsq_v6_full",
) -> dict[str, Any]:
    """Train axis-aligned FSQ v6 on How2Sign train_v2 + ASL-Citizen train and run ALL numeric & recognizer gates."""
    import numpy as np
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from torch.utils.data import DataLoader, Dataset

    from asl_puppet.eval.sign_recognizer import ASLCitizenSignRecognizer
    from asl_puppet.tokenizer.fsq_tokenizer import (
        PART_NAMES,
        FSQConfig,
        FactoredASLTokenizer,
        build_gate_table_payload,
        check_ceiling_b_gates,
        compute_trivial_baselines,
        evaluate_roundtrip_metrics,
    )
    from asl_puppet.tokenizer.train_fsq import _norm_sentence, load_parquet_clips

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    vol.reload()

    tok = _get_hf_token()
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/train_v2/*.parquet",
                "how2sign/val_v2/*.parquet",
                "how2sign/test_v2/*.parquet",
                "eval/asl_citizen_recognizer_k500/asl_citizen_recognizer.pt",
            ],
            token=tok,
        )
    )

    h2s_train = load_parquet_clips([str(snap / "how2sign" / "train_v2")])
    h2s_val = load_parquet_clips([str(snap / "how2sign" / "val_v2")])
    h2s_test = load_parquet_clips([str(snap / "how2sign" / "test_v2")])

    # Strictly drop any How2Sign train sentence overlapping val_v2 or test_v2
    forbidden = {_norm_sentence(c["english"]) for c in (h2s_val + h2s_test) if c.get("english")}
    h2s_train_clean = [c for c in h2s_train if _norm_sentence(c.get("english", "")) not in forbidden]

    # Load ASL-Citizen train & val from Modal Volume (strictly signer-disjoint!)
    cit_root = Path(VOL_MOUNT) / "asl_citizen"
    cit_train = load_parquet_clips([str(cit_root / "train")])
    cit_val = load_parquet_clips([str(cit_root / "val")])

    combined_train = h2s_train_clean + cit_train
    print(
        f"[fsq_v6] Train pool: {len(h2s_train_clean)} How2Sign + {len(cit_train)} ASL-Citizen = "
        f"{len(combined_train)} clips | Val: {len(h2s_val)} H2S, {len(cit_val)} Citizen | stride={stride}",
        flush=True,
    )

    cfg = FSQConfig(
        stride=stride,
        hidden_dim=192,
        torso_levels=(4, 4, 3),
        larm_levels=(8, 7, 7),
        rarm_levels=(8, 7, 7),
        lhand_levels=(8, 7, 7),
        rhand_levels=(8, 7, 7),
        face_levels=(8, 4, 4, 3),
        encoding_mode="axis_aligned",
    )
    model = FactoredASLTokenizer(cfg).to(device)
    # Fit norm stats on balanced subsample (2500 How2Sign + 2500 ASL-Citizen)
    rng = random.Random(seed)
    stat_pool = rng.sample(h2s_train_clean, min(2500, len(h2s_train_clean))) + rng.sample(
        cit_train, min(2500, len(cit_train))
    )
    model.fit_norm_stats([c["xy"] for c in stat_pool])

    class _ClipDS(Dataset):
        def __init__(self, clips: list[dict[str, Any]], max_len: int) -> None:
            self.clips = clips
            self.max_len = max_len

        def __len__(self) -> int:
            return len(self.clips)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            c = self.clips[idx]
            xy = c["xy"]
            vm = c["valid_mask"]
            t_len = len(xy)
            if t_len > self.max_len:
                st = random.randint(0, t_len - self.max_len)
                xy = xy[st : st + self.max_len]
                vm = vm[st : st + self.max_len]
                t_len = self.max_len
            out = np.zeros((self.max_len, 123, 2), dtype=np.float32)
            mask = np.zeros((self.max_len,), dtype=np.bool_)
            out[:t_len] = xy
            mask[:t_len] = vm
            return torch.from_numpy(out), torch.from_numpy(mask)

    tr_loader = DataLoader(_ClipDS(combined_train, crop_frames), batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    val_baselines = compute_trivial_baselines([c["xy"] for c in h2s_val], stride=stride)
    test_baselines = compute_trivial_baselines([c["xy"] for c in h2s_test], stride=stride)

    out_dir = Path(VOL_MOUNT) / "tokenizer" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "fsq_tokenizer.pt"

    # Resume cleanly from saved volume checkpoint if an earlier run passed 13/13 gates before local disconnect!
    start_ep = 1
    if ckpt_path.exists():
        prev = torch.load(ckpt_path, map_location=device, weights_only=False)
        if prev.get("config") == cfg.to_dict():
            model.load_state_dict(prev["state_dict"])
            start_ep = int(prev.get("best_epoch", 0)) + 1
            print(f"[fsq_v6] Resuming cleanly from saved checkpoint at epoch {start_ep - 1} -> {epochs}", flush=True)
            for _ in range(start_ep - 1):
                sched.step()

    @torch.no_grad()
    def _eval_split(clips: list[dict[str, Any]], baselines: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
        model.eval()
        recons, codes_list = [], []
        for c in clips:
            codes = model.encode_clip(c["xy"])
            rec = model.decode_clip(codes, target_len=len(c["xy"]))
            recons.append(rec)
            codes_list.append(codes)
        metrics = evaluate_roundtrip_metrics([c["xy"] for c in clips], recons, codes_list, cfg)
        gates = check_ceiling_b_gates(metrics, baselines)
        return metrics, gates

    best_score = 1e9
    best_ep = max(0, start_ep - 1)
    for ep in range(start_ep, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for xy, mask in tr_loader:
            xy, mask = xy.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            _, tgt_p, rec_p, _ = model(xy)
            loss, _ = model.compute_loss(tgt_p, rec_p, mask=mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach().cpu())
            n_b += 1
        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            vm, vg = _eval_split(h2s_val[:400], val_baselines)
            hand_avg = 0.5 * (vm["lhand_local_mpjpe"] + vm["rhand_local_mpjpe"])
            score = vm["wrist_mpjpe"] + hand_avg + 0.05 * (1.0 - vm["nmm_brow_raise_corr"])
            print(
                f"Epoch {ep:02d}/{epochs} | loss={loss_sum/max(n_b,1):.4f} | "
                f"wrist={vm['wrist_mpjpe']:.4f} hand={hand_avg:.4f} palm={vm['palm_facing_acc']:.3f} "
                f"brow={vm['nmm_brow_raise_corr']:.3f} gates={vg['passed_count']}/{vg['total_gates']}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_ep = ep
                torch.save(
                    {
                        "config": cfg.to_dict(),
                        "state_dict": model.state_dict(),
                        "best_epoch": best_ep,
                    },
                    ckpt_path,
                )

    # Full eval on How2Sign val_v2 & test_v2
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()

    val_m, val_g = _eval_split(h2s_val, val_baselines)
    test_m, test_g = _eval_split(h2s_test, test_baselines)
    print(f"[fsq_v6] FULL H2S val_v2 gates: {val_g['passed_count']}/{val_g['total_gates']}", flush=True)
    print(f"[fsq_v6] FULL H2S test_v2 gates: {test_g['passed_count']}/{test_g['total_gates']}", flush=True)

    # Also test axis-aligned serialization round-trip!
    sample_codes = model.encode_clip(h2s_test[0]["xy"])
    sample_txt = model.codes_to_text(sample_codes)
    parsed_codes, syn_stats = model.text_to_codes(sample_txt)
    for name in PART_NAMES:
        assert np.array_equal(sample_codes[name], parsed_codes[name]), f"Axis-aligned roundtrip mismatch on {name}!"

    # Run independent ASL-Citizen Sign Recognizer round-trip intelligibility gate!
    recog_gate: dict[str, Any] = {}
    rec_pt = snap / "eval" / "asl_citizen_recognizer_k500" / "asl_citizen_recognizer.pt"
    if rec_pt.exists():
        rckpt = torch.load(rec_pt, map_location=device, weights_only=False)
        vocab = rckpt["vocab"]
        g2i = {g.upper(): i for i, g in enumerate(vocab)}
        recog = ASLCitizenSignRecognizer(num_classes=len(vocab), hidden_dim=int(rckpt.get("hidden_dim", 384))).to(device).eval()
        recog.load_state_dict(rckpt["state_dict"])

        c1 = c5 = total = 0
        with torch.no_grad():
            for c in cit_val:
                tid = g2i.get(c.get("gloss", "").upper())
                if tid is None:
                    continue
                codes = model.encode_clip(c["xy"])
                rec = model.decode_clip(codes, target_len=len(c["xy"]))
                t_len = min(len(rec), 48)
                arr = np.zeros((1, 48, 123, 2), dtype=np.float32)
                msk = np.zeros((1, 48), dtype=np.bool_)
                arr[0, :t_len] = rec[:t_len]
                msk[0, :t_len] = True
                logits = recog(torch.from_numpy(arr).to(device), torch.from_numpy(msk).to(device))[0]
                top5 = logits.topk(5).indices.cpu().tolist()
                c1 += int(tid == top5[0])
                c5 += int(tid in top5)
                total += 1
        recog_gate = {
            "n_val_clips": total,
            "fsq_v6_recognizer_top1": round(c1 / max(total, 1), 4),
            "fsq_v6_recognizer_top5": round(c5 / max(total, 1), 4),
            "real_val_top1": rckpt.get("val_metrics", {}).get("top1", 0.0),
            "real_val_top5": rckpt.get("val_metrics", {}).get("top5", 0.0),
        }
        print(f"[fsq_v6] ASL-CITIZEN RECOGNIZER GATE: {json.dumps(recog_gate, indent=2)}", flush=True)

    run_meta = {
        "best_epoch": best_ep,
        "train_h2s_clips": len(h2s_train_clean),
        "train_citizen_clips": len(cit_train),
        "val_h2s_clips": len(h2s_val),
        "test_h2s_clips": len(h2s_test),
        "elapsed_sec": round(time.time() - t0, 1),
        "config": cfg.to_dict(),
    }
    val_payload = build_gate_table_payload(
        metrics=val_m, baselines=val_baselines, gates=val_g, run_meta={**run_meta, "eval_split": "val_v2"}
    )
    test_payload = build_gate_table_payload(
        metrics=test_m, baselines=test_baselines, gates=test_g, run_meta={**run_meta, "eval_split": "test_v2"}
    )
    (out_dir / "ceiling_b_gate_table.json").write_text(json.dumps(val_payload, indent=2), encoding="utf-8")
    (out_dir / "ceiling_b_gate_table_test.json").write_text(json.dumps(test_payload, indent=2), encoding="utf-8")
    (out_dir / "fsq_v6_summary.json").write_text(
        json.dumps(
            {
                "run_meta": run_meta,
                "val_gates_passed": f"{val_g['passed_count']}/{val_g['total_gates']}",
                "test_gates_passed": f"{test_g['passed_count']}/{test_g['total_gates']}",
                "test_metrics": test_m,
                "recognizer_gate": recog_gate,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    vol.commit()

    HfApi(token=tok).upload_folder(
        folder_path=str(out_dir),
        path_in_repo=f"tokenizer/{tag}",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload Axis-Aligned FSQ v6 ({tag}, stride={stride}, H2S+Citizen, test gates {test_g['passed_count']}/{test_g['total_gates']})",
    )
    return {
        "tag": tag,
        "best_epoch": best_ep,
        "val_gates": f"{val_g['passed_count']}/{val_g['total_gates']}",
        "test_gates": f"{test_g['passed_count']}/{test_g['total_gates']}",
        "recognizer_gate": recog_gate,
        "elapsed_sec": round(time.time() - t0, 1),
    }


@app.local_entrypoint()
def main(stride: int = 3, epochs: int = 55, tag: str = "fsq_v6_full") -> None:
    res = train_fsq_v6.remote(stride=stride, epochs=epochs, tag=tag)
    print(json.dumps(res, indent=2), flush=True)
