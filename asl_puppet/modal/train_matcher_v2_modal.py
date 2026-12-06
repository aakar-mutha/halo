"""Train & verify TWO strictly disjoint Continuous ASL Motion <-> Text Matchers (Matcher v2) on Modal.

Strict anti-gaming & anti-leakage protocol:
  - How2Sign `train_v2` is split 50/50 strictly by `video_id` into:
      * Half A (`rl_reward`): Dilated 1D-ResNet + `all-MiniLM-L6-v2` + `asl_citizen/train` signers
      * Half B (`eval_judge`): Temporal Transformer + `bge-small-en-v1.5` + `asl_citizen/test` signers
  - Within each half, 15% of `video_id`s are held out as internal dev for checkpoint selection.
  - `how2sign/val_v2` is 100% UNTOUCHED during training & checkpoint selection, used ONLY to run the
    full 6-row anti-cheat table (real random-32, real length-matched-32, wrong sentence, constant pose
    same duration, dictionary-lookup stitched signs, FSQ v6 round-trip, and within-video K=8 retrieval!).
  - `how2sign/test_v2` is NEVER touched here.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

APP_NAME = "asl-puppet-matcher-v2"
DATA_REPO = "iamaakar/asl"
VOL_NAME = "asl-puppet-data"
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
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in huggingface-secret.")
    return tok


def _video_id_of(c: dict[str, Any]) -> str:
    vid = (c.get("video_id") or "").strip()
    if vid:
        return vid
    cid = str(c.get("clip_id") or "")
    # How2Sign clip_id format: `<video_id>-<idx>-rgb_front` or `<video_id>_<idx>`
    m = re.match(r"^(.+?)(?:-\d+-rgb_front|_\d+)$", cid)
    return m.group(1) if m else cid[:11]


def _video_half(vid: str) -> int:
    h = int(hashlib.blake2b(vid.encode("utf-8"), digest_size=4).hexdigest(), 16)
    return h % 2


def _augment_pose(xy: "np.ndarray", rng: "np.random.Generator", *, mirror_fn) -> "np.ndarray":
    import numpy as np

    out = xy.copy()
    # 50% L<->R mirror
    if rng.random() < 0.50:
        out = mirror_fn(out)
    # Random speed jitter 0.82x..1.22x (prevents duration memorization!)
    if len(out) >= 10 and rng.random() < 0.70:
        new_t = max(6, int(round(len(out) * rng.uniform(0.82, 1.22))))
        grid = np.linspace(0, len(out) - 1, new_t, dtype=np.float32)
        lo = np.floor(grid).astype(np.int64)
        hi = np.minimum(lo + 1, len(out) - 1)
        a = (grid - lo)[:, None, None]
        out = ((1.0 - a) * out[lo] + a * out[hi]).astype(np.float32)
    # Mild spatial scale & global shift jitter (destroys static framing/body-size cues!)
    if rng.random() < 0.80:
        sc = float(rng.uniform(0.93, 1.07))
        sh = rng.normal(0.0, 0.025, size=(1, 1, 2)).astype(np.float32)
        out = out * sc + sh
    return out


@app.function(
    image=gpu_image,
    gpu="H200",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def train_and_verify_matcher(
    role: str = "eval_judge",
    epochs: int = 24,
    batch_size: int = 192,
    lr: float = 3e-4,
    text_lr: float = 4e-5,
    seed: int = 42,
    push_to_hub: bool = True,
) -> dict[str, Any]:
    """Train one disjoint Matcher v2 (`eval_judge` or `rl_reward`) and run the full 6-row cheat suite on untouched `val_v2`."""
    import numpy as np
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    from asl_puppet.eval.eval_intelligibility import extract_reference_content_glosses
    from asl_puppet.eval.motion_text_matcher import (
        MotionTextMatcherV2,
        encode_corpus,
        eval_batched_retrieval,
        eval_within_video_retrieval,
        save_matcher_checkpoint,
    )
    from asl_puppet.eval.sign_recognizer import mirror_canonical_pose
    from asl_puppet.synthesis.sign_composer import SignComposerEngine, SignDirective, normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    vol.reload()
    tok_hf = _get_hf_token()

    if role == "eval_judge":
        target_half = 1
        motion_arch = "transformer"
        text_model_name = "BAAI/bge-small-en-v1.5"
        cit_split_dir = "/vol/asl_citizen/test"
        repo_subdir = "eval/matcher_v2_eval_judge"
    elif role == "rl_reward":
        target_half = 0
        motion_arch = "dilated_resnet"
        text_model_name = "sentence-transformers/all-MiniLM-L6-v2"
        cit_split_dir = "/vol/asl_citizen/train"
        repo_subdir = "eval/matcher_v2_rl_reward"
    else:
        raise ValueError(f"role must be 'eval_judge' or 'rl_reward', got {role}")

    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                "how2sign/train_v2/*.parquet",
                "how2sign/val_v2/*.parquet",
                "how2sign/test_v2/*.parquet",
                "tokenizer/fsq_v6_full/fsq_tokenizer.pt",
                "fingerspelling/letter_prototypes.json",
            ],
            token=tok_hf,
        )
    )
    h2s_train_raw = [c for c in load_parquet_clips([str(snap / "how2sign" / "train_v2")]) if (c.get("english") or "").strip()]
    h2s_val = [c for c in load_parquet_clips([str(snap / "how2sign" / "val_v2")]) if (c.get("english") or "").strip()]
    h2s_test = [c for c in load_parquet_clips([str(snap / "how2sign" / "test_v2")]) if (c.get("english") or "").strip()]

    # Strict exact + token-Jaccard >= 0.75 near-duplicate filtering against val_v2 & test_v2
    def _norm_en(s: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\?']", "", (s or "").lower())).strip()

    forb_exact: set[str] = set()
    forb_sets: list[set[str]] = []
    for c in (*h2s_val, *h2s_test):
        ns = _norm_en(c.get("english", ""))
        if ns and ns not in forb_exact:
            forb_exact.add(ns)
            ts = set(ns.split())
            if len(ts) >= 3:
                forb_sets.append(ts)
    inv_forb: dict[str, list[int]] = defaultdict(list)
    for ei, ts in enumerate(forb_sets):
        for w in ts:
            inv_forb[w].append(ei)

    def _is_eval_dup(en: str) -> bool:
        ns = _norm_en(en)
        if not ns or ns in forb_exact:
            return True
        ts = set(ns.split())
        if len(ts) < 3:
            return False
        cc: dict[int, int] = defaultdict(int)
        for w in ts:
            for ei in inv_forb.get(w, ()):
                cc[ei] += 1
        return any((inter / (len(ts) + len(forb_sets[ei]) - inter)) >= 0.75 for ei, inter in cc.items())

    h2s_train_all = [c for c in h2s_train_raw if not _is_eval_dup(c["english"])]
    cit_aux = load_parquet_clips([cit_split_dir])

    # Strict video_id 50/50 split of train_v2, then 85/15 train/internal-dev split BY VIDEO_ID (never touches val_v2!)
    half_clips = [c for c in h2s_train_all if _video_half(_video_id_of(c)) == target_half]
    vids = sorted({_video_id_of(c) for c in half_clips})
    rng = random.Random(seed)
    rng.shuffle(vids)
    n_dev_v = max(1, int(round(0.15 * len(vids))))
    dev_vid_set = set(vids[:n_dev_v])

    tr_h2s = [c for c in half_clips if _video_id_of(c) not in dev_vid_set]
    dev_h2s = [c for c in half_clips if _video_id_of(c) in dev_vid_set]

    # Group train How2Sign clips by video_id for within-video hard-negative batching!
    tr_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in tr_h2s:
        tr_by_vid[_video_id_of(c)].append(c)
    tr_vids = list(tr_by_vid.keys())

    # Prepare auxiliary isolated sign-gloss pairs from strictly disjoint ASL-Citizen split
    cit_items = []
    for c in cit_aux:
        g = normalize_gloss_key(c.get("gloss", "")).lower().replace("_", " ").strip()
        if g and 8 <= len(c["xy"]) <= 60:
            cit_items.append({"english": g, "xy": c["xy"], "vid": f"cit_{g}"})

    print(
        f"[matcher_v2:{role}] arch={motion_arch} text={text_model_name} | "
        f"tr_h2s={len(tr_h2s)} ({len(tr_vids)} vids) | internal_dev={len(dev_h2s)} ({len(dev_vid_set)} vids) | "
        f"cit_aux={len(cit_items)} | untouched_val_v2={len(h2s_val)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(text_model_name)
    model = MotionTextMatcherV2(
        text_model_name=text_model_name,
        motion_arch=motion_arch,
        embed_dim=256,
        hidden_dim=384,
        freeze_text_bottom=True,
        unfreeze_last_n_layers=3,
        from_pretrained_text=True,
    ).to(device)

    text_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("text_encoder.")]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("text_encoder.")]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": lr, "weight_decay": 1e-2},
            {"params": text_params, "lr": text_lr, "weight_decay": 1e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    np_rng = np.random.default_rng(seed)
    max_frames = 180
    max_text_len = 40

    def _build_epoch_batches() -> list[list[dict[str, Any]]]:
        """Build within-video grouped batches (up to 6 clips per video_id) + 25% disjoint ASL-Citizen lexical batches."""
        batches: list[list[dict[str, Any]]] = []
        vids_shuf = list(tr_vids)
        rng.shuffle(vids_shuf)
        cur: list[dict[str, Any]] = []
        for vid in vids_shuf:
            clist = list(tr_by_vid[vid])
            rng.shuffle(clist)
            # Chunk each video into hard-negative blocks of up to 6 clips so same-signer negatives share the batch!
            for s in range(0, len(clist), 6):
                cur.extend(clist[s : s + 6])
                if len(cur) >= batch_size:
                    batches.append(cur[:batch_size])
                    cur = cur[batch_size:]
        # Mix in disjoint ASL-Citizen isolated-sign batches (distinct glosses per batch!) to ground lexical signs
        n_cit_batches = max(8, len(batches) // 4)
        cit_shuf = list(cit_items)
        rng.shuffle(cit_shuf)
        ptr = 0
        for _ in range(n_cit_batches):
            b_cit: list[dict[str, Any]] = []
            seen_g: set[str] = set()
            while len(b_cit) < batch_size and ptr < len(cit_shuf):
                it = cit_shuf[ptr]
                ptr += 1
                if it["english"] not in seen_g:
                    seen_g.add(it["english"])
                    b_cit.append(it)
            if len(b_cit) >= batch_size // 2:
                batches.append(b_cit)
        rng.shuffle(batches)
        return batches

    dev_texts = [c["english"] for c in dev_h2s]
    dev_xys = [c["xy"] for c in dev_h2s]
    dev_vids = [_video_id_of(c) for c in dev_h2s]
    dev_rand_idx = list(range(len(dev_h2s)))
    random.Random(seed).shuffle(dev_rand_idx)

    best_score = -1.0
    best_state = None
    best_dev_metrics: dict[str, Any] = {}

    for ep in range(1, epochs + 1):
        model.train()
        batches = _build_epoch_batches()
        ep_loss = 0.0
        for b_items in batches:
            bs = len(b_items)
            arr = np.zeros((bs, max_frames, 123, 2), dtype=np.float32)
            msk = np.zeros((bs, max_frames), dtype=np.bool_)
            txts = []
            for i, c in enumerate(b_items):
                xy_aug = _augment_pose(c["xy"], np_rng, mirror_fn=mirror_canonical_pose)
                tl = min(len(xy_aug), max_frames)
                arr[i, :tl] = xy_aug[:tl]
                msk[i, :tl] = True
                txts.append(c["english"])
            enc = tokenizer(txts, padding=True, truncation=True, max_length=max_text_len, return_tensors="pt")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model.contrastive_loss(
                    torch.from_numpy(arr).to(device),
                    torch.from_numpy(msk).to(device),
                    enc["input_ids"].to(device),
                    enc["attention_mask"].to(device),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
        sched.step()

        if ep == 1 or ep % 3 == 0 or ep == epochs:
            dev_embs = encode_corpus(model, tokenizer, dev_texts, dev_xys)
            d_rand = eval_batched_retrieval(model, dev_embs, dev_rand_idx, batch_size=32)
            d_wvid = eval_within_video_retrieval(model, dev_embs, dev_vids, group_size=8, seed=seed)
            # Select checkpoint strictly on internal dev (50% random-32 + 50% within-video-8) — NEVER on val_v2!
            sel = 0.5 * d_rand["r1"] + 0.5 * d_wvid["r1"]
            print(
                f"[{role}] Ep {ep:02d}/{epochs} | loss={ep_loss/max(len(batches),1):.3f} | "
                f"dev_rand32 R@1={d_rand['r1']:.2%} R@5={d_rand['r5']:.2%} | "
                f"dev_within_vid8 R@1={d_wvid['r1']:.2%} (chance=12.5%)",
                flush=True,
            )
            if sel > best_score:
                best_score = sel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_dev_metrics = {"epoch": ep, "dev_rand32": d_rand, "dev_within_vid8": d_wvid}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # =========================================================================
    # FULL ANTI-CHEAT & WITHIN-VIDEO SUITE ON COMPLETELY UNTOUCHED val_v2
    # Every row is evaluated under BOTH length-matched (PRIMARY) and random batching!
    # =========================================================================
    val_texts = [c["english"] for c in h2s_val]
    val_xys = [c["xy"] for c in h2s_val]
    val_lens = [len(x) for x in val_xys]
    val_vids = [_video_id_of(c) for c in h2s_val]
    rand_idx = list(range(len(h2s_val)))
    random.Random(42).shuffle(rand_idx)
    len_idx = list(np.argsort(val_lens).astype(int))

    # Row 1: Real val_v2 (length-matched PRIMARY + random + within-video K=8 length-matched & random)
    val_embs = encode_corpus(model, tokenizer, val_texts, val_xys)
    row_real_rand32 = eval_batched_retrieval(model, val_embs, rand_idx, batch_size=32)
    row_real_len32 = eval_batched_retrieval(model, val_embs, len_idx, batch_size=32)
    row_within_vid8_rand = eval_within_video_retrieval(
        model, val_embs, val_vids, clip_lengths=val_lens, length_matched=False, group_size=8, seed=42
    )
    row_within_vid8_len = eval_within_video_retrieval(
        model, val_embs, val_vids, clip_lengths=val_lens, length_matched=True, group_size=8, seed=42
    )

    # Row 2: Real clip with a WRONG (shuffled) sentence
    shuf_texts = list(val_texts)
    random.Random(999).shuffle(shuf_texts)
    wrong_embs = encode_corpus(model, tokenizer, shuf_texts, val_xys)
    row_wrong_rand32 = eval_batched_retrieval(model, wrong_embs, rand_idx, batch_size=32)
    row_wrong_len32 = eval_batched_retrieval(model, wrong_embs, len_idx, batch_size=32)

    # Row 3: Constant pose with the EXACT SAME duration
    mean_frame = np.mean([x.mean(axis=0) for x in val_xys[:200]], axis=0)
    const_xys = [np.repeat(mean_frame[None], len(x), axis=0).astype(np.float32) for x in val_xys]
    const_embs = encode_corpus(model, tokenizer, val_texts, const_xys)
    row_const_rand32 = eval_batched_retrieval(model, const_embs, rand_idx, batch_size=32)
    row_const_len32 = eval_batched_retrieval(model, const_embs, len_idx, batch_size=32)

    # Row 4: FSQ v6 round-trip of real val_v2 clips (512 clips, BOTH random & length-matched!)
    fckpt = torch.load(snap / "tokenizer" / "fsq_v6_full" / "fsq_tokenizer.pt", map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    sub512 = rand_idx[:512]
    sub512_lens = [val_lens[i] for i in sub512]
    sub512_len_ord = list(np.argsort(sub512_lens).astype(int))
    sub512_rand_ord = list(range(len(sub512)))
    rt_texts = [val_texts[i] for i in sub512]
    rt_xys = [fsq.decode_clip(fsq.encode_clip(val_xys[i])) for i in sub512]
    rt_embs = encode_corpus(model, tokenizer, rt_texts, rt_xys)
    row_fsq_rand32 = eval_batched_retrieval(model, rt_embs, sub512_rand_ord, batch_size=32)
    row_fsq_len32 = eval_batched_retrieval(model, rt_embs, sub512_len_ord, batch_size=32)

    # Row 5: Dictionary-lookup stitched signs (`SignComposerEngine` using `asl_citizen/train` prototypes, BOTH random & length-matched!)
    cit_tr = load_parquet_clips(["/vol/asl_citizen/train"])
    by_g: dict[str, list[np.ndarray]] = defaultdict(list)
    for c in cit_tr:
        g = c.get("gloss", "").upper().strip()
        if g and 9 <= len(c["xy"]) <= 54:
            by_g[g].append(c["xy"])
    sign_bank = {g: clips[:3] for g, clips in by_g.items()}
    lex_map = {normalize_gloss_key(g): [g] for g in sign_bank}
    fs_protos = json.loads((snap / "fingerspelling" / "letter_prototypes.json").read_text())["prototypes"]
    composer = SignComposerEngine(sign_bank=sign_bank, letter_prototypes=fs_protos, fps=15.0)
    lk_texts, lk_xys = [], []
    lk_rng = np.random.default_rng(42)
    for i in sub512:
        refs = extract_reference_content_glosses(val_texts[i], lex_map)
        if len(refs) >= 2:
            dirs = [SignDirective(gloss=g, kind="LEX") for g in refs[:8]]
            lk_texts.append(val_texts[i])
            lk_xys.append(composer.compose(dirs, [], rng=lk_rng, smooth_final=True)["xy"])
    lk_embs = encode_corpus(model, tokenizer, lk_texts, lk_xys)
    lk_len_ord = list(np.argsort([len(x) for x in lk_xys]).astype(int))
    row_lookup_rand32 = eval_batched_retrieval(model, lk_embs, list(range(len(lk_texts))), batch_size=32)
    row_lookup_len32 = eval_batched_retrieval(model, lk_embs, lk_len_ord, batch_size=32)

    # Row 6 & 7: Padding cheat rows — append 1x and 2x unrelated real val_v2 signing (from OTHER videos!)
    pad_rng = random.Random(777)
    pad1_xys, pad2_xys = [], []
    for idx_i in sub512:
        base_xy = val_xys[idx_i]
        base_vid = val_vids[idx_i]
        others = []
        while len(others) < 2:
            j = pad_rng.randrange(len(val_xys))
            if val_vids[j] != base_vid:
                others.append(val_xys[j])
        d1 = others[0][: max(10, len(base_xy))]
        d2 = others[1][: max(10, len(base_xy))]
        pad1_xys.append(np.concatenate([base_xy, d1], axis=0))
        pad2_xys.append(np.concatenate([base_xy, d1, d2], axis=0))
    pad1_embs = encode_corpus(model, tokenizer, rt_texts, pad1_xys, max_frames=360)
    pad2_embs = encode_corpus(model, tokenizer, rt_texts, pad2_xys, max_frames=360)
    unpad_sub_embs = encode_corpus(model, tokenizer, rt_texts, [val_xys[i] for i in sub512], max_frames=360)
    row_unpad_rand = eval_batched_retrieval(model, unpad_sub_embs, sub512_rand_ord, batch_size=32)
    row_unpad_len = eval_batched_retrieval(model, unpad_sub_embs, sub512_len_ord, batch_size=32)
    row_pad1_rand = eval_batched_retrieval(model, pad1_embs, sub512_rand_ord, batch_size=32)
    row_pad1_len = eval_batched_retrieval(model, pad1_embs, sub512_len_ord, batch_size=32)
    row_pad2_rand = eval_batched_retrieval(model, pad2_embs, sub512_rand_ord, batch_size=32)
    row_pad2_len = eval_batched_retrieval(model, pad2_embs, sub512_len_ord, batch_size=32)

    # Committed LENGTH-MATCHED Pass Bar (locked BEFORE seeing hardened results — stops any length leak!)
    se_margin = 0.015  # > 2 SE at N=1,713
    pass_checks = {
        "real_len_matched_ge_2x_chance": row_real_len32["r1"] >= 0.0625,
        "len_matched_beats_wrong_sentence": (row_real_len32["r1"] - row_wrong_len32["r1"]) > se_margin,
        "len_matched_beats_constant_pose": (row_real_len32["r1"] - row_const_len32["r1"]) > se_margin,
        "len_matched_beats_dictionary_lookup": (row_real_len32["r1"] - row_lookup_len32["r1"]) > se_margin,
        "len_matched_padding_1x_does_not_beat_unpadded": row_pad1_len["r1"] <= row_unpad_len["r1"] and row_pad1_len["mean_sim"] <= row_unpad_len["mean_sim"],
        "len_matched_padding_2x_does_not_beat_unpadded": row_pad2_len["r1"] <= row_unpad_len["r1"] and row_pad2_len["mean_sim"] <= row_unpad_len["mean_sim"],
        "within_video_K8_len_matched_above_chance": row_within_vid8_len["r1"] > (0.125 + 0.03),
        "fsq_v6_len_matched_keeps_most_margin": (row_fsq_len32["r1"] - 0.0313) >= 0.50 * (row_real_len32["r1"] - 0.0313),
    }

    cheat_table = {
        "role": role,
        "motion_arch": motion_arch,
        "text_model_name": text_model_name,
        "similarity_mode": "symmetric_two_way_colbert_fixed96",
        "primary_eval_mode": "length_matched_32",
        "dedup": "exact_plus_jaccard_0.75",
        "internal_dev_best": best_dev_metrics,
        "pass_bar": {"all_passed": all(pass_checks.values()), "checks": pass_checks},
        "untouched_val_v2_cheat_suite": {
            "chance_32": {"r1": 0.0313, "r3": 0.0938, "r5": 0.1563},
            "1_real_val_v2": {"length_matched_32": row_real_len32, "random_32": row_real_rand32},
            "2_real_clip_wrong_sentence": {"length_matched_32": row_wrong_len32, "random_32": row_wrong_rand32},
            "3_constant_pose_same_duration": {"length_matched_32": row_const_len32, "random_32": row_const_rand32},
            "4_dictionary_lookup_stitched": {"length_matched_32": row_lookup_len32, "random_32": row_lookup_rand32},
            "5_fsq_v6_roundtrip_real_val": {"length_matched_32": row_fsq_len32, "random_32": row_fsq_rand32},
            "6_unpadded_512_max360": {"length_matched_32": row_unpad_len, "random_32": row_unpad_rand},
            "7_padded_1x_unrelated_signing": {"length_matched_32": row_pad1_len, "random_32": row_pad1_rand},
            "8_padded_2x_unrelated_signing": {"length_matched_32": row_pad2_len, "random_32": row_pad2_rand},
            "9_within_video_same_signer_K8": {"length_matched": row_within_vid8_len, "random": row_within_vid8_rand},
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_dir = Path(f"/tmp/matcher_v2_{role}")
    save_matcher_checkpoint(model, tokenizer, out_dir, extra_meta=cheat_table)
    (out_dir / "cheat_suite_val_v2.json").write_text(json.dumps(cheat_table, indent=2), encoding="utf-8")

    if push_to_hub:
        HfApi(token=tok_hf).upload_folder(
            folder_path=str(out_dir),
            path_in_repo=repo_subdir,
            repo_id=DATA_REPO,
            repo_type="dataset",
            commit_message=(
                f"Upload Matcher v2 ({role}, {motion_arch}+{text_model_name}, "
                f"len_r1={row_real_len32['r1']}, rand_r1={row_real_rand32['r1']}, wvid8_len={row_within_vid8_len['r1']})"
            ),
        )

    print(f"\n=== MATCHER V2 CHEAT SUITE ({role}) ===", flush=True)
    print(json.dumps(cheat_table, indent=2), flush=True)
    return cheat_table


@app.function(
    image=gpu_image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def eval_saved_matcher_len_matched(role: str = "eval_judge") -> dict[str, Any]:
    """Run the locked length-matched + random cheat suite on an already-uploaded Matcher v2 checkpoint (~25s)."""
    import numpy as np
    import torch
    from huggingface_hub import HfApi, snapshot_download

    from asl_puppet.eval.eval_intelligibility import extract_reference_content_glosses
    from asl_puppet.eval.motion_text_matcher import (
        encode_corpus,
        eval_batched_retrieval,
        eval_within_video_retrieval,
        load_matcher_checkpoint,
    )
    from asl_puppet.synthesis.sign_composer import SignComposerEngine, SignDirective, normalize_gloss_key
    from asl_puppet.tokenizer.fsq_tokenizer import FSQConfig, FactoredASLTokenizer
    from asl_puppet.tokenizer.train_fsq import load_parquet_clips

    device = torch.device("cuda")
    vol.reload()
    tok_hf = _get_hf_token()
    repo_subdir = "eval/matcher_v2_eval_judge" if role == "eval_judge" else "eval/matcher_v2_rl_reward"
    snap = Path(
        snapshot_download(
            repo_id=DATA_REPO,
            repo_type="dataset",
            allow_patterns=[
                f"{repo_subdir}/*",
                f"{repo_subdir}/text_tokenizer/*",
                "how2sign/val_v2/*.parquet",
                "tokenizer/fsq_v6_full/fsq_tokenizer.pt",
                "fingerspelling/letter_prototypes.json",
            ],
            token=tok_hf,
        )
    )
    model, tokenizer, ckpt = load_matcher_checkpoint(snap / repo_subdir, device)
    h2s_val = [c for c in load_parquet_clips([str(snap / "how2sign" / "val_v2")]) if (c.get("english") or "").strip()]
    val_texts = [c["english"] for c in h2s_val]
    val_xys = [c["xy"] for c in h2s_val]
    val_lens = [len(x) for x in val_xys]
    val_vids = [_video_id_of(c) for c in h2s_val]
    rand_idx = list(range(len(h2s_val)))
    random.Random(42).shuffle(rand_idx)
    len_idx = list(np.argsort(val_lens).astype(int))

    val_embs = encode_corpus(model, tokenizer, val_texts, val_xys)
    row_real_rand32 = eval_batched_retrieval(model, val_embs, rand_idx, batch_size=32)
    row_real_len32 = eval_batched_retrieval(model, val_embs, len_idx, batch_size=32)
    row_wvid_rand = eval_within_video_retrieval(model, val_embs, val_vids, clip_lengths=val_lens, length_matched=False, group_size=8, seed=42)
    row_wvid_len = eval_within_video_retrieval(model, val_embs, val_vids, clip_lengths=val_lens, length_matched=True, group_size=8, seed=42)

    shuf_texts = list(val_texts)
    random.Random(999).shuffle(shuf_texts)
    wrong_embs = encode_corpus(model, tokenizer, shuf_texts, val_xys)
    row_wrong_rand32 = eval_batched_retrieval(model, wrong_embs, rand_idx, batch_size=32)
    row_wrong_len32 = eval_batched_retrieval(model, wrong_embs, len_idx, batch_size=32)

    mean_frame = np.mean([x.mean(axis=0) for x in val_xys[:200]], axis=0)
    const_xys = [np.repeat(mean_frame[None], len(x), axis=0).astype(np.float32) for x in val_xys]
    const_embs = encode_corpus(model, tokenizer, val_texts, const_xys)
    row_const_rand32 = eval_batched_retrieval(model, const_embs, rand_idx, batch_size=32)
    row_const_len32 = eval_batched_retrieval(model, const_embs, len_idx, batch_size=32)

    fckpt = torch.load(snap / "tokenizer" / "fsq_v6_full" / "fsq_tokenizer.pt", map_location=device, weights_only=False)
    fsq = FactoredASLTokenizer(FSQConfig.from_dict(fckpt["config"])).to(device).eval()
    fsq.load_state_dict(fckpt["state_dict"])
    sub512 = rand_idx[:512]
    sub512_len_ord = list(np.argsort([val_lens[i] for i in sub512]).astype(int))
    sub512_rand_ord = list(range(len(sub512)))
    rt_texts = [val_texts[i] for i in sub512]
    rt_xys = [fsq.decode_clip(fsq.encode_clip(val_xys[i])) for i in sub512]
    rt_embs = encode_corpus(model, tokenizer, rt_texts, rt_xys)
    row_fsq_rand32 = eval_batched_retrieval(model, rt_embs, sub512_rand_ord, batch_size=32)
    row_fsq_len32 = eval_batched_retrieval(model, rt_embs, sub512_len_ord, batch_size=32)

    cit_tr = load_parquet_clips(["/vol/asl_citizen/train"])
    by_g: dict[str, list[np.ndarray]] = defaultdict(list)
    for c in cit_tr:
        g = c.get("gloss", "").upper().strip()
        if g and 9 <= len(c["xy"]) <= 54:
            by_g[g].append(c["xy"])
    sign_bank = {g: clips[:3] for g, clips in by_g.items()}
    lex_map = {normalize_gloss_key(g): [g] for g in sign_bank}
    fs_protos = json.loads((snap / "fingerspelling" / "letter_prototypes.json").read_text())["prototypes"]
    composer = SignComposerEngine(sign_bank=sign_bank, letter_prototypes=fs_protos, fps=15.0)
    lk_texts, lk_xys = [], []
    lk_rng = np.random.default_rng(42)
    for i in sub512:
        refs = extract_reference_content_glosses(val_texts[i], lex_map)
        if len(refs) >= 2:
            dirs = [SignDirective(gloss=g, kind="LEX") for g in refs[:8]]
            lk_texts.append(val_texts[i])
            lk_xys.append(composer.compose(dirs, [], rng=lk_rng, smooth_final=True)["xy"])
    lk_embs = encode_corpus(model, tokenizer, lk_texts, lk_xys)
    lk_len_ord = list(np.argsort([len(x) for x in lk_xys]).astype(int))
    row_lookup_rand32 = eval_batched_retrieval(model, lk_embs, list(range(len(lk_texts))), batch_size=32)
    row_lookup_len32 = eval_batched_retrieval(model, lk_embs, lk_len_ord, batch_size=32)

    pad_rng = random.Random(777)
    pad1_xys, pad2_xys = [], []
    for idx_i in sub512:
        base_xy = val_xys[idx_i]
        base_vid = val_vids[idx_i]
        others = []
        while len(others) < 2:
            j = pad_rng.randrange(len(val_xys))
            if val_vids[j] != base_vid:
                others.append(val_xys[j])
        d1 = others[0][: max(10, len(base_xy))]
        d2 = others[1][: max(10, len(base_xy))]
        pad1_xys.append(np.concatenate([base_xy, d1], axis=0))
        pad2_xys.append(np.concatenate([base_xy, d1, d2], axis=0))
    pad1_embs = encode_corpus(model, tokenizer, rt_texts, pad1_xys, max_frames=360)
    pad2_embs = encode_corpus(model, tokenizer, rt_texts, pad2_xys, max_frames=360)
    unpad_embs = encode_corpus(model, tokenizer, rt_texts, [val_xys[i] for i in sub512], max_frames=360)
    row_unpad_rand = eval_batched_retrieval(model, unpad_embs, sub512_rand_ord, batch_size=32)
    row_unpad_len = eval_batched_retrieval(model, unpad_embs, sub512_len_ord, batch_size=32)
    row_pad1_rand = eval_batched_retrieval(model, pad1_embs, sub512_rand_ord, batch_size=32)
    row_pad1_len = eval_batched_retrieval(model, pad1_embs, sub512_len_ord, batch_size=32)
    row_pad2_rand = eval_batched_retrieval(model, pad2_embs, sub512_rand_ord, batch_size=32)
    row_pad2_len = eval_batched_retrieval(model, pad2_embs, sub512_len_ord, batch_size=32)

    se_margin = 0.015
    pass_checks = {
        "real_len_matched_ge_2x_chance": row_real_len32["r1"] >= 0.0625,
        "len_matched_beats_wrong_sentence": (row_real_len32["r1"] - row_wrong_len32["r1"]) > se_margin,
        "len_matched_beats_constant_pose": (row_real_len32["r1"] - row_const_len32["r1"]) > se_margin,
        "len_matched_beats_dictionary_lookup": (row_real_len32["r1"] - row_lookup_len32["r1"]) > se_margin,
        "len_matched_padding_1x_does_not_beat_unpadded": row_pad1_len["r1"] <= row_unpad_len["r1"] and row_pad1_len["mean_sim"] <= row_unpad_len["mean_sim"],
        "len_matched_padding_2x_does_not_beat_unpadded": row_pad2_len["r1"] <= row_unpad_len["r1"] and row_pad2_len["mean_sim"] <= row_unpad_len["mean_sim"],
        "within_video_K8_len_matched_above_chance": row_wvid_len["r1"] > (0.125 + 0.03),
        "fsq_v6_len_matched_keeps_most_margin": (row_fsq_len32["r1"] - 0.0313) >= 0.50 * (row_real_len32["r1"] - 0.0313),
    }
    out = {
        "role": role,
        "primary_eval_mode": "length_matched_32",
        "pass_bar": {"all_passed": all(pass_checks.values()), "checks": pass_checks},
        "untouched_val_v2_cheat_suite": {
            "1_real_val_v2": {"length_matched_32": row_real_len32, "random_32": row_real_rand32},
            "2_real_clip_wrong_sentence": {"length_matched_32": row_wrong_len32, "random_32": row_wrong_rand32},
            "3_constant_pose_same_duration": {"length_matched_32": row_const_len32, "random_32": row_const_rand32},
            "4_dictionary_lookup_stitched": {"length_matched_32": row_lookup_len32, "random_32": row_lookup_rand32},
            "5_fsq_v6_roundtrip_real_val": {"length_matched_32": row_fsq_len32, "random_32": row_fsq_rand32},
            "6_unpadded_512_max360": {"length_matched_32": row_unpad_len, "random_32": row_unpad_rand},
            "7_padded_1x_unrelated_signing": {"length_matched_32": row_pad1_len, "random_32": row_pad1_rand},
            "8_padded_2x_unrelated_signing": {"length_matched_32": row_pad2_len, "random_32": row_pad2_rand},
            "9_within_video_same_signer_K8": {"length_matched": row_wvid_len, "random": row_wvid_rand},
        },
    }
    p = Path(f"/tmp/cheat_suite_len_matched_{role}.json")
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    HfApi(token=tok_hf).upload_file(
        path_or_fileobj=str(p),
        path_in_repo=f"{repo_subdir}/cheat_suite_len_matched_val_v2.json",
        repo_id=DATA_REPO,
        repo_type="dataset",
        commit_message=f"Upload length-matched val_v2 cheat suite ({role}, len_r1={row_real_len32['r1']}, all_passed={out['pass_bar']['all_passed']})",
    )
    print(f"\n=== LENGTH-MATCHED CHEAT SUITE ({role}) ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def main(role: str = "both", eval_only: bool = False) -> None:
    if eval_only:
        if role == "both":
            f1 = eval_saved_matcher_len_matched.spawn(role="eval_judge")
            f2 = eval_saved_matcher_len_matched.spawn(role="rl_reward")
            print(json.dumps({"eval_judge": f1.get(), "rl_reward": f2.get()}, indent=2), flush=True)
        else:
            print(json.dumps(eval_saved_matcher_len_matched.remote(role=role), indent=2), flush=True)
        return
    if role == "both":
        f_judge = train_and_verify_matcher.spawn(role="eval_judge", seed=42)
        f_rew = train_and_verify_matcher.spawn(role="rl_reward", seed=101)
        res = {"eval_judge": f_judge.get(), "rl_reward": f_rew.get()}
        print(json.dumps(res, indent=2), flush=True)
    else:
        print(json.dumps(train_and_verify_matcher.remote(role=role), indent=2), flush=True)
