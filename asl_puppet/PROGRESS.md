# ASL Puppet (`ft-mistral`) — Session Progress & Handoff Log

**Last updated:** 2026-12-03 (12:36 IST)  
**Deadline:** Dec 10, 2026, 11:59 PM CET (10:59 PM UTC)  
**Track / Base Model:** `ft-mistral` · `mistralai/Ministral-3-8B-Instruct-2512-BF16`  
**Private Repo / Branch:** `aakar-mutha/halo-private` (`work`, synced to Halo `competition` `db5cca3f2f529557a50dc9c76d116469dfbbdb32`)  
**HuggingFace Dataset Repo:** `iamaakar/asl` (private while working; flip public before cutoff)  
**Partner Credits Available:** Kaggle (`T4 × 2`), Nebius Token Factory (`partner_tracks: ["nebius"]`), HuggingFace Jobs & Spaces

---

## 1. Completed Today (2026-12-02 → 03)

### Competition Setup & Architecture Lock-In
- Merged latest `halo/competition` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) into `work` and updated `base_commit`, `track: "ft-mistral"`, `extra.model`, and Acknowledgment (`@aakar-mutha, 2026-12-02`) in `competition/submission.yaml` and `competition/SUBMISSION.md` (commits `063a579e`, `d34e4aef`).
- Audited `halo-private` internals and pivoted from Video → ASL Text (blocked by text-only GRPO in Halo and How2Sign green-screen overfitting on Competition Step 2) to **English → `<gloss>` + `<nmm>` + Factored Discrete Motion Codes → Real-Time 60 FPS D3 Articulated ASL Puppet**, unlocking packed text SFT + untouched Halo Offline GRPO on `Ministral-3-8B`.

### Gate 0 — Raw Video Extraction & Ceiling Test A (EXTRACTED; HUMAN VISUAL CHECK PENDING)
- Built canonical WholeBody pose pipeline (`asl_puppet/data/pose_schema.py`), Kaggle `T4 × 2` zip-streaming DWPose (`rtmlib`) extractor (`asl_puppet/data/extract_poses.py`), 60 FPS D3 articulated puppet viewer with 21-pt palm-shaded hands + 68-pt expressive face + Blind Mode (`asl_puppet/viewer/index.html`), and self-contained Kaggle notebook (`asl_puppet/kaggle/gate0_extract_kaggle.ipynb`).
- **Extracted full How2Sign `val` split on Kaggle `T4 × 2`:** **1,735 / 1,739 clips (99.8% ok, 158,337 frames)** at **~54 FPS combined** (`27.0 FPS/T4`), backed up permanently to **`iamaakar/asl` (`how2sign/val_v2`)**.
- **Real catches fixed during Ceiling Test A:**
  1. `rtmlib` overwrites `onnxruntime-gpu` with CPU `onnxruntime` → fixed via clean reinstall + `ort.preload_dlls()` + fail-loud `CUDAExecutionProvider` check (`f8ce01c3`).
  2. Multi-GPU workers raced on `/root/.cache/rtmlib/` → fixed via parent-process cache pre-warm (`e358288e`).
  3. 2D fixed arm bone-length retargeting distorted 3D foreshortening & ASL sign location on chin/chest → switched default to `enforce_bone_lengths=False`, calibrated RTMW `conf_thresh=0.55`, added `--det-every 15` YOLOX bbox caching (2.2× speedup: `11.5 → 27.0 FPS/T4`), and rounded puppet head crown (`2948ade3`).
  4. Confirmed multi-signer duplicate English sentences exist in How2Sign (`-1-` vs `-2-`) → enforced normalized-English grouping/deduplication across splits to pass Competition Step 3 (Contamination check).
  5. Verified real facial NMM separation on raw How2Sign poses: `neg` clips showed ~2× mean `headshake_score` vs. `neutral` (`0.222` vs `0.115`).

### Gate 0 — Factored Per-Part FSQ Motion Tokenizer & Ceiling Test B (v3 FIXED & VERIFIED; FULL T4 RUN + VISUAL CHECK NEXT)
- **Run 1 (4-part FSQ, no part standardization, 80 epochs):** `body=0.0557`, `lwrist=0.112`, `rwrist=0.128`, `lh=0.0382`, `rh=0.0412`, `palm_acc=95.3%`, **but `face` collapsed (`util=0.3%`, `yaw_r=-0.03`, `brow_r=-0.02`)**.
- **Run 2 (4-part FSQ, global per-channel norm, 80 epochs, `tokenizer/fsq_ceiling_b_v2`):** Fixed `face` (`face=0.0083`, `yaw_r=0.914`, `brow_r=0.495`), **but per-channel standardization on `body` silently inflated 9 static torso/head joints 5–12× over wrists**, causing left-wrist error to double (`0.112 → 0.245`, worse than frozen `0.239`!) and path ratio to fall to `0.58–0.60`, hidden by the 13-joint average `body_mpjpe=0.059`.
- **v3 Architecture & Audit Fixes (15/15 unit tests passing):**
  1. **6-part FSQ (`fsq_tokenizer.py`):** Split `body` into `torso` (48 codes, uniform scale), `larm` (512 codes, 3× wrist weight), `rarm` (512 codes, 3× wrist weight), `lhand` (512), `rhand` (512), and `face` (384 codes, per-channel norm + 3× brow NMM weight).
  2. **Tekken-aligned compact ASCII codes:** `11.00` Ministral-3 Tekken tokens/step = **`55.0 tok/sec`** at 5 Hz (down from `86 tok/sec`, zero cross-part BPE merges, fits ~26s clips inside `max_completion_length: 1536`).
  3. **Hard baselines & pre-registered numeric gates (`train_fsq.py`, `eval/metrics.py`):** Added per-clip static, global static, stride-3 linear interp oracle, and majority-palm baselines + explicit L/R wrist MPJPE, path-length ratio, and trajectory correlation; fixed 13-joint dilution in `eval/metrics.py` and `score_grpo_completion()`.
  4. **Data & license hygiene:** Union-find session (`video_id`) + sentence splitting in `train_fsq.py`; separated `video_id` from `signer_id` + added `--clip-start/--clip-end` sharding in `extract_poses.py`; removed silent `english.upper()` gloss fallback in `build_halo_datasets.py`; uploaded CC BY-NC 4.0 `README.md` to `iamaakar/asl` (and confirmed ASL Citizen's MSR license forbids redistribution — train locally/on Kaggle only, never upload ASL Citizen data to HF).
  5. **CPU smoke proof on 300 real `val_v2` clips / 60 unseen-session val clips (`hidden=64`, 10–15 epochs):** `wrist_mpjpe` dropped from `0.210` (static baseline) / `0.245` (Run 2 left wrist) to **`<0.06`**, `wrist_path_ratio ≈ 1.0`, `wrist_traj_corr ≥ 0.95`. Ready for full 80-epoch `hidden=192` Kaggle T4 run (`tokenizer/fsq_ceiling_b_v3`) + side-by-side human visual check in `viewer/index.html`.

### Gate 1 — External Judges, Nebius Gloss Pipeline & Halo Configs (BUILT & TESTED)
- All 14 unit tests passing across `asl_puppet/tests/` (commits `ee11fb48`, `596ee858`, `a362596a`):
  - Per-part banded DTW-MPJPE + NMM + paired bootstrap (`asl_puppet/eval/metrics.py`)
  - Pure-NumPy TF-IDF **Retrieval Floor** (`asl_puppet/eval/retrieval_baseline.py`)
  - Independent **ASL-Citizen isolated-sign recognizer** + sliding-window gloss spotter (`asl_puppet/eval/sign_recognizer.py`)
  - Contrastive **Text-to-Motion R-Precision** dual encoder (`asl_puppet/eval/r_precision.py`)
  - **Nebius Token Factory** silver English → `<gloss>` + `<nmm>` annotator (`asl_puppet/data/annotate_gloss_nebius.py`, verified **100/100 in ~15s, 0 failures** on `Qwen/Qwen3-30B-A3B-Instruct-2507`; refined `topic:brow-raise` vs. `yn-q:brow-raise` & gloss hygiene)
  - Halo SFT/Offline-GRPO dataset & deterministic reward builder (`asl_puppet/data/build_halo_datasets.py`) + verified `ft-mistral` configs (`asl_puppet/configs/sft_ministral3_8b_asl.yaml`, `offline_grpo_ministral3_8b_asl.yaml`).

---

## 2. Tomorrow's Plan (2026-12-03)

1. **Wrap Ceiling Test B (5 min):**
   - Confirm `/kaggle/working/fsq_ceiling_b_v2` (Epoch 80 final metrics + `fsq_tokenizer.pt` + `ceiling_b_real.json` / `ceiling_b_fsq.json`) is uploaded to `iamaakar/asl` under `tokenizer/fsq_ceiling_b_v2`.
   - Visually inspect Real vs. FSQ Round-Trip side-by-side in `asl_puppet/viewer/index.html`.
2. **Data Extraction on Kaggle `T4 × 2` (parallel with Nebius):**
   - Add `--clip-start / --clip-end` sharding to `extract_poses.py`.
   - Extract **How2Sign `test`** (2,343 clips, ~65 min) → upload to `iamaakar/asl` (`how2sign/test_v2`).
   - Extract **ASL Citizen** subset (top 300 signs for independent handshape recognizer) → upload to `iamaakar/asl` (`asl_citizen/`).
   - Start sharded **How2Sign `train`** extraction (e.g., 10k–31k clips in clean 5–6h chunks) → upload to `iamaakar/asl` (`how2sign/train_v2`).
3. **Nebius Token Factory Gloss/NMM Annotation (local, zero GPU):**
   - Download `how2sign_realigned_{val,test,train}.csv` (6 MB total) and run `annotate_gloss_nebius.py` on full `val` + `test` (~5 min) and `train` (~45 min), uploading clean gloss JSONLs to `iamaakar/asl`.
4. **Train Gate-1 Evaluators & Build Stage-1 SFT Mix:**
   - Train final **FSQ tokenizer** on full extracted `train` poses.
   - Train independent **ASL-Citizen recognizer** (`sign_recognizer.py`) and **R-Precision embedder** (`r_precision.py`), and record **Real Ceiling**, **FSQ Ceiling**, and **Retrieval Floor** on How2Sign `test`.
   - Build strictly deduplicated Stage-1 SFT dataset (`build_halo_datasets.py`) with **~20% general-capability text replay** (Competition Step 4) and push to `iamaakar/asl`.
5. **Gate 2 — Halo Training on HuggingFace Jobs (`ft-mistral`):**
   - Run Stage-1 SFT (`sft_ministral3_8b_asl.yaml`) → generate `K=8` vLLM rollouts → score deterministically → run Stage-2 Offline GRPO (`offline_grpo_ministral3_8b_asl.yaml`) → verify Step 4 General Check + build single-command `finetune.eval_command` + live HF Space D3 puppet demo.
