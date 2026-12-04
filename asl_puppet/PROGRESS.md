# ASL Puppet (`ft-mistral`) — Session Progress & Handoff Log

**Last updated:** 2026-12-04 (21:41 IST)  
**Deadline:** Dec 10, 2026, 11:59 PM CET (10:59 PM UTC)  
**Track / Base Model:** `ft-mistral` · `mistralai/Ministral-3-8B-Instruct-2512-BF16`  
**Partner Tracks:** `["modal", "nebius", "white-circle"]`  
**Private Repo / Branch:** `aakar-mutha/halo-private` (`work`, synced to Halo `competition` `db5cca3f2f529557a50dc9c76d116469dfbbdb32`)  
**HuggingFace Private Repos (flip public before cutoff):** `iamaakar/asl`, `iamaakar/asl-puppet-sft`, `iamaakar/asl-puppet-grpo`, `iamaakar/ministral3-8b-asl-puppet-sft`, `iamaakar/ministral3-8b-asl-puppet-grpo`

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

### Gate 0 — Factored Per-Part FSQ Motion Tokenizer & Ceiling Test B (v5: 13/13 FROZEN NUMERIC GATES PASS; FLUENT SIGNER CHECK PENDING)
- **Run 1 (`fsq_ceiling_b`, 4-part, no norm):** `lwrist=0.112`, `rwrist=0.128`, **but `face` collapsed (`util=0.3%`, `yaw=-0.03`, `brow=-0.02`)**.
- **Run 2 (`fsq_ceiling_b_v2`, 4-part, global per-channel norm):** Fixed `face` (`brow=0.495`), **but inflated static torso joints 5–12× over wrists (`lwrist=0.245`, worse than frozen `0.239`, `path=0.58`)**.
- **Run 3 (`fsq_ceiling_b_v3`, commit `ddc196cb8ba7`, 6-part FSQ, 55 Tekken tok/s) & Run 4 (`fsq_ceiling_b_v4`, commit `90ef7f6858da`, 4D face):** Fixed wrists (`0.0326`, `path=0.934`, `r=0.968`) and head motion (`0.0209`, `r=0.917`), passing **12/13** frozen gates; `nmm_brow_raise_corr` stalled at `0.6386 < 0.65` because raw unstandardized NMM loss was only 2.6% of total loss. Independently audited by Gemini 4 Hydrogen (`0` leakage, `11.0000` tok/step across all 1,729 clips, `0.00%` over 1,536).
- **Run 5 (`fsq_ceiling_b_v5`, commit `2c0ea197b2c8`, data-scaled + within-clip demeaned NMM loss + long-gap hold/mask + asymmetric bbox pad + fixed `wh-q`/compound NMM scoring):**
  - Judged strictly from `iamaakar/asl/tokenizer/fsq_ceiling_b_v5/ceiling_b_gate_table.json` via `train_fsq.py --judge`: **`EXIT_CODE=0` — `13/13` FROZEN NUMERIC GATES PASS** (on `val = 274` clips across `17` unseen video sessions; `is_val_prototype: true`, retrain on `train` next):
    - Wrists: `wrist_mpjpe=0.0328` (vs static `0.2067`), `wrist_path_ratio=0.9334`, `wrist_traj_corr=0.9664`
    - Head: `head_mpjpe=0.0208` (vs static `0.0453`), `head_path_ratio=0.8665`, `head_traj_corr=0.9142`, `headshake_energy_ratio=0.8592`
    - Hands: `lhand=0.0385`, `rhand=0.0399` (avg `0.0392 <= 0.0450`), `palm_facing_acc=94.95%` (vs `70.9%` majority)
    - Face/NMM: `face_local_mpjpe=0.0108`, `yaw=0.8783`, `roll=0.8801`, **`nmm_brow_raise_corr=0.9496`** (up from `0.6386`; unseen archery clip `#14` jumped `-0.461 → +0.953`!)
    - Codebook util: `torso=100%`, `larm=91.8%`, `rarm=92.8%`, `lhand=96.9%`, `rhand=98.4%`, `face=99.6%` (`min=91.8%`).

### Gate 1 — External Judges, Nebius Gloss Pipeline & Halo Configs (BUILT & TESTED)
- All 14 unit tests passing across `asl_puppet/tests/` (commits `ee11fb48`, `596ee858`, `a362596a`):
  - Per-part banded DTW-MPJPE + NMM + paired bootstrap (`asl_puppet/eval/metrics.py`)
  - Pure-NumPy TF-IDF **Retrieval Floor** (`asl_puppet/eval/retrieval_baseline.py`)
  - Independent **ASL-Citizen isolated-sign recognizer** + sliding-window gloss spotter (`asl_puppet/eval/sign_recognizer.py`)
  - Contrastive **Text-to-Motion R-Precision** dual encoder (`asl_puppet/eval/r_precision.py`)
  - **Nebius Token Factory** silver English → `<gloss>` + `<nmm>` annotator (`asl_puppet/data/annotate_gloss_nebius.py`, verified **100/100 in ~15s, 0 failures** on `Qwen/Qwen3-30B-A3B-Instruct-2507`; refined `topic:brow-raise` vs. `yn-q:brow-raise` & gloss hygiene)
  - Halo SFT/Offline-GRPO dataset & deterministic reward builder (`asl_puppet/data/build_halo_datasets.py`) + verified `ft-mistral` configs (`asl_puppet/configs/sft_ministral3_8b_asl.yaml`, `offline_grpo_ministral3_8b_asl.yaml`).

---

## 2. Completed on 2026-12-04 (Gate 1 Complete → Gate 2 Halo SFT Complete → Stage-2 GRPO Live)

- **Full How2Sign Pose Extraction on Modal (`10× L4`, ~105 FPS/L4, `bdanko/how2sign-rgb-front-clips` HF tars):**
  - `how2sign/test_v2`: **2,334 / 2,343 clips** (99.6% ok, 220,785 frames, 143 MB).
  - `how2sign/train_v2`: **30,949 / 31,047 clips** (99.7% ok, 2,999,455 frames, 1.94 GB).
  - Total extracted on `iamaakar/asl`: **35,018 clips / 3.38M WholeBody frames**.
- **Full Nebius Token Factory Gloss + NMM Annotation (`Qwen/Qwen3-30B-A3B-Instruct-2507`):**
  - `val_v2`: 1,735/1,735, `test_v2`: 2,334 reconciled, `train_v2`: 30,948 reconciled (99.997% coverage), uploaded to `iamaakar/asl/glosses/`.
- **Final FSQ v5 Tokenizer (`iamaakar/asl/tokenizer/fsq_v5_full`, Modal `am13480` L4, `is_val_prototype: false`):**
  - Trained on **30,516 strictly deduped `train_v2` clips** (288 eval-overlap clips dropped).
  - **13/13 FROZEN GATES PASS on BOTH `val_v2` (1,729 clips) AND `test_v2` (2,315 clips):**
    - `test_v2`: `wrist=0.0249`, `path=0.952`, `r=0.974`, `head=0.0198`, `hand=0.0332`, `palm=95.4%`, `face=0.0090`, `yaw=0.893`, `roll=0.880`, `brow=0.950`, **`min_codebook_util=100.0%`**.
- **Gate-1 `test_v2` Retrieval Floor (`iamaakar/asl/eval/gate1_v1/`):** `wrist_dtw=0.3974`, `body_dtw=0.1772`, `lhand=0.2418`, `rhand=0.2191`, `palm=62.5%`, `nmm=63.5%`.
- **White Circle 5-Policy ASL Puppet Quality Checklist (`environment_id: 5d9c7afb-70d6-4bd9-8397-da5e9bad48d4`):**
  - Synced via `asl_puppet/eval/whitecircle_setup.py` + `asl_puppet/configs/whitecircle_policies.json` (11-char FSQ token schema). Smoke test: `good_asl=1.000` (0/5 flagged), `bad_english_missing_nmm=0.200` (4/5 flagged).
- **Halo 1.3.0 Stage-1 SFT Complete (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, Modal `am13480` `2× H200`):**
  - Trained on private `iamaakar/asl-puppet-sft` (**37,659 rows**: 30,127 deduped ASL + 7,532 UltraChat 20% replay), 386 steps / 2 epochs in `61m 52s` (`train_loss=1.677`, `eval_loss=1.674`, peak `63.9 GiB`), pushed to private `iamaakar/ministral3-8b-asl-puppet-sft`.
- **Stage-1 Anti-Slop Evaluation on Unseen `test_v2` (`asl_puppet/eval/eval_asl_model.py`):**
  - **Base `Ministral-3-8B`:** `0.0%` decodable, `headline=0.0590`, White Circle `zero_flag=0.0%`.
  - **Stage-1 SFT (`t=0.75, top_p=0.92`):** `100%` decodable, **beats Retrieval Floor** on `wrist_dtw=0.3601` (vs `0.3974`), `body_dtw=0.1610` (vs `0.1772`), `lhand=0.2179` (vs `0.2418`), `face=0.0456` (vs `0.0498`), `palm=69.4%` (vs `62.5%`), high prompt diversity (`pairwise_wrist_l2=0.771`), `headline=0.3744`.
  - **Remaining bug caught by anti-slop eval + White Circle:** 89% of clips drift into 2-step resting oscillation instead of emitting `</motion>` (`has_motion_tags=10.9%`, `duration_ratio=4.51x`, `wrist_path_ratio=0.453`, White Circle truncation flag `81.6%`).
- **Stage-2 Halo 1.3.0 Offline GRPO (`asl_puppet/modal/stage2_grpo_modal.py`, deployed on Modal `am13480`):**
  - vLLM `K=8` rollouts (600 prompts, 4 plain + 4 `rep_pen=1.08`) → D3 kinematic + hard clean-stop/anti-oscillation + 25% live White Circle 5-policy scoring → `halo launch grpo/offline` (`loss_type: grpo`, `best_completion_emphasis: 2.0`, `kl_beta: 0.02`) → unseen `test_v2` re-eval.

---

## 3. Next Steps (Dec 5–9 → Cutoff Dec 10, 11:59 PM CET)

1. Verify Stage-2 Offline GRPO crushes the truncation/oscillation flag (`81.6% → <15%`) and boosts `wrist_path_ratio`, `duration_ratio`, and D3 viewer visual quality (optional Round 2 GRPO or ASL-Citizen lexical anchor if needed).
2. Run Competition Step 4 General Capability check (Base vs. SFT vs. GRPO) and 3-seed final eval via single-command `finetune.eval_command`.
3. Build & publish the public HF Space writeup (`"Platforms used"` covering `modal`, `nebius`, `white-circle`) + interactive 60 FPS D3 ASL Puppet demo.
4. Fill `competition/submission.yaml` (`final_review: true`, `partner_tracks: ["modal", "nebius", "white-circle"]`) + `competition/SUBMISSION.md`, flip HF repos public, post on X, and push final commit before Dec 10, 11:59 PM CET.
