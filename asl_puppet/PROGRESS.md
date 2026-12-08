# ASL Puppet (`ft-mistral`) — Session Progress & Handoff Log

**Last updated:** 2026-12-04 (23:40 IST)  
**Deadline:** Dec 10, 2026, 11:59 PM CET (10:59 PM UTC)  
**Track / Base Model:** `ft-mistral` ONLY · `mistralai/Ministral-3-8B-Instruct-2512-BF16`  
**Partner Tracks:** `["modal", "nebius", "white-circle"]`  
**Private Repo / Branch:** `aakar-mutha/halo-private` (`work` @ `f4dee74b`, 0 Halo core edits, synced to Halo `competition` `db5cca3f2f529557a50dc9c76d116469dfbbdb32`)  
**Upstream Halo Contribution:** Bug report `whitecircle/halo#402` + PR `whitecircle/halo#401` (`Dockerfile.vllm` `python -> python3` symlink + verification test, awaiting maintainer `/approve @aakar-mutha`)  
**HuggingFace Private Repos (DO NOT flip public until approved):** `iamaakar/asl`, `iamaakar/asl-puppet-sft`, `iamaakar/asl-puppet-grpo`, `iamaakar/ministral3-8b-asl-puppet-sft`, `iamaakar/ministral3-8b-asl-puppet-grpo`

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
- **Stage-2 Halo 1.3.0 Offline GRPO COMPLETE (`asl_puppet/modal/stage2_grpo_modal.py`, Modal `am13480`, `fc-01M90Z45G95ZM8J4BCGS1NDDG6`):**
  - **Step 1 (vLLM `1× H200`, `halo:vllm-0.32.0-1.3.0`):** Generated **4,800 rollouts** (`K=8 × 600` prompts: 4 plain + 4 `rep_pen=1.08`) in **199s** at **10k–13.3k tok/s** (note: staged weights to `/tmp` NVMe, `VLLM_USE_V2_MODEL_RUNNER=0`, `enforce_eager=True`, `limit_mm_per_prompt={"image": 0}`).
  - **Step 2 (`1× L4`):** Scored all 4,800 rollouts with D3 kinematics + clean-stop/anti-oscillation gates + **1,411 live White Circle verdicts** across 200 full `K=8` groups → pushed **592 groups (4,736 rollouts)** to private `iamaakar/asl-puppet-grpo` (`mean_worst=0.2845 → mean_best=0.6357`).
  - **Step 3 (`2× H200`, untouched `halo launch grpo/offline`):** 562/562 steps (2.0 epochs, `loss_type: grpo`, `best_completion_emphasis: 2.0`, `kl_beta: 0.02`, `generate_eval_examples: false`, `2.33 s/step`, `52.9 GiB` peak, `+0.71 nats/token` pos-vs-neg separation) → pushed private `iamaakar/ministral3-8b-asl-puppet-grpo`.
  - **Step 4 (`1× H200`, unseen `test_v2`, `N=120`, pure `temp=0.75, rep_pen=1.0`, `iamaakar/asl/eval/grpo_stage2_r1_t075_s42/`):**
    - Clean `</motion>` closure: **`10.9% → 100.0%` (120/120)**; Valid tuple frac: **`86.3% → 99.79%`**; Repeat frac: **`0.134 → 0.053`**.
    - Duration ratio: **`4.51× → 1.10×`** (ideal `1.00×`); Wrist path ratio: **`0.453 → 0.588`**.
    - DTW MPJPE (all beat Retrieval Floor): `wrist=0.3488`, `body=0.150`, `face=0.043`, `rhand=0.213`, `lhand=0.218`, `palm=67.1%`, `nmm=61.1%`.
    - White Circle 5-Policy Judge: Truncation flag **`81.6% → 0.0%` (0/39)**; Zero-flag rate **`18.4% → 89.7%`**; Mean WC reward **`0.826 → 0.9795`** (only remaining flag: NMM `10.3%`, 4/39). Headline score: `0.0590 (Base) → 0.3744 (SFT) → 0.4315 (GRPO)`.
- **HONEST `30×30` Matched-vs-Random Trajectory Permutation Audit (CRITICAL FINDING):**
  - Audited local viewer JSONs (`C:\Users\qc_wo\OneDrive\Desktop\Projects\halo\{sft_stage1_t075,grpo_stage2_t075}_viewer_{real,pred}.json`, 30/30 IDs aligned) on **raw**, **clip-centered** (removes framing/height offset), and **velocity** wrist trajectories:
    - **Stage-1 SFT (`N=30`):** `RAW` `0.6395` vs `0.7004` (`closer=19/30`, `R@1=2/30`); **`CENTERED` `0.3275` vs `0.3239` (`R@1=0/30`, `corr=+0.116` vs `+0.099`)**; **`VEL` `0.1304` vs `0.1281` (`R@1=1/30`, `corr=+0.099` vs `+0.102`)**.
    - **Stage-2 GRPO (`N=30`):** `RAW` `0.5734` vs `0.5368` (`closer=15/30`, `R@1=1/30`); **`CENTERED` `0.3554` vs `0.3479` (`R@1=1/30`, `corr=+0.256` vs `+0.198`)**; **`VEL` `0.1159` vs `0.1168` (`R@1=0/30`, `corr=+0.248` vs `+0.225`)**.
  - **Root-Cause Diagnosis (why Stage 1 isn't grounding real per-sign trajectories yet):**
    1. **No isolated-sign lexical anchor:** Training only on 30k unaligned 5–12s How2Sign paragraphs (~12 words, 11 signers, zero word boundaries) forces the LLM to deconvolve the entire ASL vocabulary from sentence-level supervision alone.
    2. **Base-52 serialization scrambles FSQ 3D topology (`fsq_tokenizer.py:132-137`):** `(8,8,8)` FSQ flattens `(d0,d1,d2)` in base-8 (`d0 + 8*d1 + 64*d2`), then `_encode_dl` re-encodes in base-52 (`val // 52`, `val % 52`). Because `52` does not divide `64`, stepping `+1` along `d2` scrambles both digit and letter (`+12 mod 52`), destroying spatial neighborhood structure for the LLM.
    3. **Severe Stage-1 SFT underfitting:** Stopped at 386 steps (2 epochs, `lr=1e-5`) with `train_loss=1.677 == eval_loss=1.674` — nowhere near convergence, and no explicit length plan (`<steps>`) before `<motion>`.
    4. **Non-contrastive Stage-2 reward:** Rewarding raw `wrist_dtw` + `has_close` + `dur_score` rewarded safe chest-height signing (`pairwise_wrist_l2: 0.771 → 0.400`) instead of prompt-specific trajectories.
  - **Architecture Decision on Custom Loss:** Do **NOT** write a custom Stage-1 SFT loss (continuous L1/L2 makes mean-pose blur worse, and keeping Halo core untouched keeps `ft-mistral` clean). Put custom domain math into **Stage-1 token geometry + isolated/bi-directional data** and **Stage-2 contrastive GRPO reward**.

---

## 3. Next Steps — Pick Up Tomorrow (Dec 5 → Cutoff Dec 10, 11:59 PM CET)

### Priority 1: Stage-1 v2 Trajectory-Grounding Fix (Zero Halo Core Edits, ~2.5–3h Modal)
1. **Acquire & extract isolated single-sign ASL dataset (WLASL and/or ASL-Citizen):**
   - Check fastest clean HF/public mirror for **WLASL** (~12k–21k clips / 2,000 glosses) or **ASL-Citizen** (~83k clips / 2,731 glosses).
   - Extract with our existing Modal `10× L4` RTMPose WholeBody pipeline (`asl_puppet/modal/extract_modal.py`), verify zero overlap with How2Sign `val_v2`/`test_v2`, and upload to private `iamaakar/asl`.
2. **Fix FSQ serialization to be axis-aligned (eliminate base-52 scrambling):**
   - Update `asl_puppet/tokenizer/fsq_tokenizer.py` from `(8, 8, 8)` + base-52 to **`(8, 7, 7)`** (`392` codes — still exact 2 Tekken tokens/part, zero vocab resize): `digit = d0 ∈ 0..7`, `letter = d1*7 + d2 ∈ a..W` (49 letters) — or explicit quantized `(x, y)` spatial bins for `larm`/`rarm` + `(8, 7, 7)` for hands/face.
   - Retrain FSQ v6 on cached `30.5k` How2Sign `train_v2` + isolated signs (~15 min on Modal L4) and verify all **13/13 frozen Gate-0/Gate-1 numeric gates** pass on `val_v2` & `test_v2`.
3. **Build Stage-1 v2 SFT Dataset (`iamaakar/asl-puppet-sft-v2`):**
   - Mix: **isolated signs** (`<gloss> WORD </gloss> → <steps> N </steps> → <motion>`) + **How2Sign paragraphs** (with `<steps> N </steps>` length plan) + **~25% bi-directional reverse rows (`<motion> → <gloss> + English`)** to force discriminative sign-to-motion representations + **20% UltraChat replay** (Competition Step 4).
   - Strict normalized-English dedup against `val_v2` & `test_v2` (Competition Step 3).
4. **Train Stage-1 v2 SFT to actual convergence (stock Halo `sft` on `2× H200`):**
   - Update SFT config to **5–6 epochs**, `lr = 2.5e-5` (cosine decay), monitor `eval_loss` until it flattens.
   - **Immediate Gate Check before touching GRPO:** Run `eval_asl_model.py` + our **`30×30` raw / centered / velocity permutation audit** on unseen `test_v2` (and isolated-sign held-out test!) — require centered/velocity `R@1`, `Top-5`, and `matched < random` to jump decisively above chance!

### Priority 2: Contrastive Stage-2 Halo Offline GRPO (v2)
5. **Upgrade `score_grpo_completion` in `stage2_grpo_modal.py` to Contrastive Trajectory Specificity:**
   - Replace raw-only wrist DTW with **contrastive margin** (`median_unmatched_dtw - matched_dtw` in clip-centered coordinates) + **velocity correlation margin** + **isolated-sign / reverse-gloss consistency** + **physical NMM amplitude** (`brow`/`headshake` to clear the last 10.3% White Circle NMM flag) + clean `</motion>` stop + live **White Circle 5-policy checklist**.
   - Run untouched `halo launch grpo/offline`, then re-run `30×30` permutation audit + human visual inspection in the 60 FPS D3 viewer to verify Stage-2 improves **both** formatting/NMM **and** real trajectory specificity.

### Priority 3: Competition Verification, Demo & Submission (Dec 7–9, WELL before Dec 10 11:59 PM CET)
6. **Reproducible 3-Seed Eval + Competition Step 4 General Capability Check:**
   - Add lightweight deterministic general-capability check (Base vs. final GRPO) to `eval_asl_model.py`.
   - Run final single-command `finetune.eval_command` inside the clean stock Halo image (no tokens, no extra `pip install`) across **3 seeds (`42, 43, 44`)** with paired bootstrap p-values.
7. **Public HF Space (Writeup + Live 60 FPS D3 ASL Puppet Viewer, no sign-in required):**
   - Full technical writeup: Base → SFT v1 → GRPO v1 (honest permutation-audit diagnosis!) → Stage-1 v2 → Contrastive GRPO v2, reproduction commands, credits, `Team lead: @aakar-mutha`, and `"Platforms used"` covering **Modal**, **Nebius Token Factory**, and **White Circle**.
8. **Final Cleanup & Public Release (ONLY upon explicit user sign-off before cutoff):**
   - Prune obsolete `asl_puppet/kaggle/` and internal `PROGRESS.md` from `work` if desired; keep Halo core untouched.
   - Fill `competition/submission.yaml` (`final_review: true`, `partner_tracks: ["modal", "nebius", "white-circle"]`) & matching 1-page `competition/SUBMISSION.md`; add White Circle Halo Competition notice to HF model/dataset cards.
   - Secret-scan (`trufflehog`) + optionally pack `trajectories.tar.gz`; flip HF repos public; user supplies X post URL (`finetune.post`); `git push public work` before Dec 10, 11:59 PM CET.
