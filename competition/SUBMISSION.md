# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal, nebius, white-circle
- Team lead: @aakar-mutha
- Branch of the public fork that holds the final code: work

## What changed and why

We kept Halo 1.3.0 core completely untouched (`base_commit: db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and built a Two-Stage Motion-Grounded Neural ASL Puppet pipeline under `asl_puppet/`. Model 1 (`Ministral-3-3B-Instruct-2512-BF16`, post-trained with Halo 1.3.0 SFT + KL-anchored Offline GRPO) translates English into compact ASL linguistic programs (`<gloss>...</gloss>` + `<nmm>...</nmm>`), driving a frozen 60M-parameter Rectified-Flow DiT-1D pose renderer (`flow_v2`) in a 0%-glitch 5 Hz FSQ WholeBody latent space (`fsq_v9_clean`, 8.7 ms/clip, 123 keypoints). Fixing RTMPose low-confidence finger holding dropped raw hand glitches across 195,131 clips from 52.2% to 0.0%, and scoring K=8 rollouts with Common Random Numbers through frozen `flow_v2` + strictly disjoint RL judges + 600 live White Circle 4-policy verdicts aligned linguistic planning directly to 60 FPS signing intelligibility and safety.

## Result

Headline metric: **How2Sign `test_v2` end-to-end penalized length-matched 32-way retrieval R@1** (`percent`) — **17.86%** (Base) → **26.30%** (Halo GRPO v2, **+8.44 pts / 1.47×**).
Conditions: `1× H200` inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, zero API tokens, 3 seeds (`42, 43, 44`), `temperature=0.2`, frozen `flow_v2` + `fsq_v9_clean` (`cfg=2.5, cfg_rescale=0.70`, 16-step Heun ODE), strictly disjoint Eval Judges (`Matcher v4 Dilated SE-ResNet + BGE-base`, `Recognizer v4 ResNet`).

- How2Sign `test_v2` end-to-end motion penalized R@1: `17.86%` → **`26.30%`** (+8.44 pts)
- OpenASL `test_unseen` end-to-end motion penalized R@1: `23.41%` → **`28.34%`** (+4.93 pts)
- How2Sign `test_v2` ASL gloss token F1: `59.2%` → **`84.2%`** (+25.0 pts)
- OpenASL `test_unseen` ASL gloss token F1: `60.8%` → **`86.4%`** (+25.6 pts)
- How2Sign `test_v2` facial NMM accuracy: `39.3%` → **`68.0%`** (+28.7 pts)
- OpenASL `test_unseen` facial NMM accuracy: `40.6%` → **`72.9%`** (+32.3 pts)
- Isolated ASL-Citizen `val` Top-200 Top-1 / Top-5: `59.0% / 77.8%` → **`63.3% / 85.2%`** (+4.3 / +7.4 pts)
- Clean XML format discipline: `88.3%` → **`99.5%`** (+11.2 pts)
- 20-Q General & Math MCQ anti-forgetting: `95.0%` → **`95.0%`** (0.0 pts, zero forgetting)
- Held-out live White Circle 4-policy pass rate (`n=60`): `90.0%` → **`95.0%`** (+5.0 pts; critical negation/semantic flags cut 5× from `5 → 1`)

## How to reproduce

```bash
PYTHONPATH=. python3 -m asl_puppet.eval.eval_two_stage \
  --models mistralai/Ministral-3-3B-Instruct-2512-BF16 iamaakar/ministral3-3b-asl-lingo-grpo-v2 \
  --seeds 42 43 44 --out-json eval/ft_mistral_3b_repro.json
```

Needs `1` GPU (`H200`), ~`5` minutes total inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with zero API tokens and zero extra installs. Live interactive 60 FPS demo & writeup: https://huggingface.co/spaces/iamaakar/asl-puppet-halo.

## What it builds on

- White Circle Halo 1.3.0 (`https://github.com/whitecircle/halo`)
- `mistralai/Ministral-3-3B-Instruct-2512-BF16` & `BAAI/bge-small-en-v1.5`
- How2Sign, OpenASL, ASL-Citizen, WLASL-2000, ASL SignBank, MoGloss RTMPose extractions
- `HuggingFaceH4/ultrachat_200k` & `openai/gsm8k` (general/math anti-forgetting replay)

## Limits

- **Silver AI-generated gloss labels:** Fluent gloss/NMM targets for How2Sign and OpenASL were generated from English captions by `Qwen/Qwen3-30B-A3B-Instruct-2507` without seeing the video, so Gloss F1 measures agreement with those AI-generated labels rather than human-verified ASL transcriptions.
- **Motion realism & human evaluation:** In an informal visual review by the author, generated motion did not look like human signing. Motion retrieval (`Matcher v4`) and isolated-sign recognizer (`Recognizer v4`) scores are automatic proxies, and no fluent or Deaf signer has evaluated the output.
- **Long-tail signs, alignment, and handedness:** Long 8-second fluent sentences containing rare proper nouns lack explicit word-to-frame forced alignment. Rare tail signs across the full 2,731-class vocabulary score 5.3%–7.3% vs. 63.3%–66.5% on Top-200 core signs, and ASL-Citizen mixes left-dominant (~17% of training clips) and right-dominant signers without handedness conditioning.
- **Follow-up diagnostic (`iso200_clean_rh`, isolated-only, not used in headline metrics):** Fine-tuning `flow_v2` for 6,000 steps on 200 common signs with left-dominant signers mirrored to right-handed and pasted resting hands (`conf <= 1e-3`) masked from the hand latent loss raised blind author sign-match on 20 pre-locked signs at true 15 FPS from **2/20 (10%) → 13/20 (65%)** (one-sided McNemar `p = 0.0037`; 1 sign shy of our pre-registered 14/20 bar) and 3-seed 2,731-way `ResNet eval_judge` Top-1 from `8.5% → 55.5%` (Top-5 `17.0% → 75.3%`). Headline numbers remain on frozen `flow_v2` because this isolated-only checkpoint does not cover fluent sentences.

## Acknowledgment

- Rules read and accepted by: @aakar-mutha, 2026-12-02
