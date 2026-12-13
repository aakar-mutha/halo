# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal, nebius, white-circle
- Team lead: @aakar-mutha
- Branch of the public fork that holds the final code: submit-hf

## What changed and why

We kept Halo 1.3.0 core completely untouched (`base_commit: db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and post-trained `Qwen/Qwen3-4B-Instruct-2507` as Model 1 in our Two-Stage Motion-Grounded Neural ASL Puppet pipeline (`English -> <gloss> + <nmm>` driving frozen 60M Rectified-Flow renderer `flow_v2` in 0%-glitch `fsq_v9_clean` latent space, 8.7 ms/clip). Untouched Halo 1.3.0 SFT + KL-anchored Offline GRPO (scored via Common Random Numbers through frozen `flow_v2` + strictly disjoint RL judges + 600 live White Circle 4-policy verdicts) substantially improves authentic ASL linguistic fidelity, facial NMM accuracy, isolated sign recognition, and live White Circle compliance while achieving 100.0% General MCQ across all 3 seeds.

## Result

Headline metric: **How2Sign `test_v2` ASL gloss token F1** (`percent`) — **73.2%** (Base) → **84.7%** (Halo GRPO v2, **+11.5 pts**).
Conditions: `1× H200` inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, zero API tokens, 3 seeds (`42, 43, 44`), `temperature=0.2`, frozen `flow_v2` + `fsq_v9_clean` (`cfg=2.5, cfg_rescale=0.70`, 16-step Heun ODE), strictly disjoint Eval Judges.

- How2Sign `test_v2` ASL gloss token F1: `73.2%` → **`84.7%`** (+11.5 pts)
- OpenASL `test_unseen` ASL gloss token F1: `74.6%` → **`88.2%`** (+13.6 pts)
- How2Sign `test_v2` facial NMM accuracy: `50.0%` → **`74.2%`** (+24.2 pts)
- OpenASL `test_unseen` facial NMM accuracy: `63.3%` → **`80.0%`** (+16.7 pts)
- Isolated ASL-Citizen `val` Top-200 Top-1 / Top-5: `59.7% / 79.0%` → **`63.3% / 85.0%`** (+3.6 / +6.0 pts)
- How2Sign `test_v2` end-to-end motion penalized R@1: `27.81%` → `24.74%` (−3.07 pts; within ~1 std on 128 clips)
- OpenASL `test_unseen` end-to-end motion penalized R@1: `28.12%` → `27.87%` (−0.25 pts; +2.61 pts over SFT)
- Clean XML format discipline: `99.0%` → **`99.7%`** (+0.7 pts)
- 20-Q General & Math MCQ anti-forgetting: `95.0%` → **`100.0%`** (+5.0 pts, 20/20 on all 3 seeds)
- Held-out live White Circle 4-policy pass rate (`n=60`): `93.3%` → **`96.7%`** (+3.4 pts)

## How to reproduce

```bash
PYTHONPATH=. python3 -m asl_puppet.eval.eval_two_stage \
  --models Qwen/Qwen3-4B-Instruct-2507 iamaakar/qwen3-4b-asl-lingo-grpo-v2 \
  --seeds 42 43 44 --out-json eval/ft_hf_qwen3_4b_repro.json
```

Needs `1` GPU (`H200`), ~`5` minutes total inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with zero API tokens and zero extra installs. Live interactive 60 FPS demo & writeup: https://huggingface.co/spaces/iamaakar/asl-puppet-halo.

## What it builds on

- White Circle Halo 1.3.0 (`https://github.com/whitecircle/halo`)
- `Qwen/Qwen3-4B-Instruct-2507` & `BAAI/bge-small-en-v1.5`
- How2Sign, OpenASL, ASL-Citizen, WLASL-2000, ASL SignBank, MoGloss RTMPose extractions
- `HuggingFaceH4/ultrachat_200k` & `openai/gsm8k`

## Limits

- **Silver AI-generated gloss labels:** Fluent gloss/NMM targets for How2Sign and OpenASL were generated from English captions by `Qwen/Qwen3-30B-A3B-Instruct-2507` without seeing the video, so Gloss F1 measures agreement with those AI-generated labels rather than human-verified ASL transcriptions.
- **Motion realism & human evaluation:** In an informal visual review by the author, generated motion did not look like human signing. Motion retrieval (`Matcher v4`) and isolated-sign recognizer (`Recognizer v4`) scores are automatic proxies, and no fluent or Deaf signer has evaluated the output.
- **Qwen3-4B fluent retrieval headroom & alignment:** Base `Qwen3-4B-Instruct-2507` already scores 27.81% H2S / 28.12% OpenASL on end-to-end motion retrieval, so post-training gains appear primarily in ASL linguistic fidelity (+11.5/+13.6 Gloss F1, +24.2/+16.7 NMM), isolated Top-200 (+3.6/+6.0 T5), live White Circle pass rate (+3.4 pts), and 100.0% MCQ retention rather than fluent retrieval R@1. Long 8-second fluent sentences with rare proper nouns lack word-to-frame forced alignment, and ASL-Citizen mixes left-dominant (~17%) and right-dominant signers without handedness conditioning.
- **Follow-up diagnostic (`iso200_clean_rh`, isolated-only, not used in headline metrics):** Fine-tuning `flow_v2` for 6,000 steps on 200 common signs with left-dominant signers mirrored to right-handed and pasted resting hands (`conf <= 1e-3`) masked from the hand latent loss raised blind author sign-match on 20 pre-locked signs at true 15 FPS from **2/20 (10%) → 13/20 (65%)** (one-sided McNemar `p = 0.0037`; 1 sign shy of our pre-registered 14/20 bar) and 3-seed 2,731-way `ResNet eval_judge` Top-1 from `8.5% → 55.5%` (Top-5 `17.0% → 75.3%`). Headline numbers remain on frozen `flow_v2` because this isolated-only checkpoint does not cover fluent sentences.

## Acknowledgment

- Rules read and accepted by: @aakar-mutha, 2026-12-02
