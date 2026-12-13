---
license: cc-by-nc-4.0
task_categories:
  - translation
  - other
language:
  - en
  - ase
tags:
  - asl
  - sign-language
  - pose
  - fsq
  - how2sign
pretty_name: ASL Puppet Derived Canonical Poses & Tokenizer Artifacts
---

# ASL Puppet — Derived Canonical WholeBody Poses & FSQ Tokenizer Artifacts

> **Competition Notice:** This dataset and its derived evaluation artifacts were prepared for the **White Circle Halo Post-Training Competition** (`ft-mistral` and `ft-hf` tracks).

Derived 2D canonical upper-body + 21-point hands + 68-point face pose features and FSQ motion tokenizer checkpoints for the Halo competition submission (**English → Silver ASL Gloss + NMM → Frozen Rectified-Flow ASL Puppet**).

## License & Attribution

- **Derived How2Sign Poses & Translations:** Published under **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** for **non-commercial research and educational use only**, inheriting the license of the source How2Sign dataset.
  > Amanda Duarte, Shruti Palaskar, Lucas Ventura, Deepti Ghadiyaram, Kenneth DeHaan, Florian Metze, Jordi Torres, and Xavier Giro-i-Nieto. *"How2Sign: A Large-scale Multimodal Dataset for Continuous American Sign Language."* CVPR 2021. https://how2sign.github.io/
- **No Raw Video Redistribution:** Only derived 123-point shoulder-normalized skeleton keypoints (`xy_f16`), facial NMM scalar series, and discrete FSQ motion codes are stored here; raw source videos are not redistributed.
- **ASL Citizen Attribution & License Note:** Isolated-sign evaluation splits and recognizer checkpoints derive from ASL Citizen (Microsoft Research). No raw ASL Citizen videos are redistributed; please ensure compliance with the Microsoft Research License Terms for ASL Citizen before redistributing any derived pose splits.
- **Silver Gloss/NMM Annotations (`generated_with`):** Generated from English text via Nebius Token Factory (`Qwen/Qwen3-30B-A3B-Instruct-2507`) reconciled with measured facial kinematics. These are text-side silver linguistic scaffolds, not ground-truth annotations of the interpreter's signing.

## Repository Contents

- `how2sign/val_v2/` — Canonical 123-point DWPose Parquet shards extracted from How2Sign `val` (1,735 clips, 15 FPS).
- `tokenizer/fsq_ceiling_b/` — Run 1 baseline (4-part FSQ, no part normalization; face collapsed).
- `tokenizer/fsq_ceiling_b_v2/` — Run 2 (4-part FSQ, global per-channel norm; fixed face, regressed wrists — archived for writeup ablation).
- `tokenizer/fsq_ceiling_b_v3/` — Run 3 (6-part FSQ: `torso`, `larm`, `rarm`, `lhand`, `rhand`, `face`, uniform non-face scale, 55 Tekken tok/s, verified against static/interp baselines).
