# Gate 0 on Kaggle (`T4 × 2`) — Raw Video → Canonical DWPose Extraction

Run this inside a **Kaggle Notebook** with **Accelerator: GPU T4 × 2** and **Internet: On** to complete Gate 0 (Ceiling Test A) in ~5–10 minutes without overflowing Kaggle's ~73 GB `/kaggle/tmp` disk limit.

## 1. Install lightweight GPU dependencies (~30s, zero C++ compilation)

```bash
pip install -q rtmlib onnxruntime-gpu opencv-python-headless pyarrow huggingface_hub gdown
```

## 2. Clone your private repo (use a Kaggle Secret for `GITHUB_PAT` and `HF_TOKEN`)

```python
import os
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
gh_token = secrets.get_secret("GITHUB_PAT")  # fine-grained PAT with read-only access to halo-private

!git clone --depth 1 -b work https://{gh_token}@github.com/aakar-mutha/halo-private.git /kaggle/working/halo-private
%cd /kaggle/working/halo-private
```

## 3. Download How2Sign `val` clips (~2 GB) + realigned CSV into `/kaggle/tmp`

Download the official **Green Screen RGB Frontal Validation Clips** (`val_rgb_front_clips.zip`) and **`how2sign_realigned_val.csv`** from [how2sign.github.io](https://how2sign.github.io/#download) (via `gdown` or your Kaggle Dataset attachment) into `/kaggle/tmp/how2sign/`:

```bash
mkdir -p /kaggle/tmp/how2sign
# Example with gdown (replace IDs from how2sign.github.io/#download if needed):
# gdown --id <VAL_CLIPS_ZIP_ID> -O /kaggle/tmp/how2sign/val_rgb_front_clips.zip
# gdown --id <VAL_REALIGNED_CSV_ID> -O /kaggle/tmp/how2sign/how2sign_realigned_val.csv
```

> **For full `train_rgb_front_clips.zip` (~31 GB) or `ASL_Citizen.zip` (~42.8 GB):**
> Do **not** unzip the archive! Pass `--zip-path` directly—`extract_poses.py` streams one clip at a time into a temporary file, extracts DWPose keypoints, and deletes the temp file immediately.

## 4. Run Gate-0 Extraction Across Both T4 GPUs

### A. Quick Ceiling Test A (100 clips — takes ~2 minutes)
```bash
PYTHONPATH=. python asl_puppet/data/extract_poses.py \
  --zip-path /kaggle/tmp/how2sign/val_rgb_front_clips.zip \
  --csv-path /kaggle/tmp/how2sign/how2sign_realigned_val.csv \
  --dataset how2sign \
  --split val \
  --output-dir /kaggle/working/poses_how2sign_val_gate0 \
  --target-fps 15 \
  --max-clips 100 \
  --gpus 0,1 \
  --export-viewer-json /kaggle/working/gate0_how2sign_val_50.json \
  --max-viewer-clips 50
```

### B. Dedicated Questions & Negation Slice (for facial NMM inspection)
```bash
PYTHONPATH=. python asl_puppet/data/extract_poses.py \
  --zip-path /kaggle/tmp/how2sign/val_rgb_front_clips.zip \
  --csv-path /kaggle/tmp/how2sign/how2sign_realigned_val.csv \
  --dataset how2sign \
  --split val_nmm \
  --filter-nmm-slice \
  --output-dir /kaggle/working/poses_how2sign_val_nmm \
  --target-fps 15 \
  --max-clips 100 \
  --gpus 0,1 \
  --export-viewer-json /kaggle/working/gate0_nmm_50.json \
  --max-viewer-clips 50
```

### C. ASL Citizen Single-Sign Anchor (for independent handshape recognizer)
```bash
PYTHONPATH=. python asl_puppet/data/extract_poses.py \
  --zip-path /kaggle/tmp/asl_citizen/ASL_Citizen.zip \
  --csv-path /kaggle/tmp/asl_citizen/splits/val.csv \
  --dataset asl_citizen \
  --split val \
  --output-dir /kaggle/working/poses_asl_citizen_val \
  --target-fps 15 \
  --max-clips 500 \
  --gpus 0,1 \
  --export-viewer-json /kaggle/working/gate0_asl_citizen_50.json \
  --max-viewer-clips 50
```

## 5. Upload Compact Parquet Shards to Your Private HuggingFace Dataset

```python
from huggingface_hub import HfApi

api = HfApi()
repo_id = "YOUR_HF_USERNAME/asl-puppet-poses-private"
api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(
    folder_path="/kaggle/working/poses_how2sign_val_gate0",
    path_in_repo="how2sign/val_gate0",
    repo_id=repo_id,
    repo_type="dataset",
)
```

## 6. Run Ceiling Test A Locally
Download `gate0_how2sign_val_50.json` (and `gate0_nmm_50.json`) from Kaggle Output, open `asl_puppet/viewer/index.html` in your browser, drag-and-drop the JSON, and inspect:
1. Are handshapes crisp or flickering? Check `L-hand valid` / `R-hand valid` stats.
2. Does palm-facing shading (amber = palm, blue = back) match the actual video?
3. On `yn-q`, `wh-q`, and `neg` clips, do the **Brow Raise**, **Brow Furrow**, and **Head Yaw** sparklines visibly fire at the right moments?
