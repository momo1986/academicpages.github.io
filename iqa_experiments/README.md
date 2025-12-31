# IQA / T2VQA experiments (SRCC/PLCC) with a CLIP-style backbone

This folder provides a **reproducible** Python template to train/test a simple MOS regressor on:

- **Image IQA**: AIGIQA-20K, AGIQA-3K (or any image MOS dataset)
- **Video IQA**: T2VQA-DB (or any video MOS dataset)

It reports:

- **SRCC**: Spearman rank correlation
- **PLCC**: Pearson linear correlation
- **Val Score / Test Score**: by default \((\mathrm{SRCC}+\mathrm{PLCC})/2\) (customizable)

> Note: This repository is a website repo. The experiments live under `iqa_experiments/` and do not affect the site build.

---

## 1) Environment

Create a Python environment (recommended) and install requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r iqa_experiments/requirements.txt
```

---

## 2) Dataset format (one CSV per dataset)

### 2.1 Image MOS dataset CSV

CSV columns:

- `path`: absolute or relative path to an image
- `mos`: float MOS / mean opinion score
- `split`: one of `train`, `val`, `test`

Example:

```csv
path,mos,split
data/aigiqa/images/000001.jpg,3.71,train
data/aigiqa/images/000002.jpg,2.40,val
data/aigiqa/images/000003.jpg,4.22,test
```

### 2.2 Video MOS dataset CSV

CSV columns:

- `path`: absolute or relative path to a video
- `mos`: float MOS
- `split`: one of `train`, `val`, `test`
- `prompt`: (optional) text prompt, kept for future use

Example:

```csv
path,mos,split,prompt
data/t2vqa/videos/000001.mp4,2.83,train,"a cat playing piano"
```

---

## 3) Backbone options

This template is designed to work with **any** backbone that exposes:

- `encode_image(pixel_values: torch.Tensor) -> torch.Tensor` producing shape `(B, D)`
- `preprocess_pil(pil_image) -> torch.Tensor` producing shape `(C, H, W)`

### 3.1 OpenCLIP (easy baseline)

OpenCLIP is supported out of the box as a baseline:

- `--backbone openclip --openclip-model ViT-B-32 --openclip-pretrained laion2b_s34b_b79k`

### 3.2 Mamba-CLIP (arXiv:2404.19394)

Different Mamba-CLIP repos expose different APIs. In this template, you implement one function:

- `iqa/backbones/mamba_clip_backbone.py::load_mamba_clip_backbone()`

If you are using `raytrun/mamba-clip`, start there and adapt its model forward to provide an `encode_image`.

---

## 4) Run: image IQA (AIGIQA-20K / AGIQA-3K)

```bash
python iqa_experiments/train_image_iqa.py \
  --csv data/aigiqa/aigiqa20k.csv \
  --device cuda \
  --epochs 20 \
  --batch-size 64 \
  --lr 1e-4 \
  --backbone openclip \
  --openclip-model ViT-B-32 \
  --openclip-pretrained laion2b_s34b_b79k \
  --outdir runs/aigiqa20k_openclip
```

Outputs:

- `runs/.../metrics.json` (val/test SRCC/PLCC + scores)
- `runs/.../predictions_val.csv`
- `runs/.../predictions_test.csv`
- `runs/.../best_head.pt`

---

## 5) Run: video IQA (T2VQA-DB)

This is a minimal baseline:

- uniformly sample `K` frames per video
- encode each frame with the image backbone
- average frame embeddings
- regress MOS

```bash
python iqa_experiments/train_video_iqa.py \
  --csv data/t2vqa/t2vqa_db.csv \
  --device cuda \
  --epochs 10 \
  --batch-size 4 \
  --lr 1e-4 \
  --num-frames 8 \
  --backbone openclip \
  --openclip-model ViT-B-32 \
  --openclip-pretrained laion2b_s34b_b79k \
  --outdir runs/t2vqa_openclip
```

---

## 6) Notes on “Val Score / Test Score”

By default we define:

\[
\mathrm{Score} = \frac{\mathrm{SRCC}+\mathrm{PLCC}}{2}.
\]

If your paper uses a different score definition, update:

- `iqa/metrics.py::default_score()`

