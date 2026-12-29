# Transferring Natural Video Priors to 3D CT Understanding

Official repository for **Transferring Natural Video Priors to 3D CT Understanding**, accepted by **AAAI 2027**.

We study whether sequence-sensitive priors learned from natural video pretraining can transfer to vision-only 3D CT understanding without medical-domain pretraining or clinical text. Under a **Volume-as-Video** formulation, we interface frozen video-pretrained encoders with volumetric CT scans as ordered slice sequences, and introduce **Segment-Coherent Contextual LoRA (SCC-LoRA)**, which pairs a shared low-rank adaptation branch with a lightweight axial-contextual branch conditioned on coarse slice-order context and an attentive volume readout.

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#pretrained-backbone--checkpoints">Weights</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="assets/IntroductionFigure.png"><img src="assets/IntroductionFigure.png" alt="Ordered continuity and structural context in natural videos and CT scans" width="85%"></a>
</p>

<p align="center"><em>(a) Structured video priors, including ordered continuity and structural context, offer a transferable basis for modeling across ordered CT slices. (b) SCC-LoRA efficiently adapts a frozen video-pretrained backbone with segment context for vision-only 3D CT understanding.</em></p>

---

## Overview

<p align="center">
  <a href="assets/Architecture.png"><img src="assets/Architecture.png" alt="Overview of the Volume-as-Video formulation and SCC-LoRA framework" width="100%"></a>
</p>

<p align="center"><em>Overview of the proposed framework. (a) Under the Volume-as-Video formulation, a 3D CT scan is constructed as an ordered sequence of axial clips and encoded by a frozen video-pretrained backbone. (b) SCC-LoRA augments a shared low-rank branch with a lightweight axial-contextual branch conditioned on mean-pooled segment context. (c) An attentive pooler aggregates adapted tokens using a learnable query. (d) A linear classifier produces multi-label abnormality predictions.</em></p>

- **Volume-as-Video Formulation**: Represents each 3D CT scan as an ordered axial sequence (8 segments × 16 frames at 224 × 224 resolution) directly compatible with frozen video-pretrained backbones.
- **Segment-Coherent Contextual LoRA (SCC-LoRA)**: Combines a shared low-rank branch for common CT-domain adaptation with an axial-contextual branch that broadcasts segment-level mean-pooled context updates. The original `requires_grad` count is 23.63M, including the readout head and its retained output projection.
- **Results**: With a frozen V-JEPA ViT-H/16 backbone, SCC-LoRA achieves a macro AUROC of **84.2%** on CT-RATE (internal) and **76.2%** on Rad-ChestCT (external).

---

## Getting Started

### Environment Setup

Create a Python 3.11 environment and install the project dependencies. Run all commands from the repository root.

```bash
conda create -n scc-lora python=3.11 -y
conda activate scc-lora
python -m pip install -r requirements.txt
```

### Datasets

- [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) for training, validation, and internal testing (18 abnormality labels).
- [Rad-ChestCT](https://zenodo.org/records/6406114) for external evaluation (17 overlapping labels; `Mosaic attenuation pattern` is automatically excluded during external evaluation).

Prepare one CSV per split with a scan path or ID in the first column and binary labels in the remaining columns. Use CT-RATE label names for both datasets (see Table S9 for the Rad-ChestCT mapping). The script reads CT-RATE NIfTI files and Rad-ChestCT NumPy archives containing a `ct` array.

Install FFmpeg with `libx264` and run the following commands with your input paths:

```bash
python -m pip install nibabel scipy

for split in train val test; do
  python -m src.datasets.preprocess --dataset ct-rate --csv "ct_rate_${split}.csv" \
    --input-root /path/to/ct-rate --output-dir "data/ct-rate/${split}"
done

python -m src.datasets.preprocess --dataset rad-chest --csv rad_chest_labels.csv \
  --input-root /path/to/rad-chest --output-dir data/rad-chest/test
```

The [preprocessing script](src/datasets/preprocess.py) resamples each scan and stacks three consecutive axial slices as the RGB channels of each frame. By default, it mirrors only Rad-ChestCT scans horizontally. For Rad-ChestCT NPZ files, use `--rad-source-spacing X Y Z` to override the default input spacing.

The commands above write a `dataset.csv` and a `videos/` directory for each split. The paths match [configs/scc_lora.yaml](configs/scc_lora.yaml). If you store the data elsewhere, set these paths once:

| Split | Config key | Default CSV |
| --- | --- | --- |
| CT-RATE training | `data.train_csv` | `data/ct-rate/train/dataset.csv` |
| CT-RATE validation | `data.val_csv` | `data/ct-rate/val/dataset.csv` |
| CT-RATE internal test | `data.internal_csv` | `data/ct-rate/test/dataset.csv` |
| Rad-ChestCT external test | `data.external_csv` | `data/rad-chest/test/dataset.csv` |

### Pretrained Backbone & Checkpoints

- **Backbone:** Training and evaluation both require the pretrained [V-JEPA ViT-H/16](https://github.com/facebookresearch/jepa) weights. Save them as `weights/vith16.pth.tar` or set `backbone.checkpoint` to their location.
- **SCC-LoRA:** Download [SCC-LoRA.pth from Google Drive](https://drive.google.com/file/d/1ZwsHmI1uHvZZDxHQjBeQoQZxLO4LJ7YP/view?usp=drive_link) and save it as `weights/SCC-LoRA.pth`. This checkpoint contains the adapters and classification head trained on CT-RATE.

With both files in place, you can skip training and go straight to [Evaluation](#evaluation).

### Training

After each epoch, `train.py` evaluates the CT-RATE validation split (`data.val_csv`) and saves the checkpoint with the highest validation macro AUROC to `runs/train/best.pth`.

#### Single GPU

Set `CUDA_VISIBLE_DEVICES` to the GPU you want to use:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/scc_lora.yaml
```

#### Multiple GPUs

Set `CUDA_VISIBLE_DEVICES` and `--nproc-per-node` to the selected GPUs (the example uses GPUs 0 and 2). Note that `data.batch_size` is per GPU.

```bash
CUDA_VISIBLE_DEVICES=0,2 torchrun --standalone --nproc-per-node=2 \
  train.py --config configs/scc_lora.yaml
```

### Evaluation

The commands below evaluate the released checkpoint on CT-RATE (`internal`) and Rad-ChestCT (`external`). To evaluate your own model, use `--checkpoint runs/train/best.pth` with the same configuration.

```bash
python eval.py --config configs/scc_lora.yaml \
  --checkpoint weights/SCC-LoRA.pth --split internal

python eval.py --config configs/scc_lora.yaml \
  --checkpoint weights/SCC-LoRA.pth --split external
```

Each evaluation optimizes per-class F1 thresholds for the selected split and writes `metrics.json` under `runs/eval-internal/` or `runs/eval-external/`.

---

## Citation

```bibtex
@inproceedings{wang2027transferring,
  author = {Binglu Wang and Yuzhang Zhao and Guangyu Guo and Ling Zhang},
  title = {Transferring Natural Video Priors to 3D CT Understanding},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
