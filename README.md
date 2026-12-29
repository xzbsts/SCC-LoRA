# Transferring Natural Video Priors to 3D CT Understanding

Official implementation of **SCC-LoRA** (AAAI 2027).

**Segment-Coherent Contextual LoRA (SCC-LoRA)** adapts a frozen encoder pretrained on natural videos to identify abnormalities in chest CT scans. By treating each scan as an ordered sequence of axial slices, we can use the encoder for 3D CT classification without medical pretraining or clinical text.

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#model-weights">Weights</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="assets/IntroductionFigure.png"><img src="assets/IntroductionFigure.png" alt="Ordered continuity and structural context in natural videos and CT scans" width="45%"></a>
</p>

<p align="center"><em>(a) Objects persist across video frames, much as anatomical structures extend across neighboring CT slices. (b) SCC-LoRA uses the context within each group of slices to adapt a frozen video encoder.</em></p>

---

## Overview

<p align="center">
  <a href="assets/Architecture.png"><img src="assets/Architecture.png" alt="Overview of the Volume-as-Video formulation and SCC-LoRA framework" width="100%"></a>
</p>

<p align="center"><em>The encoder processes each clip independently. A learned query pools tokens from all clips into a single scan representation, and a linear classifier assigns a score to each finding.</em></p>

- **Volume-as-Video:** We sample eight clips in axial order, each with 16 frames at 224 × 224 resolution.
- **SCC-LoRA:** A shared LoRA branch adapts individual tokens. A second branch computes an update from the mean token representation of each clip and adds it to every token in that clip.
- **Results:** With a frozen V-JEPA ViT-H/16 backbone, SCC-LoRA achieves a macro AUROC of **84.2%** on CT-RATE (internal) and **76.2%** on Rad-ChestCT (external).

The adapters and classification head have **23.63M** parameters marked as trainable. This count includes an unused output projection kept for checkpoint compatibility.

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

- [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE): NIfTI volumes for training, validation, and internal testing across 18 findings.
- [Rad-ChestCT](https://zenodo.org/records/6406114): NPZ files containing a `ct` array for external testing across 17 shared findings.

Prepare one CSV per split, with the scan path or ID in the first column and one binary column per finding. For Rad-ChestCT, map the labels to CT-RATE names using Table S9 in the supplement. External evaluation automatically excludes `Mosaic attenuation pattern`.

For both datasets, the [preprocessing script](src/datasets/preprocess.py) resamples each scan and uses three consecutive axial slices as the RGB channels of each video frame. Install FFmpeg with `libx264` and replace the example input paths below with your own.

```bash
python -m pip install nibabel scipy

for split in train val test; do
  python -m src.datasets.preprocess --dataset ct-rate --csv "ct_rate_${split}.csv" \
    --input-root /path/to/ct-rate --output-dir "data/ct-rate/${split}"
done

python -m src.datasets.preprocess --dataset rad-chest --csv rad_chest_labels.csv \
  --input-root /path/to/rad-chest --output-dir data/rad-chest/test
```

Each split gets its own `videos/` directory and `dataset.csv`. If you use different output directories, update the corresponding paths in [configs/scc_lora.yaml](configs/scc_lora.yaml).

| Split | Config key | Default CSV |
| --- | --- | --- |
| CT-RATE training | `data.train_csv` | `data/ct-rate/train/dataset.csv` |
| CT-RATE validation | `data.val_csv` | `data/ct-rate/val/dataset.csv` |
| CT-RATE internal test | `data.internal_csv` | `data/ct-rate/test/dataset.csv` |
| Rad-ChestCT external test | `data.external_csv` | `data/rad-chest/test/dataset.csv` |

### Model Weights

Download the SCC-LoRA checkpoint from [Google Drive](https://drive.google.com/file/d/1ZwsHmI1uHvZZDxHQjBeQoQZxLO4LJ7YP/view?usp=drive_link).

Save it as `weights/SCC-LoRA.pth`. It contains the adapters and classification head trained on CT-RATE.

Training and evaluation both require the pretrained [V-JEPA](https://github.com/facebookresearch/jepa) ViT-H/16 backbone. Save its weights as `weights/vith16.pth.tar` or set `backbone.checkpoint` to their location.

With both files in place, you can skip training and go straight to [Evaluation](#evaluation).

### Training

After each epoch, `train.py` evaluates the model on the CT-RATE validation set (`data.val_csv`). It saves the checkpoint with the highest validation macro AUROC to `runs/train/best.pth`.

#### Single GPU

Set `CUDA_VISIBLE_DEVICES` to the GPU you want to use:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/scc_lora.yaml
```

#### Multiple GPUs

List the GPU IDs in `CUDA_VISIBLE_DEVICES` and set `--nproc-per-node` to the number of GPUs. The example below uses GPUs 0 and 2. The batch size (`data.batch_size`) is per GPU.

```bash
CUDA_VISIBLE_DEVICES=0,2 torchrun --standalone --nproc-per-node=2 \
  train.py --config configs/scc_lora.yaml
```

### Evaluation

Use `--split internal` for the CT-RATE test set and `--split external` for Rad-ChestCT. The examples use the released checkpoint. To evaluate your own model, replace `weights/SCC-LoRA.pth` with `runs/train/best.pth`.

```bash
python eval.py --config configs/scc_lora.yaml \
  --checkpoint weights/SCC-LoRA.pth --split internal

python eval.py --config configs/scc_lora.yaml \
  --checkpoint weights/SCC-LoRA.pth --split external
```

The script uses labels from the selected split to choose a threshold for each finding based on F1. It saves `metrics.json` in `runs/eval-internal/` or `runs/eval-external/`.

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
