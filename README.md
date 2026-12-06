# Transferring Natural Video Priors to 3D CT Understanding

Official repository for **Transferring Natural Video Priors to 3D CT Understanding**, accepted by **AAAI 2027**.

We study whether sequence-sensitive priors learned from natural video pretraining can transfer to vision-only 3D CT understanding without medical-domain pretraining or clinical text. Under a **Volume-as-Video** formulation, we interface frozen video-pretrained encoders with volumetric CT scans as ordered slice sequences, and introduce **Segment-Coherent Contextual LoRA (SCC-LoRA)**, which pairs a shared low-rank adaptation branch with a lightweight axial-contextual branch conditioned on coarse slice-order context and an attentive volume readout. This repository provides:

- Training and multi-GPU evaluation code for **SCC-LoRA** built on a frozen V-JEPA ViT-H/16 backbone.
- Configuration and evaluation pipeline for **CT-RATE** (internal) and **Rad-ChestCT** (external).
- Pretrained SCC-LoRA checkpoints and CT-to-video preprocessing scripts (*coming soon*).

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#main-results">Main Results</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/IntroductionFigure.png" alt="Structured natural video priors and Segment-Contextual Efficient Adaptation for 3D CT understanding" width="75%">
</p>

<p align="center"><em>(a) Structured video priors, including ordered continuity and structural context, offer a transferable basis for modeling across ordered CT slices. (b) SCC-LoRA efficiently adapts a frozen video-pretrained backbone with segment context for vision-only 3D CT understanding.</em></p>

## News and Todo List

- [x] Our paper **Transferring Natural Video Priors to 3D CT Understanding** was accepted by **AAAI 2027**.
- [x] Training and evaluation code for **SCC-LoRA** is available in this repository.
- [ ] Release pretrained SCC-LoRA checkpoints.
- [ ] Release CT-to-video data preprocessing scripts.
- [ ] Add arXiv / camera-ready paper link.

---

## Overview

<p align="center">
  <img src="assets/Architecture.png" alt="Overview of the Volume-as-Video formulation and SCC-LoRA framework" width="100%">
</p>

<p align="center"><em>Overview of the proposed framework. (a) Under the Volume-as-Video formulation, a 3D CT scan is constructed as an ordered sequence of axial clips and encoded by a frozen video-pretrained backbone. (b) SCC-LoRA augments a shared low-rank branch with a lightweight axial-contextual branch conditioned on mean-pooled segment context. (c) An attentive pooler aggregates adapted tokens using a learnable query. (d) A linear classifier produces multi-label abnormality predictions.</em></p>

- **Volume-as-Video Formulation**: Represents each 3D CT scan as an ordered axial sequence (8 segments × 16 frames at 224 × 224 resolution) directly compatible with frozen video-pretrained backbones.
- **Segment-Coherent Contextual LoRA (SCC-LoRA)**: Combines a shared low-rank branch for common CT-domain adaptation with an axial-contextual branch that broadcasts segment-level mean-pooled context updates, adding minimal trainable parameters (23.63M total trainable parameters including the readout head).
- **Strong Vision-Only Transfer**: Achieves **84.2 AUC** on internal CT-RATE and **76.2 AUC** on external Rad-ChestCT using vision-only supervision, consistently outperforming prior vision-only methods and remaining competitive with multimodal models.

---

## Main Results

Summary of macro **AUC** on **CT-RATE** (Internal) and **Rad-ChestCT** (External):

| Method | Supervision | CT-RATE AUC | Rad-ChestCT AUC |
| --- | --- | ---: | ---: |
| MPS-CT (MICCAI'25) | Multimodal, zero-shot | 83.8 | 77.3 |
| CT-DiagVLM (ICML'26) | Multimodal, zero-shot | 84.4 | 75.4 |
| 3DINO (npj DM'25) | Vision-only | 79.5 | 69.9 |
| CT-SSG† (MELBA'26) | Vision-only | 83.6 | 74.6 |
| V-JEPA (Direct transfer) | Vision-only | 78.6 | 69.3 |
| **V-JEPA + SCC-LoRA (Ours)** | **Vision-only** | **84.2** | **76.2** |

> `†` denotes a different validation protocol. Multimodal zero-shot models are listed as contextual references. See the paper for complete metrics and backbone comparisons.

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

- [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) for training and internal evaluation (18 abnormality labels).
- [Rad-ChestCT](https://zenodo.org/records/6406114) for external evaluation (17 overlapping labels; `Mosaic attenuation pattern` is automatically excluded during external evaluation).

Configure `data.train_csv`, `data.internal_csv`, and `data.external_csv` in [configs/scc_lora.yaml](configs/scc_lora.yaml). Each CSV manifest contains a `video_path` column pointing to prepared CT videos (resolved relative to the CSV parent directory) and one binary (`0`/`1`) column per label. CT-to-video preprocessing scripts will be released soon.

### Pretrained Backbone & Checkpoints

Set `backbone.checkpoint` in [configs/scc_lora.yaml](configs/scc_lora.yaml) to the pretrained [V-JEPA](https://github.com/facebookresearch/jepa) ViT-H/16 weights (e.g., `weights/vith16.pth.tar`).

Pretrained SCC-LoRA checkpoints will be released soon.

### Training

The training script validates after each epoch and saves the checkpoint with the highest internal validation macro AUROC to `runs/train/best.pth`.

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

Use `eval.py` with a saved SCC-LoRA checkpoint. The `internal` split evaluates CT-RATE, and the `external` split evaluates Rad-ChestCT.

```bash
python eval.py --config configs/scc_lora.yaml \
  --checkpoint runs/train/best.pth --split internal

python eval.py --config configs/scc_lora.yaml \
  --checkpoint runs/train/best.pth --split external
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

## Acknowledgements

This codebase builds upon [V-JEPA](https://github.com/facebookresearch/jepa) for the backbone architecture and video transform utilities, and conducts evaluations on [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) and [Rad-ChestCT](https://zenodo.org/records/6406114).

## License

This repository's code is released under the [MIT License](LICENSE). Pretrained V-JEPA weights and third-party datasets (CT-RATE and Rad-ChestCT) are subject to their respective original licenses.
