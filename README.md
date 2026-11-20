# SCC-LoRA

SCC-LoRA adapts a frozen V-JEPA encoder for multilabel chest CT classification. Its segment branch uses the mean token representation of each axial clip.

## Environment setup

Create a Python 3.11 environment and install the project dependencies. Run the commands from the repository root.

```bash
conda create -n scc-lora python=3.11
conda activate scc-lora
python -m pip install -r requirements.txt
```

## Datasets

- [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) for training and internal validation.
- [RAD-ChestCT](https://zenodo.org/records/6406114) for external evaluation.

Set `backbone.checkpoint` to the pretrained V-JEPA ViT-H/16 weights and fill in the CSV paths under `data`. Each CSV contains a `video_path` column pointing to prepared CT videos and one binary column per label. See [configs/scc_lora.yaml](configs/scc_lora.yaml).

## Training

The training script validates after each epoch and saves the checkpoint with the highest internal validation macro AUROC to `runs/train/best.pth`.

### Single GPU

Set `CUDA_VISIBLE_DEVICES` to the GPU you want to use.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/scc_lora.yaml
```

### Multiple GPUs

Choose the GPU IDs with `CUDA_VISIBLE_DEVICES` and set `--nproc-per-node` to the number of selected GPUs. The example uses GPUs 0 and 2. The configured `data.batch_size` is per GPU.

```bash
CUDA_VISIBLE_DEVICES=0,2 torchrun --standalone --nproc-per-node=2 \
  train.py --config configs/scc_lora.yaml
```

## Testing

Use `eval.py` with a saved SCC-LoRA checkpoint. The `internal` split evaluates CT-RATE, and the `external` split evaluates RAD-ChestCT.

```bash
python eval.py --config configs/scc_lora.yaml \
  --checkpoint runs/train/best.pth --split internal
python eval.py --config configs/scc_lora.yaml \
  --checkpoint runs/train/best.pth --split external
```

Each evaluation computes F1 thresholds for the selected split and writes `metrics.json` under `runs/eval-internal/` or `runs/eval-external/`.
