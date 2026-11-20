import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, Subset

from .data import CTVideoDataset, LEGACY_CT_RATE_LABELS, MOSAIC, read_training_labels
from .metrics import compute_metrics, fit_thresholds
from .model import strip_prefixes


def runtime_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path("configs/scc_lora.yaml"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


@contextmanager
def run_context(config, device_name, output):
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(device_name)
    if device.type == "cuda":
        if world_size > 1:
            local_rank = int(os.environ["LOCAL_RANK"])
            local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
            visible_gpus = torch.cuda.device_count()
            if local_world_size > visible_gpus:
                raise ValueError(
                    f"Requested {local_world_size} local workers but only {visible_gpus} GPUs are visible. "
                    "Check --nproc-per-node and CUDA_VISIBLE_DEVICES."
                )
            device = torch.device("cuda", local_rank)
        elif device.index is None:
            device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        seed = config.get("seed", 0) + rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        yield device, rank, world_size
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def resolve_labels(config, checkpoint=None):
    configured = config.get("labels")
    if checkpoint is None:
        labels = configured if configured is not None else read_training_labels(config["data"]["train_csv"])
    elif "labels" in checkpoint:
        labels = checkpoint["labels"]
        if configured is not None and list(labels) != configured:
            raise ValueError("Checkpoint label names or order differ from the configuration.")
    else:
        labels = configured
        if labels is None:
            head = strip_prefixes(checkpoint["classifier"], ("module.",))
            if head["linear.weight"].shape[0] != len(LEGACY_CT_RATE_LABELS):
                raise ValueError("This checkpoint has no label names. Add labels in the original training order.")
            labels = LEGACY_CT_RATE_LABELS

    if (not isinstance(labels, (list, tuple)) or not labels
            or any(not isinstance(name, str) or not name.strip() for name in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Labels must be a non-empty list of distinct names.")
    return list(labels)


def make_loader(config, split, device, rank, world_size):
    training = split == "train"
    dataset = CTVideoDataset(
        config["data"][f"{split}_csv"], config, training=training,
        excluded=(MOSAIC,) if split == "external" else (),
    )
    sampler = None
    if world_size > 1:
        if training:
            sampler = DistributedSampler(dataset, world_size, rank, seed=config.get("seed", 0))
        else:
            # Shard by index without the duplicates used to pad DistributedSampler.
            dataset = Subset(dataset, range(rank, len(dataset), world_size))
    return DataLoader(
        dataset,
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"].get("workers", 3),
        pin_memory=device.type == "cuda",
        shuffle=training and sampler is None,
        sampler=sampler,
    )


def autocast(config, device):
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and config["optimization"].get("bfloat16", True))


@torch.inference_mode()
def predict(model, loader, config, device):
    model.eval()
    probabilities, targets = [], []
    for clips, truth in loader:
        with autocast(config, device):
            logits = model(clips.to(device, non_blocking=True))
        probabilities.append(torch.sigmoid(logits).float().cpu().numpy())
        targets.append(truth.numpy())
    if probabilities:
        local = (np.concatenate(probabilities), np.concatenate(targets))
    else:
        empty = np.empty((0, len(config["labels"])), dtype=np.float32)
        local = (empty, empty)
    if not dist.is_initialized():
        return local
    parts = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    # Collect only scores and labels on the rank that computes the metrics.
    with torch.inference_mode(False):
        dist.gather_object(local, parts, dst=0)
    if parts is None:
        return None
    scores, truths = zip(*parts)
    return np.concatenate(scores), np.concatenate(truths)


def assess(predictions, labels, split):
    probabilities, targets = predictions
    kept = [index for index, label in enumerate(labels) if not (split == "external" and label == MOSAIC)]
    probabilities, targets = probabilities[:, kept], targets[:, kept]
    labels = [labels[index] for index in kept]
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Evaluation produced non-finite probabilities.")
    thresholds = fit_thresholds(probabilities, targets, labels)
    metrics = compute_metrics(probabilities, targets, labels, thresholds)
    return {"split": split, "samples": len(targets), "classes": len(labels),
            "threshold_source": f"fitted on {split}", **metrics}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def report(metrics):
    print(f"{metrics['split']} ({metrics['samples']} scans, {metrics['classes']} classes) "
          f"Macro AUROC={metrics['macro_auroc']:.4f} "
          f"Macro AP={metrics['macro_ap']:.4f} Macro F1={metrics['macro_f1']:.4f}")
