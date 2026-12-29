from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler
import yaml

from src.utils.schedulers import CosineWDSchedule, WarmupCosineSchedule

from .model import build_model
from .runtime import (
    assess,
    autocast,
    make_loader,
    predict,
    report,
    resolve_labels,
    run_context,
    runtime_parser,
    write_json,
)


def make_optimizer(model, options):
    weight_decay = options["weight_decay"]
    group_rates = {
        "down": options["lora_lr_a"], "up": options["lora_lr_b"],
        "local_down": options["segment_lr_a"], "local_up": options["segment_lr_b"],
        "local_scale": options["segment_lr_b"],
    }
    classifier_decay, classifier_no_decay = [], []
    for name, parameter in model.classifier.named_parameters():
        if not parameter.requires_grad:
            continue
        group = classifier_no_decay if "bias" in name or parameter.ndim == 1 else classifier_decay
        group.append(parameter)
    adapter_params = {name: [] for name in group_rates}
    for _, _, module in model.adapter_modules():
        for name, parameter in module.named_parameters():
            adapter_params[name.split(".")[0]].append(parameter)
    groups = [
        {"params": classifier_decay, "weight_decay": weight_decay},
        {"params": classifier_no_decay, "weight_decay": 0.0, "WD_exclude": True},
    ]
    groups.extend({"params": params, "lr": group_rates[name]} for name, params in adapter_params.items())
    return torch.optim.AdamW(groups, lr=options["lr"], weight_decay=weight_decay)


def train_epoch(model, loader, optimizer, schedule, wd_schedule, config, device):
    model.train()
    total_loss, total_samples = 0.0, 0
    trainable = [param for param in model.parameters() if param.requires_grad]
    for clips, targets in loader:
        clips = clips.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(config, device):
            loss = F.binary_cross_entropy_with_logits(model(clips), targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss is not finite.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        schedule.step()
        wd_schedule.step()
        total_loss += loss.item() * targets.size(0)
        total_samples += targets.size(0)
    totals = torch.tensor([total_loss, total_samples], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(totals)
    return (totals[0] / totals[1]).item()


def run_train(model, config, device, rank, world_size, output, threshold_search="paper"):
    options = config["optimization"]
    epochs = options["epochs"]
    if epochs < 1:
        raise ValueError("Training requires at least one epoch.")
    training_loader = make_loader(config, "train", device, rank, world_size)
    validation_loader = make_loader(config, "val", device, rank, world_size)
    if rank == 0:
        print(f"Training on {len(training_loader.dataset)} scans for {epochs} epochs "
              f"with {len(config['labels'])} labels.", flush=True)
    optimizer = make_optimizer(model, options)
    steps = epochs * len(training_loader)
    schedule = WarmupCosineSchedule(
        optimizer, warmup_steps=int(options["warmup_epochs"] * len(training_loader)),
        start_lr=options["start_lr"], ref_lr=options["lr"], final_lr=options["final_lr"], T_max=steps,
    )
    wd_schedule = CosineWDSchedule(
        optimizer, options["weight_decay"], steps, final_wd=options["final_weight_decay"],
    )
    wrapped = model
    if world_size > 1:
        # The pooler's legacy output projection is unused in every forward pass.
        wrapped = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            static_graph=True,
        )

    best_auroc, history = float("-inf"), []
    for epoch in range(1, epochs + 1):
        if isinstance(training_loader.sampler, DistributedSampler):
            training_loader.sampler.set_epoch(epoch - 1)
        loss = train_epoch(wrapped, training_loader, optimizer, schedule, wd_schedule, config, device)
        predictions = predict(model, validation_loader, config, device)
        if rank == 0:
            metrics = assess(predictions, config["labels"], "val", threshold_search)
            print(f"Epoch {epoch}/{epochs} training loss={loss:.4f}")
            report(metrics)
            history.append({"epoch": epoch, "train_loss": loss, **metrics})
            write_json(output / "training.json", history)
            if metrics["macro_auroc"] > best_auroc:
                best_auroc = metrics["macro_auroc"]
                checkpoint = output / ".best.pth.tmp"
                torch.save({**model.task_state(), "labels": config["labels"], "epoch": epoch,
                            "best_val_auroc": best_auroc}, checkpoint)
                checkpoint.replace(output / "best.pth")


def main(argv=None):
    args = runtime_parser("Train SCC-LoRA and validate after each epoch.").parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    config["labels"] = resolve_labels(config)
    output = args.output_dir or Path("runs/train")
    with run_context(config, args.device, output) as (device, rank, world_size):
        model = build_model(config, device)
        run_train(model, config, device, rank, world_size, output, args.threshold_search)
