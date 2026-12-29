from pathlib import Path

import yaml

from .model import build_model, read_checkpoint
from .runtime import assess, make_loader, predict, report, resolve_labels, run_context, runtime_parser, write_json


def main(argv=None):
    parser = runtime_parser("Evaluate a trained SCC-LoRA checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("internal", "external"), default="internal")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    output = args.output_dir or Path("runs") / f"eval-{args.split}"
    with run_context(config, args.device, output) as (device, rank, world_size):
        checkpoint = read_checkpoint(args.checkpoint)
        config["labels"] = resolve_labels(config, checkpoint)
        model = build_model(config, device)
        model.load_task_state(checkpoint)
        del checkpoint
        loader = make_loader(config, args.split, device, rank, world_size)
        predictions = predict(model, loader, config, device)
        if rank == 0:
            metrics = assess(predictions, config["labels"], args.split, args.threshold_search)
            report(metrics)
            write_json(output / "metrics.json", metrics)
