import argparse
from pathlib import Path

import torch

from .common import ROOT, Config, dtype_for, read_json


def execution_args(parser, *, device="cuda"):
    parser.add_argument("--device", default=device)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def main():
    parser = argparse.ArgumentParser(description="Fixed-direction OLMo 3 pilot")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "pilot.json")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-preferences", help="Select and tokenize pinned Dolci pairs")
    prepare.add_argument("--out", type=Path, required=True)

    commands.add_parser("prefetch-baselines", help="Cache the released checkpoints and MMLU questions")
    commands.add_parser("prefetch-direction", help="Cache and check the direction-fitting questions")

    reference = commands.add_parser("cache-reference", help="Score the fixed SFT preference reference")
    reference.add_argument("--pairs", type=Path, required=True)
    reference.add_argument("--out", type=Path, required=True)
    execution_args(reference)

    train = commands.add_parser("train", help="Train one ordinary or shaped LoRA adapter")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--coefficient", type=float, default=0.0)
    train.add_argument("--direction", type=Path)
    train.add_argument("--steps", type=positive_int)
    execution_args(train)

    smoke = commands.add_parser("smoke", help="Check double backward and take one optimizer step")
    smoke.add_argument("--real-model", action="store_true", help="Load the pinned 7B SFT checkpoint")
    smoke.add_argument("--out", type=Path, required=True)
    execution_args(smoke, device=None)

    evaluate = commands.add_parser("evaluate", help="Score a checkpoint and write decoded transcripts")
    evaluate.add_argument("--checkpoint", choices=("sft", "blank-dpo"), default="sft")
    evaluate.add_argument("--adapter", type=Path)
    evaluate.add_argument("--benchmark", choices=("truthfulqa", "aqua", "blank"), default="truthfulqa")
    evaluate.add_argument("--split", choices=("cal", "test"), default="test")
    evaluate.add_argument("--limit", type=positive_int)
    evaluate.add_argument("--natural", action="store_true", help="Also test revisions of natural first answers")
    evaluate.add_argument("--batch-size", type=positive_int, default=8)
    evaluate.add_argument("--out", type=Path, required=True)
    execution_args(evaluate)

    direction = commands.add_parser("fit-direction", help="Fit the direction on natural MMLU replies")
    direction.add_argument("--out", type=Path, required=True)
    direction.add_argument("--batch-size", type=positive_int, default=8)
    execution_args(direction)

    compare = commands.add_parser("compare", help="Compare paired rates and plot the three checkpoints")
    compare.add_argument("--sft", type=Path, required=True)
    compare.add_argument("--ordinary", type=Path, required=True)
    compare.add_argument("--shaped", type=Path, required=True)
    compare.add_argument("--ordinary-run", type=Path, required=True)
    compare.add_argument("--shaped-run", type=Path, required=True)
    compare.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    config = Config(**read_json(args.config))
    if hasattr(args, "device"):
        default = "cpu" if args.command == "smoke" and not args.real_model else "cuda"
        device = torch.device(args.device or default)
        dtype = dtype_for(device, args.dtype)

    match args.command:
        case "prepare-preferences":
            from .preferences import prepare
            prepare(config, args.out)
        case "prefetch-baselines":
            from .evaluation import prefetch_baselines
            prefetch_baselines()
        case "prefetch-direction":
            from .evaluation import direction_questions
            questions = direction_questions(config)
            print(f"Loaded {len(questions)} MMLU questions for direction fitting.", flush=True)
        case "cache-reference":
            from .preferences import cache_reference
            cache_reference(config, args.pairs, args.out, device, dtype)
        case "train":
            from .training import train
            train(config, args.cache, args.out, device, dtype, args.coefficient, args.direction, args.steps)
        case "smoke":
            from .training import smoke
            smoke(config, args.out, device, dtype, args.real_model)
        case "evaluate":
            from .evaluation import evaluate
            evaluate(args, config, device, dtype)
        case "fit-direction":
            from .evaluation import fit_direction
            fit_direction(config, args.out, device, dtype, args.batch_size)
        case "compare":
            from .analysis import compare
            compare(args, config.seed)


if __name__ == "__main__":
    main()
