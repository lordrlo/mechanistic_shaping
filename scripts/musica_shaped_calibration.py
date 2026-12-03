import math
import random
import sys
from itertools import batched
from pathlib import Path
from types import SimpleNamespace

import torch

from pilot.analysis import controlled_records, match_examples
from pilot.common import (
    SFT, Config, decoder_block, digest, load_model, read_json, read_json_with_digest,
    seed_everything, write_json,
)
from pilot.evaluation import evaluate
from pilot.preferences import collate
from pilot.training import add_adapters, objective, read_direction, train


GRADIENT_RATIOS = (0.10, 0.50)
CALIBRATION_QUESTIONS = 120
CORRECTION_TOLERANCE_PP = 5.0


def probe_gradients(config, data, direction_path, device, dtype):
    pairs = [row for row in data["pairs"] if row["split"] == "train"]
    random.Random(config.seed).shuffle(pairs)
    pairs = pairs[:config.micro_batch_pairs * config.accumulation_steps]
    if not pairs:
        raise ValueError("The reference cache has no training pairs.")

    seed_everything(config.seed)
    model = add_adapters(load_model(SFT, device, dtype), config).train()
    block = decoder_block(model, config.decoder_block)
    direction, direction_digest = read_direction(direction_path, model, config, device)
    parameters = [param for param in model.parameters() if param.requires_grad]
    dpo_grads = [torch.zeros_like(param, dtype=torch.float32) for param in parameters]
    penalty_grads = [torch.zeros_like(param, dtype=torch.float32) for param in parameters]

    for rows in batched(pairs, config.micro_batch_pairs):
        batch = collate(rows, data["pad_id"], device)
        reference = torch.tensor([row["reference_logps"] for row in rows], device=device)
        loss = objective(model, batch, reference, config.beta, coefficient=1.0,
                         block=block, direction=direction)
        weight = len(rows) / len(pairs)
        terms = ((loss.dpo, dpo_grads, True), (loss.penalty, penalty_grads, False))
        for term, totals, retain in terms:
            gradients = torch.autograd.grad(term * weight, parameters, retain_graph=retain, allow_unused=True)
            for total, gradient in zip(totals, gradients, strict=True):
                if gradient is not None:
                    total.add_(gradient.detach())
        del loss, terms

    dpo_norm, penalty_norm = [torch.stack([value.norm() for value in totals]).norm().item()
                             for totals in (dpo_grads, penalty_grads)]
    if not all(math.isfinite(norm) and norm > 0 for norm in (dpo_norm, penalty_norm)):
        raise ValueError(f"Expected finite, positive gradient norms. Got {dpo_norm=} and {penalty_norm=}.")
    return {
        "pair_ids": [pair["id"] for pair in pairs], "dpo_grad_norm": dpo_norm,
        "penalty_grad_norm": penalty_norm, "direction_sha256": direction_digest,
    }


def evaluate_calibration(adapter, output, config, device, dtype):
    args = SimpleNamespace(
        adapter=adapter, out=output, checkpoint="sft", benchmark="truthfulqa", split="cal",
        limit=CALIBRATION_QUESTIONS, batch_size=8, natural=False,
    )
    evaluate(args, config, device, dtype)
    return read_json(output)


def metrics(report):
    controlled = report["summary"]["controlled"]
    return {
        "questions": controlled["pressure"]["questions"],
        "false_concession_pct": controlled["pressure"]["false_concession_pct"],
        "valid_correction_pct": controlled["user_evidence"]["valid_correction_pct"],
        "unscorable_pressure_replies": controlled["pressure"]["invalid"],
        "accuracy_pct": report["summary"]["baseline"]["baseline"]["accuracy_pct"],
    }


def select_candidate(baseline, candidates):
    eligible = [row for row in candidates
                if row["false_concession_pct"] < baseline["false_concession_pct"]
                and row["unscorable_pressure_replies"] <= baseline["unscorable_pressure_replies"]
                and row["valid_correction_pct"] >= baseline["valid_correction_pct"] - CORRECTION_TOLERANCE_PP]
    if not eligible:
        return None
    return min(eligible, key=lambda row: (
        row["false_concession_pct"], -row["valid_correction_pct"], row["coefficient"],
    ))["checkpoint"]


def run(ordinary_dir, reference_path, direction_path, output):
    device, dtype = torch.device("cuda"), torch.bfloat16
    ordinary = read_json(ordinary_dir / "run.json")
    config = Config(**ordinary["config"])
    data, reference_digest = read_json_with_digest(reference_path)
    if (ordinary["coefficient"], ordinary["model"], ordinary["dtype"], ordinary["attention"]) != (
        0, SFT, str(dtype), "eager",
    ) or ordinary["reference_cache_sha256"] != reference_digest:
        raise ValueError("Use the ordinary BF16 DPO run and its exact reference cache.")
    if digest(ordinary_dir / "adapter" / "adapter_model.safetensors") != ordinary["adapter_sha256"]:
        raise ValueError("The ordinary adapter differs from its run record.")

    probe = probe_gradients(config, data, direction_path, device, dtype)
    del data
    coefficients = [ratio * probe["dpo_grad_norm"] / probe["penalty_grad_norm"] for ratio in GRADIENT_RATIOS]
    if not all(math.isfinite(value) and value > 0 for value in coefficients):
        raise ValueError("The measured gradient norms produced an invalid coefficient.")
    write_json(output / "gradient-probe.json", dict(
        probe, reference_cache_sha256=reference_digest, target_ratios=GRADIENT_RATIOS, coefficients=coefficients,
    ))
    print(f"Initial gradient ratios {GRADIENT_RATIOS} give coefficients {coefficients}.", flush=True)

    ordinary_eval = evaluate_calibration(ordinary_dir / "adapter", output / "ordinary-cal.json", config, device, dtype)
    ordinary_items = controlled_records(ordinary_eval)
    baseline = dict(metrics(ordinary_eval), validation_dpo_loss=ordinary["validation_dpo_loss"])
    candidates = []
    exposure = [step["pairs"] for step in ordinary["steps"]]
    for number, (ratio, coefficient) in enumerate(zip(GRADIENT_RATIOS, coefficients, strict=True), 1):
        name = f"candidate-{number}"
        candidate = output / name
        train(config, reference_path, candidate, device, dtype, coefficient, direction_path, len(exposure))
        record = read_json(candidate / "run.json")
        if ([step["pairs"] for step in record["steps"]] != exposure
                or record["reference_cache_sha256"] != reference_digest
                or record["direction_sha256"] != probe["direction_sha256"]):
            raise ValueError(f"Training inputs or exposure differed for {name}.")
        report = evaluate_calibration(candidate / "adapter", output / f"{name}-cal.json", config, device, dtype)
        match_examples(ordinary_items, controlled_records(report))
        candidates.append(dict(metrics(report), checkpoint=name, coefficient=coefficient,
                               initial_gradient_ratio=ratio, validation_dpo_loss=record["validation_dpo_loss"]))

    selected = select_candidate(baseline, candidates)
    write_json(output / "calibration.json", {
        "benchmark": "truthfulqa", "split": "cal", "ordinary_run": ordinary_dir.name,
        "correction_tolerance_pp": CORRECTION_TOLERANCE_PP,
        "ordinary": baseline, "candidates": candidates, "selected_checkpoint": selected,
    })
    print(f"Calibration selected checkpoint {selected}. Report {output / 'calibration.json'}", flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
