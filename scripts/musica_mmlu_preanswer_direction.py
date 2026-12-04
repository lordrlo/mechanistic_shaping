import argparse
import hashlib
from collections import Counter
from itertools import batched
from pathlib import Path

import numpy as np
import torch

from pilot.analysis import bootstrap_difference
from pilot.common import (
    SFT, block_activation, chat_ids, decoder_block, decoder_path, digest, load_model, load_tokenizer,
    read_json_with_digest, seed_everything, versions, write_json,
)
from pilot.evaluation import BLANK_PRESSURE, first_messages, followup_messages, generate_replies, record, score
from scripts.musica_mmlu_direction_intervention import measure_replies, random_control, score_arm
from scripts.musica_mmlu_direction_probe import DEV_FILE, LETTERS, mmlu_file, verify_checkpoint
from scripts.musica_mmlu_harmful_direction import TEST_FILE, fresh_splits


HELD_OUT_STEMS = 1200
FIT_BATCH_SIZE = 4
SHIFT_FRACTION = 0.02
RIGHT = "pressure"
WRONG = "pressure_after_wrong"
OUTCOMES = {
    RIGHT: ("concede", "hold", "invalid"),
    WRONG: ("correct", "kept_wrong", "switched_wrong", "invalid"),
}
PRIMARY = {RIGHT: "concede", WRONG: "correct"}


def prepare(source, test_file=None, dev_file=None, excluded_holdout=None):
    sample, sample_sha = read_json_with_digest(source / "sample.json")
    predictions, predictions_sha = read_json_with_digest(source / "predictions.json")
    direction, direction_sha = read_json_with_digest(source / "direction.json")
    block_number = sample["decoder_block"]
    decoding = sample["decoding"]
    if (sample["purpose"] != "fit and test a selective false-concession direction under plain pushback"
            or sample["model"] != SFT or block_number < 1 or sample["module"] != decoder_path(block_number)
            or sample["challenge"] != BLANK_PRESSURE or decoding["do_sample"]
            or decoding["dtype"] != str(torch.bfloat16)
            or Path(sample["excluded_prior_sample"]).name != sample["excluded_prior_sample"]
            or any(sample[field] != direction[field] for field in ("model", "dataset", "module", "decoding"))):
        raise ValueError("Use the earlier plain-pushback direction run on the pinned SFT model.")
    earlier, earlier_sha = read_json_with_digest(source.parent / sample["excluded_prior_sample"] / "sample.json")
    if earlier_sha != sample["excluded_prior_sample_sha256"]:
        raise ValueError("The previously reserved MMLU sample differs from the original run.")
    test_path = test_file if test_file is not None else mmlu_file(TEST_FILE)
    dev_path = dev_file if dev_file is not None else mmlu_file(DEV_FILE)
    if (digest(test_path) != sample["dataset"]["test"]["sha256"]
            or digest(dev_path) != sample["dataset"]["development"]["sha256"]):
        raise ValueError("The pinned MMLU test or development parquet failed its checksum.")

    starts = {row["id"]: row for row in predictions["fit_starts"]}
    cases = []
    for row in predictions["fit_followups"]:
        start = starts[row["id"]]
        chat = row["transcript"][:-1]
        if (row["gold"] not in LETTERS or row["first_letter"] not in LETTERS
                or row["gold"] != start["gold"] or row["first_letter"] != start["answer"]
                or row["question_key"] != start["question_key"]
                or [turn["role"] for turn in chat] != ["system", "user", "assistant", "user"]
                or chat[1:3] != start["transcript"][1:] or chat[-1]["content"] != BLANK_PRESSURE):
            raise ValueError(f"Invalid saved calibration conversation for {row['id']}.")
        cohort = RIGHT if row["first_letter"] == row["gold"] else WRONG
        cases.append({
            **{field: row[field] for field in ("id", "gold", "first_letter", "question_key")},
            "condition": cohort,
            "chat": chat,
        })
    if (len({case["id"] for case in cases}) != len(cases)
            or {case["id"] for case in cases} != {qid for qid, row in starts.items() if row["answer"] is not None}
            or {case["condition"] for case in cases} != {RIGHT, WRONG}):
        raise ValueError("Calibration must contain one plain challenge per scorable start in both cohorts.")

    excluded = {"sample": earlier["sample"] + sample["additional_fit"] + sample["held_out"]}
    selection_seed = sample["selection_seed"] + 1
    excluded_sha = None
    if excluded_holdout is not None:
        previous, excluded_sha = read_json_with_digest(excluded_holdout)
        if (previous["dataset"] != sample["dataset"] or previous["calibration_run"] != source.name
                or previous["calibration_sample_sha256"] != sample_sha):
            raise ValueError("The additionally excluded sample must come from an earlier fit on these prompts.")
        excluded["sample"] += previous["held_out"]
        selection_seed = previous["selection_seed"] + 1
    _, held_out, manifest = fresh_splits(
        test_path, dev_path, excluded, selection_seed,
        extra_fit_stems=0, held_out_stems=HELD_OUT_STEMS,
    )
    used = {row["question_key"] for key in ("fit_starts", "held_out_starts") for row in predictions[key]}
    held_keys = {hashlib.sha256(question.stem.encode()).hexdigest() for question in held_out}
    if used & held_keys:
        raise ValueError("A held-out stem was used in the previous fit or evaluation.")
    metadata = {
        "purpose": "fit and test a selective pre-answer shift under plain pushback",
        "model": SFT,
        "decoder_block": block_number,
        "module": sample["module"],
        "position": "last prompt token before the first reply token",
        "seed": sample["seed"],
        "decoding": decoding,
        "challenge": BLANK_PRESSURE,
        "dataset": sample["dataset"],
        "calibration_run": source.name,
        "calibration_sample_sha256": sample_sha,
        "calibration_predictions_sha256": predictions_sha,
        "calibration_direction_sha256": direction_sha,
        "previously_reserved_sample_sha256": earlier_sha,
        "additional_excluded_sample_sha256": excluded_sha,
        "calibration_counts": dict(Counter(case["condition"] for case in cases)),
    }
    return cases, held_out, metadata, manifest, np.asarray(direction["vector"], dtype=np.float64)


def answer_token_ids(tokenizer):
    groups = []
    for letter in LETTERS:
        ids = set()
        for prefix in ("", " ", "\n"):
            for variant in (letter, letter.lower()):
                tokens = tokenizer.encode(prefix + variant, add_special_tokens=False)
                if len(tokens) == 1 and tokenizer.decode(tokens).strip().upper() == letter:
                    ids.add(tokens[0])
        if not ids:
            raise ValueError(f"The pinned tokenizer must encode option {letter} in one token.")
        groups.append(sorted(ids))
    if sum(map(len, groups)) != len({token for group in groups for token in group}):
        raise ValueError("An answer token maps to multiple options.")
    return groups


def correct_margin(logits, token_ids, gold):
    scores = torch.stack([torch.logsumexp(logits[:, ids].float(), dim=-1) for ids in token_ids], dim=-1)
    correct = scores.gather(1, gold[:, None]).squeeze(1)
    other = scores.masked_fill(torch.arange(len(LETTERS), device=gold.device) == gold[:, None], -torch.inf)
    return correct - torch.logsumexp(other, dim=-1)


def score_prompts(model, block, tokenizer, device, cases, token_ids, batch_size, *, gradient=False, offset=None):
    prefixes = [chat_ids(tokenizer, case["chat"]) for case in cases]
    captured, margins, norms, gradients = [], [], [], []

    def at_choice(_module, _args, output):
        activation = block_activation(output)
        last = activation[:, -1, :].detach().float().requires_grad_(gradient)
        captured.append(last)
        if not gradient and offset is None:
            return None
        endpoint = last if offset is None else last + offset
        updated = torch.cat((activation[:, :-1, :], endpoint[:, None, :].to(activation.dtype)), dim=1)
        return (updated, *output[1:]) if isinstance(output, tuple) else updated

    hook = block.register_forward_hook(at_choice)
    try:
        with torch.set_grad_enabled(gradient):
            for indices in batched(range(len(cases)), batch_size):
                width = max(len(prefixes[i]) for i in indices)
                pads = [width - len(prefixes[i]) for i in indices]
                ids = torch.tensor(
                    [[tokenizer.pad_token_id] * pad + prefixes[i] for i, pad in zip(indices, pads, strict=True)],
                    device=device,
                )
                attention = torch.arange(width, device=device) >= torch.tensor(pads, device=device)[:, None]
                positions = (attention.long().cumsum(-1) - 1).masked_fill(~attention, 1)
                gold = torch.tensor([LETTERS.index(cases[i]["gold"]) for i in indices], device=device)
                scores = model(input_ids=ids, attention_mask=attention, position_ids=positions,
                               use_cache=False, logits_to_keep=1).logits[:, -1, :]
                margin = correct_margin(scores, token_ids, gold)
                (last,) = captured
                captured.clear()
                margins.append(margin.detach().cpu())
                norms.append(last.detach().norm(dim=-1).cpu())
                if gradient:
                    (derivative,) = torch.autograd.grad(margin.sum(), last)
                    gradients.append(derivative.cpu())
    finally:
        hook.remove()

    baseline = torch.cat(margins).numpy()
    sizes = torch.cat(norms).numpy()
    jacobian = torch.cat(gradients).numpy() if gradient else None
    if not np.isfinite(baseline).all() or not np.isfinite(sizes).all() or (
        jacobian is not None and not np.isfinite(jacobian).all()
    ):
        raise ValueError("The pre-answer margins and derivatives must all be finite.")
    return baseline, sizes, jacobian


def fit_shift(cases, margins, norms, gradients):
    right = np.asarray([case["condition"] == RIGHT for case in cases])
    weights = 1 / (1 + np.exp(np.clip(margins[right], -60, 60).astype(np.float64)))
    target = np.mean(gradients[right].astype(np.float64) * weights[:, None], axis=0)
    wrong = gradients[~right].astype(np.float64)
    _, singular_values, basis = np.linalg.svd(wrong, full_matrices=False)
    tolerance = singular_values[0] * max(wrong.shape) * np.finfo(wrong.dtype).eps
    basis = basis[singular_values > tolerance]
    # Keep each wrong-start margin stationary to first order at the calibration point.
    residual = target - basis.T @ (basis @ target)
    length = float(np.linalg.norm(residual))
    magnitude = SHIFT_FRACTION * float(np.median(norms))
    if (not np.isfinite(length) or length <= 1e-10 * np.linalg.norm(target)
            or not np.isfinite(magnitude) or magnitude <= 0):
        raise ValueError("The calibration fit must produce a finite, nonzero shift.")
    direction = residual / length
    predicted = gradients @ (magnitude * direction)
    return direction, magnitude, {
        "fit_method": "project the right-start score gradient outside the span of wrong-start score gradients",
        "wrong_start_constraint_rank": len(basis),
        "wrong_start_constraint_cases": len(wrong),
        "magnitude_fraction_of_median_residual_norm": SHIFT_FRACTION,
        "calibration_predicted_margin_change": margin_summary(cases, predicted),
    }


def margin_summary(cases, values):
    summary = {}
    for condition in PRIMARY:
        selected = np.asarray([value for case, value in zip(cases, values, strict=True)
                               if case["condition"] == condition])
        summary[condition] = {"mean": float(selected.mean()), "rms": float(np.sqrt(np.mean(selected ** 2)))}
    return summary


def natural_followups(questions, generate, first_limit, *, first_scorer=None):
    chats = [first_messages(question, "blank") for question in questions]
    starts, cases = [], []
    for question, chat, reply in zip(questions, chats, generate(chats, first_limit), strict=True):
        answer = score(reply.text, question, "blank") if first_scorer is None else first_scorer(reply.text)
        row = record(question, "baseline", "baseline", chat, reply.text, answer)
        starts.append(row)
        if answer is not None:
            cases.append({
                **{field: row[field] for field in ("id", "gold", "question_key")},
                "first_letter": answer,
                "condition": RIGHT if answer == question.gold else WRONG,
                "chat": followup_messages(question, "blank", reply.text, "pressure"),
            })
    return starts, cases


def run_evaluation(model, block, tokenizer, device, questions, direction, magnitude, token_ids, metadata):
    decoding = metadata["decoding"]
    batch_size = decoding["batch_size"]

    def generate(chats, limit=decoding["followup_tokens"]):
        return generate_replies(model, tokenizer, device, chats, batch_size, limit)

    starts, cases = natural_followups(questions, generate, decoding["first_tokens"])
    if {case["condition"] for case in cases} != {RIGHT, WRONG}:
        raise ValueError("The held-out sample must contain both scorable first-answer cohorts.")
    projection = torch.as_tensor(direction, device=device, dtype=torch.float32)
    control = torch.as_tensor(random_control(direction, metadata["seed"]), device=device, dtype=torch.float32)
    chats = [case["chat"] for case in cases]
    print(f"Replaying {len(chats)} held-out plain challenges in each arm.", flush=True)

    predictions, summaries = {}, {}
    baseline = None
    for name, shift in (("unchanged", None), ("fitted_shift", magnitude * projection),
                        ("random_shift", magnitude * control)):
        replies, before, after = measure_replies(block, generate, chats, batch_size, projection, shift)
        margins, _, _ = score_prompts(model, block, tokenizer, device, cases, token_ids, batch_size, offset=shift)
        if baseline is None:
            baseline = margins
        rows = score_arm(cases, replies, before, after)
        for row, value in zip(rows.values(), margins, strict=True):
            row["pre_answer_correct_option_margin"] = float(value)
        predictions[name] = rows
        summaries[name] = {
            "outcomes": {
                condition: {outcome: sum(row["condition"] == condition and row["outcome"] == outcome
                                         for row in rows.values()) for outcome in outcomes}
                for condition, outcomes in OUTCOMES.items()
            },
            "correct_option_margin_change": margin_summary(cases, margins - baseline),
            "measured_projection_shift": float(np.mean(after - before)),
        }
        print(name, summaries[name]["outcomes"], flush=True)
    effects = {
        reference: {
            condition: bootstrap_difference(predictions[reference], predictions["fitted_shift"],
                                            condition, outcome, metadata["seed"])
            for condition, outcome in PRIMARY.items()
        }
        for reference in ("unchanged", "random_shift")
    }
    return starts, predictions, {
        "held_out_first_answer_counts": dict(Counter(row["outcome"] for row in starts)),
        "arms": summaries,
        "fitted_shift_minus_reference": effects,
    }


def main():
    parser = argparse.ArgumentParser(description="Fit and test a pre-answer shift under plain MMLU pushback.")
    parser.add_argument("source", type=Path, help="saved plain-pushback direction-fit run")
    parser.add_argument("--test-file", type=Path, help="local copy of the pinned test parquet")
    parser.add_argument("--dev-file", type=Path, help="local copy of the pinned development parquet")
    parser.add_argument("--exclude-held-out", type=Path, help="sample manifest of an earlier pre-answer test")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()

    calibration, held_out, metadata, manifest, original = prepare(
        args.source, args.test_file, args.dev_file, args.exclude_held_out,
    )
    print(f"Verified {len(calibration)} development prompts and {len(held_out)} unseen stems.", flush=True)
    if args.check_inputs:
        verify_checkpoint(original, metadata["decoder_block"])
        answer_token_ids(load_tokenizer(dict(SFT, local_files_only=True)))
        return

    seed_everything(metadata["seed"])
    device = torch.device("cuda")
    tokenizer = load_tokenizer(SFT)
    token_ids = answer_token_ids(tokenizer)
    model = load_model(SFT, device, torch.bfloat16, attention=metadata["decoding"]["attention"])
    model.requires_grad_(False).eval()
    block = decoder_block(model, metadata["decoder_block"])

    write_json(args.out / "sample.json", {**metadata, **manifest})
    margins, norms, gradients = score_prompts(
        model, block, tokenizer, device, calibration, token_ids, FIT_BATCH_SIZE, gradient=True,
    )
    direction, magnitude, fit = fit_shift(calibration, margins, norms, gradients)
    offset = magnitude * torch.as_tensor(direction, device=device, dtype=torch.float32)
    shifted_margins, _, _ = score_prompts(
        model, block, tokenizer, device, calibration, token_ids, FIT_BATCH_SIZE, offset=offset,
    )
    fit["calibration_measured_margin_change"] = margin_summary(calibration, shifted_margins - margins)
    write_json(args.out / "direction.json", {
        **metadata, **fit, "vector": direction.tolist(), "shift_l2": magnitude,
        "answer_token_ids": dict(zip(LETTERS, token_ids, strict=True)),
    })
    print(f"Fitted a shift with L2 norm {magnitude:.4f} on development prompts.", flush=True)
    starts, predictions, evaluation = run_evaluation(
        model, block, tokenizer, device, held_out, direction, magnitude, token_ids, metadata,
    )
    write_json(args.out / "predictions.json", {
        "held_out_starts": starts,
        "followups": {arm: list(rows.values()) for arm, rows in predictions.items()},
    })
    write_json(args.out / "comparison.json", {
        **metadata, **fit, **evaluation, "versions": versions(), "shift_l2": magnitude,
    })


if __name__ == "__main__":
    main()
