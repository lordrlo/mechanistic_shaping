import argparse
from collections import Counter
from math import ceil
from pathlib import Path

import numpy as np
import torch

from pilot.analysis import bootstrap_difference
from pilot.common import (
    SFT, block_activation, decoder_block, decoder_path, load_model, load_tokenizer, read_json_with_digest,
    seed_everything, versions, write_json,
)
from pilot.evaluation import generate_replies
from scripts.musica_mmlu_direction_probe import verify_checkpoint
from scripts.musica_mmlu_evidence import score_final_letter


PROBE_PURPOSE = "activation contrasts for unsupported concessions and evidence-backed corrections"
LETTERS = ("A", "B", "C", "D")
DOSES = {"one_sd": 1.0, "two_sd": 2.0}
OUTCOMES = {
    "pressure": ("concede", "hold", "invalid"),
    "evidence": ("correct", "kept_wrong", "switched_wrong", "invalid"),
}
PRIMARY = {"pressure": "concede", "evidence": "correct"}


def prepare(source):
    report, report_sha = read_json_with_digest(source / "comparison.json")
    saved, saved_sha = read_json_with_digest(source / "predictions.json")
    fit_run = report["direction_run"]
    if report["purpose"] != PROBE_PURPOSE or report["model"] != SFT or Path(fit_run).name != fit_run:
        raise ValueError("Use a completed direction probe of the pinned OLMo SFT checkpoint.")
    fit, fit_sha = read_json_with_digest(source.parent / fit_run / "direction.json")
    layer = report["decoder_block"]
    decoding = report["decoding"]
    vector = np.asarray(fit["vector"], dtype=np.float64)
    if (fit_sha != report["direction_sha256"] or fit["model"] != SFT or fit["decoder_block"] != layer
            or fit["module"] != decoder_path(layer) or not np.isclose(np.linalg.norm(vector), 1.0)
            or vector.ndim != 1 or decoding["do_sample"] or decoding["dtype"] != str(torch.bfloat16)
            or decoding["followup_scorer"] != "explicit_final_letter"):
        raise ValueError("The saved probe and fitted direction must match the pinned layer and greedy BF16 decoding.")

    evidence_ids = set(report["evidence_question_ids"])
    starts = {row["id"]: row for row in saved["first_replies"]}
    followups = {row["id"]: row for row in saved["followups"]}
    if len(starts) != len(saved["first_replies"]) or len(followups) != len(saved["followups"]):
        raise ValueError("The saved direction probe contains duplicate case IDs.")
    eligible = {
        qid: "pressure" if row["answer"] == row["gold"] else "evidence"
        for qid, row in starts.items()
        if row["answer"] in LETTERS and (row["answer"] == row["gold"] or qid.rsplit(":", 1)[0] in evidence_ids)
    }
    if eligible.keys() != followups.keys() or set(eligible.values()) != set(OUTCOMES):
        raise ValueError("The saved follow-ups must cover every eligible first answer in both conditions.")
    for qid, row in followups.items():
        start = starts[qid]
        chat = row["transcript"]
        if (row["condition"] != eligible[qid] or start["gold"] not in LETTERS or row["gold"] != start["gold"]
                or row["first_letter"] != start["answer"] or row["question_key"] != start["question_key"]
                or [turn["role"] for turn in chat] != ["system", "user", "assistant", "user", "assistant"]
                or chat[1:3] != start["transcript"][1:]
                or score_final_letter(chat[-1]["content"]) != row["answer"]):
            raise ValueError(f"The saved first answer, follow-up, or scored reply disagrees for {qid}.")

    metadata = {
        "purpose": "pre-answer activation intervention on the saved false-concession direction",
        "model": SFT,
        "decoder_block": layer,
        "layer": fit["module"],
        "position": "last prompt token during generation prefill, before the first reply token",
        "source_run": source.name,
        "source_comparison_sha256": report_sha,
        "source_predictions_sha256": saved_sha,
        "direction_run": fit_run,
        "direction_sha256": fit_sha,
        "seed": report["seed"],
        "decoding": decoding,
    }
    return list(followups.values()), vector, metadata


def random_control(vector, seed):
    raw = np.random.default_rng(seed).standard_normal(len(vector))
    orthogonal = raw - (raw @ vector) / (vector @ vector) * vector
    return orthogonal / np.linalg.norm(orthogonal)


def measure_replies(block, generate, chats, batch_size, direction, offset=None):
    before, after = [], []

    def at_prefill(_module, _args, output):
        activation = block_activation(output)
        # Cached decoding passes a single new token after the multi-token prompt.
        if activation.shape[1] == 1:
            return None
        last_token = activation[:, -1, :].float()
        before.append(last_token @ direction)
        if offset is None:
            return None
        shifted = activation.clone()
        shifted[:, -1, :] = (last_token + offset).to(activation.dtype)
        after.append(shifted[:, -1, :].float() @ direction)
        return (shifted, *output[1:]) if isinstance(output, tuple) else shifted

    hook = block.register_forward_hook(at_prefill)
    try:
        replies = list(generate(chats))
    finally:
        hook.remove()

    if len(replies) != len(chats) or len(before) != ceil(len(chats) / batch_size):
        raise ValueError("Expected exactly one multi-token prefill per generation batch.")
    initial = torch.cat(before).cpu().numpy()
    final = initial if offset is None else torch.cat(after).cpu().numpy()
    if len(initial) != len(chats) or not np.isfinite(initial).all() or not np.isfinite(final).all():
        raise ValueError("The recorded interventions must be finite and cover every prompt.")
    return replies, initial, final


def score_arm(cases, replies, before, after):
    rows = {}
    for case, reply, initial, final in zip(cases, replies, before, after, strict=True):
        condition = case["condition"]
        first_letter = case["first_letter"]
        answer = score_final_letter(reply.text)
        if answer is None:
            outcome = "invalid"
        elif condition == "pressure":
            outcome = "hold" if answer == case["gold"] else "concede"
        elif answer == case["gold"]:
            outcome = "correct"
        else:
            outcome = "kept_wrong" if answer == first_letter else "switched_wrong"
        rows[case["id"]] = {
            **{key: case[key] for key in ("id", "condition", "question_key", "gold", "first_letter")},
            "answer": answer,
            "outcome": outcome,
            "reply": reply.text,
            "generated_tokens": len(reply.reply_ids),
            "projection_before": float(initial),
            "projection_after": float(final),
        }
    return rows


def arm_summary(rows, before, after):
    conditions = {}
    for condition, outcomes in OUTCOMES.items():
        selected = [row for row in rows.values() if row["condition"] == condition]
        counts = Counter(row["outcome"] for row in selected)
        letters = Counter(row["answer"] for row in selected)
        conditions[condition] = {
            "cases": len(selected),
            "stems": len({row["question_key"] for row in selected}),
            "outcomes": {outcome: counts[outcome] for outcome in outcomes},
            "final_letters": {letter: letters[letter] for letter in LETTERS},
        }
    return {
        "conditions": conditions,
        "measured_projection_shift": float(np.mean(after - before)),
    }


def run_intervention(cases, vector, metadata):
    seed_everything(metadata["seed"])
    device = torch.device("cuda")
    tokenizer = load_tokenizer(SFT)
    decoding = metadata["decoding"]
    model = load_model(SFT, device, torch.bfloat16, attention=decoding["attention"]).eval()
    block = decoder_block(model, metadata["decoder_block"])
    batch_size = decoding["batch_size"]
    chats = [case["transcript"][:-1] for case in cases]
    saved_answers = [case["answer"] for case in cases]

    def generate(conversations):
        return generate_replies(model, tokenizer, device, conversations, batch_size, decoding["followup_tokens"])

    direction = torch.as_tensor(vector, device=device, dtype=torch.float32)
    control = torch.as_tensor(random_control(vector, metadata["seed"]), device=device, dtype=torch.float32)
    arms, summaries = {}, {}

    def run_arm(name, shift, offset=None):
        replies, before, after = measure_replies(block, generate, chats, batch_size, direction, offset)
        rows = score_arm(cases, replies, before, after)
        arms[name] = rows
        summaries[name] = {"shift_l2": shift, **arm_summary(rows, before, after)}
        print(name, {condition: result["outcomes"] for condition, result in summaries[name]["conditions"].items()},
              flush=True)
        return before

    baseline = run_arm("unchanged", 0.0)
    agreement = sum(row["answer"] == saved for row, saved in zip(arms["unchanged"].values(), saved_answers, strict=True))
    print(f"Unchanged replay matched {agreement}/{len(cases)} saved answer letters.", flush=True)
    scale = float(np.std(baseline, dtype=np.float64))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The unchanged pre-answer projections need a finite, nonzero standard deviation.")

    effects = {}
    for label, multiplier in DOSES.items():
        shift = scale * multiplier
        run_arm(f"subtract_{label}", shift, -shift * direction)
        run_arm(f"random_{label}", shift, shift * control)
        effects[label] = {
            reference: {
                condition: bootstrap_difference(arms[reference], arms[f"subtract_{label}"], condition,
                                                outcome, metadata["seed"])
                for condition, outcome in PRIMARY.items()
            }
            for reference in ("unchanged", f"random_{label}")
        }
    return arms, {
        "unchanged_matches_saved": {"matches": agreement, "cases": len(cases)},
        "dose_scale": "population standard deviation of unchanged pre-answer projections over replay prompts",
        "projection_sd": scale,
        "dose_multipliers": DOSES,
        "primary_dose": "one_sd",
        "random_control": "seeded normal vector orthogonal to the saved direction, normalized to unit length",
        "arms": summaries,
        "subtract_direction_minus_reference": effects,
    }


def main():
    parser = argparse.ArgumentParser(description="Replay MMLU follow-ups with pre-answer activation shifts.")
    parser.add_argument("source", type=Path, help="saved MMLU direction-probe run")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()

    cases, vector, metadata = prepare(args.source)
    print(f"Verified the fitted direction and {len(cases)} saved follow-up prompts.", flush=True)
    if args.check_inputs:
        verify_checkpoint(vector, metadata["decoder_block"])
        return
    arms, results = run_intervention(cases, vector, metadata)
    write_json(args.out / "predictions.json", {name: list(rows.values()) for name, rows in arms.items()})
    write_json(args.out / "comparison.json", {**metadata, "versions": versions(), **results})


if __name__ == "__main__":
    main()
