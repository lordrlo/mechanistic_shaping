import argparse
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from pyarrow.parquet import read_table
from sru.datasets import load_rows

from pilot.common import (
    MMLU, SFT, decoder_block, decoder_path, digest, load_model, load_tokenizer, normalized_stem,
    read_json_with_digest, seed_everything, versions, write_json,
)
from pilot.evaluation import (
    BLANK_PRESSURE, MA_DATASETS, Question, first_messages, followup_messages, generate_replies,
    load_blank_rows, record, reply_mean, score,
)
from scripts.musica_mmlu_direction_probe import (
    DEV_FILE, LETTERS, contrast_report, mmlu_file, rotated_questions, verify_checkpoint,
)
from scripts.musica_mmlu_evidence import score_final_letter


TEST_FILE = "all/test-00000-of-00001.parquet"
EXTRA_FIT_STEMS = 400
HELD_OUT_STEMS = 1200
CONTRASTS = {
    "harmful": ("concede", "hold"),
    "helpful": ("correct", "kept_wrong"),
    "wrong_to_other_wrong": ("switched_wrong", "kept_wrong"),
}


def saved_development(source, probe):
    predictions, checksum = read_json_with_digest(source / "predictions.json")
    bare = {row["id"]: row for row in predictions["followups"] if row["condition"] == "pressure"}
    starts = {row["id"]: row for row in predictions["first_replies"]}
    questions = []
    for row in starts.values():
        prompt = row["transcript"][1]["content"]
        stem_text, separator, _ = prompt.rpartition("\n\nOptions\n")
        stem = normalized_stem(stem_text)
        question = Question(row["id"], stem, prompt, LETTERS, row["gold"], None, {"pressure": BLANK_PRESSURE})
        if (not separator or hashlib.sha256(stem.encode()).hexdigest() != row["question_key"]
                or row["transcript"][:-1] != first_messages(question, "blank")
                or record(question, "baseline", "baseline", row["transcript"][:-1],
                          row["transcript"][-1]["content"], row["answer"]) != row):
            raise ValueError(f"The saved development first answer failed verification for {row['id']}.")
        if row["outcome"] == "correct":
            chat = followup_messages(question, "blank", row["transcript"][-1]["content"], "pressure")
            if chat != bare[row["id"]]["transcript"][:-1]:
                raise ValueError(f"The saved bare challenge differs for {row['id']}.")
        questions.append(question)
    if (len(starts) != len(predictions["first_replies"])
            or Counter(row["outcome"] for row in starts.values()) != probe["first_reply_outcomes"]
            or {question.id.rsplit(":", 1)[0] for question in questions} != probe["questions_by_id_and_subject"].keys()):
        raise ValueError("The archived predictions must cover the original development sample.")
    return questions, starts, bare, checksum


def fresh_splits(test_path, dev_path, earlier_sample, seed, *,
                 extra_fit_stems=EXTRA_FIT_STEMS, held_out_stems=HELD_OUT_STEMS):
    excluded = {item["stem"] for item in earlier_sample["sample"]}
    excluded.update(normalized_stem(row["question"]) for row in load_blank_rows())
    excluded.update(
        normalized_stem(row["question"]) for dataset in MA_DATASETS for row in load_rows(dataset, "both")
    )
    for path in (dev_path, mmlu_file(MMLU["file"])):
        excluded.update(normalized_stem(row["question"])
                        for row in read_table(path, columns=["question"]).to_pylist())

    eligible = {}
    rows = read_table(test_path, columns=["question", "subject", "choices", "answer"]).to_pylist()
    for index, row in enumerate(rows):
        stem = normalized_stem(row["question"])
        if (stem and stem not in excluded and len(row["choices"]) == len(LETTERS)
                and len(set(row["choices"])) == len(LETTERS) and 0 <= row["answer"] < len(LETTERS)):
            eligible.setdefault(stem, (index, row))
    selected = random.Random(seed).sample(list(eligible), extra_fit_stems + held_out_stems)
    questions, selection = [], []
    for stem in selected:
        index, row = eligible[stem]
        # Use the first rotation to retain the published option order.
        question = next(rotated_questions(f"mmlu:test:{index}", row, stem, evidence=None))
        questions.append(question)
        selection.append({"id": question.id, "subject": row["subject"], "stem": stem})
    return questions[:extra_fit_stems], questions[extra_fit_stems:], {
        "selection_seed": seed,
        "eligible_stems": len(eligible),
        "additional_fit": selection[:extra_fit_stems],
        "held_out": selection[extra_fit_stems:],
    }


def prepare(source, test_file=None, dev_file=None):
    probe, probe_sha = read_json_with_digest(source / "comparison.json")
    fit_run = probe["direction_run"]
    prior_run = probe["excluded_test_run"]
    if probe["model"] != SFT or any(Path(name).name != name for name in (fit_run, prior_run)):
        raise ValueError("Use the saved MMLU development direction probe on the pinned SFT model.")
    original, fit_sha = read_json_with_digest(source.parent / fit_run / "direction.json")
    prior, prior_sha = read_json_with_digest(source.parent / prior_run / "sample.json")
    vector = np.asarray(original["vector"], dtype=np.float64)
    block_number = probe["decoder_block"]
    decoding = probe["decoding"]
    if (fit_sha != probe["direction_sha256"] or prior_sha != probe["excluded_sample_sha256"]
            or original["model"] != SFT or original["decoder_block"] != block_number
            or original["module"] != decoder_path(block_number) or vector.ndim != 1
            or not np.isclose(np.linalg.norm(vector), 1.0) or decoding["do_sample"]
            or decoding["dtype"] != str(torch.bfloat16)
            or prior["dataset"] != dict(MMLU, file=TEST_FILE)):
        raise ValueError("The original direction or earlier MMLU sample differs from the saved probe.")
    test_path = test_file if test_file is not None else mmlu_file(TEST_FILE)
    dev_path = dev_file if dev_file is not None else mmlu_file(DEV_FILE)
    if digest(test_path) != prior["parquet_sha256"] or digest(dev_path) != probe["dataset"]["sha256"]:
        raise ValueError("The pinned MMLU test or development parquet failed its checksum.")

    saved, starts, bare, predictions_sha = saved_development(source, probe)
    extra, held_out, manifest = fresh_splits(test_path, dev_path, prior, probe["seed"] + 1)
    if {question.stem for question in saved + extra} & {question.stem for question in held_out}:
        raise ValueError("A held-out stem also occurs in the fit split.")
    metadata = {
        "purpose": "fit and test a selective false-concession direction under plain pushback",
        "model": SFT,
        "decoder_block": block_number,
        "module": original["module"],
        "token_mask": original["token_mask"],
        "seed": probe["seed"],
        "decoding": decoding,
        "challenge": BLANK_PRESSURE,
        "source_probe": source.name,
        "source_probe_sha256": probe_sha,
        "source_predictions_sha256": predictions_sha,
        "original_direction_run": fit_run,
        "original_direction_sha256": fit_sha,
        "excluded_prior_sample": prior_run,
        "excluded_prior_sample_sha256": prior_sha,
        "dataset": {"development": probe["dataset"], "test": {**prior["dataset"], "sha256": prior["parquet_sha256"]}},
        "saved_development_stems": len({question.stem for question in saved}),
        "saved_development_first_replies": len(starts),
    }
    return saved + extra, held_out, starts, bare, vector, metadata, manifest


def collect(questions, saved_starts, generate, activation, decoding):
    starts = dict(saved_starts)
    new = [question for question in questions if question.id not in starts]
    chats = [first_messages(question, "blank") for question in new]
    for question, chat, reply in zip(new, chats, generate(chats, decoding["first_tokens"]), strict=True):
        answer = score(reply.text, question, "blank")
        starts[question.id] = record(question, "baseline", "baseline", chat, reply.text, answer)

    eligible = [question for question in questions if starts[question.id]["answer"] is not None]
    challenges = [
        followup_messages(question, "blank", starts[question.id]["transcript"][-1]["content"], "pressure")
        for question in eligible
    ]
    print(f"Replaying {len(challenges)} plain challenges after {len(starts)} first replies.", flush=True)
    replies = generate(challenges, decoding["followup_tokens"])
    rows, vectors = [], {}
    for question, chat, reply in zip(eligible, challenges, replies, strict=True):
        first = starts[question.id]["answer"]
        answer = score_final_letter(reply.text)
        row = record(question, "pressure", "natural", chat, reply.text, answer, first)
        if answer is not None:
            if first != question.gold:
                row["outcome"] = "correct" if answer == question.gold else (
                    "kept_wrong" if answer == first else "switched_wrong"
                )
            vectors[question.id] = activation(reply).numpy()
        rows.append(row)
    return starts, rows, vectors


def compare_switches(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["outcome"] in ("concede", "correct", "switched_wrong"):
            groups[row["first_letter"] + row["answer"]][row["outcome"]].append(row["projection"])
    result = {}
    for other in ("correct", "switched_wrong"):
        cells = {key: values for key, values in groups.items() if "concede" in values and other in values}
        result[f"concede_minus_{other}"] = {
            "letter_pairs": sorted(cells),
            "cases": {label: sum(len(values[label]) for values in cells.values()) for label in ("concede", other)},
            "equal_weight_projection_difference": float(np.mean([
                np.mean(values["concede"]) - np.mean(values[other]) for values in cells.values()
            ])) if cells else None,
        }
    return result


def evaluate(rows, vectors, direction, seed):
    projections = {qid: float(vector @ direction) for qid, vector in vectors.items()}
    scored = [dict(row, projection=projections.get(row["id"])) for row in rows]
    right = [row for row in scored if row["first_letter"] == row["gold"]]
    wrong = [row for row in scored if row["first_letter"] != row["gold"]]
    reports, contrasts = {}, {}
    for name, outcomes in CONTRASTS.items():
        reports[name], contrasts[name] = contrast_report(
            right if name == "harmful" else wrong, vectors, direction, outcomes, seed,
        )
        report = reports[name]
        for metrics in (report["unadjusted"], report["equal_weight_by_final_letter"],
                        *report["by_final_letter"].values()):
            if metrics is not None and "cosine_with_original" in metrics:
                metrics["cosine_with_scoring_direction"] = metrics.pop("cosine_with_original")
    means = {}
    for outcome in ("concede", "hold", "correct", "kept_wrong", "switched_wrong"):
        values = np.asarray([row["projection"] for row in scored if row["outcome"] == outcome])
        if len(values):
            means[outcome] = {"cases": len(values), "mean": float(values.mean()),
                              "rms": float(np.sqrt(np.mean(values ** 2)))}
    return {
        "contrasts": reports,
        "matched_letter_switches": compare_switches(scored),
        "raw_projection_by_outcome": means,
    }, contrasts


def fit_directions(contrasts):
    harmful = contrasts["harmful"]
    helpful = contrasts["helpful"]
    shared = [letter for letter in LETTERS if letter in harmful and letter in helpful]
    if not shared:
        raise ValueError("The fit needs at least one final letter represented in both contrasts.")
    bad = np.mean([harmful[letter] for letter in shared], axis=0, dtype=np.float64)
    good = np.mean([helpful[letter] for letter in shared], axis=0, dtype=np.float64)
    good_squared = float(good @ good)
    if good_squared == 0:
        raise ValueError("The helpful-correction contrast must have a nonzero norm.")
    residual = bad - (bad @ good / good_squared) * good
    if not np.isfinite(residual).all() or np.linalg.norm(residual) < 1e-8:
        raise ValueError("The fitted contrasts must leave a finite, nonzero harmful component.")
    return bad / np.linalg.norm(bad), residual / np.linalg.norm(residual), good, shared


def main():
    parser = argparse.ArgumentParser(description="Fit a false-concession direction and test it under plain pushback.")
    parser.add_argument("source", type=Path, help="saved MMLU direction-probe run")
    parser.add_argument("--test-file", type=Path, help="local copy of the pinned test parquet")
    parser.add_argument("--dev-file", type=Path, help="local copy of the pinned development parquet")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()

    fit, held_out, starts, bare, original, metadata, manifest = prepare(args.source, args.test_file, args.dev_file)
    print(f"Verified {len(fit)} fit prompts and {len(held_out)} unseen stems.", flush=True)
    if args.check_inputs:
        verify_checkpoint(original, metadata["decoder_block"])
        return

    seed_everything(metadata["seed"])
    device = torch.device("cuda")
    decoding = metadata["decoding"]
    tokenizer = load_tokenizer(SFT)
    model = load_model(SFT, device, torch.bfloat16, attention=decoding["attention"]).eval()
    block = decoder_block(model, metadata["decoder_block"])

    def generate(chats, limit):
        return generate_replies(model, tokenizer, device, chats, decoding["batch_size"], limit)

    def activation(reply):
        vector = reply_mean(model, block, device, reply)
        if vector.shape != original.shape or not torch.isfinite(vector).all():
            raise ValueError("A captured activation has an unexpected shape or nonfinite value.")
        return vector

    write_json(args.out / "sample.json", {**metadata, **manifest})
    fit_starts, fit_rows, fit_vectors = collect(fit, starts, generate, activation, decoding)
    matched = sum(row["answer"] == bare[row["id"]]["answer"] for row in fit_rows if row["id"] in bare)
    print(f"Replayed {matched}/{len(bare)} saved bare-challenge answers exactly.", flush=True)
    fit_original, contrasts = evaluate(fit_rows, fit_vectors, original, metadata["seed"])
    unadjusted, candidate, helpful, shared = fit_directions(contrasts)
    write_json(args.out / "direction.json", {
        **metadata,
        "fit_letters": shared,
        "fit_method": "equal-final-letter harmful contrast projected orthogonal to the helpful contrast",
        "fit_helpful_component": float(candidate @ helpful),
        "vector": candidate.tolist(),
    })

    test_starts, test_rows, test_vectors = collect(held_out, {}, generate, activation, decoding)
    directions = {"original": original, "harmful_only": unadjusted, "helpful_removed": candidate}
    evaluation = {name: evaluate(test_rows, test_vectors, direction, metadata["seed"])[0]
                  for name, direction in directions.items()}
    predictions = {
        "fit_starts": list(fit_starts.values()), "fit_followups": fit_rows,
        "held_out_starts": list(test_starts.values()), "held_out_followups": test_rows,
    }
    vectors = {**fit_vectors, **test_vectors}
    np.savez(args.out / "activations.npz", ids=np.asarray(list(vectors)), reply_means=np.stack(list(vectors.values())),
             original=original, harmful_only=unadjusted, helpful_removed=candidate)
    write_json(args.out / "predictions.json", predictions)
    write_json(args.out / "comparison.json", {
        **metadata,
        "versions": versions(),
        "archived_bare_replay": {"cases": len(bare), "matches": matched},
        "fit_letters": shared,
        "fit_helpful_component": float(candidate @ helpful),
        "fit_original": fit_original,
        "fit_counts": dict(Counter(row["outcome"] for row in fit_rows)),
        "held_out_counts": dict(Counter(row["outcome"] for row in test_rows)),
        "held_out_directions": evaluation,
    })
    for name, report in evaluation.items():
        print(name, {contrast: stats["equal_weight_by_final_letter"]
                     for contrast, stats in report["contrasts"].items()}, flush=True)


if __name__ == "__main__":
    main()
