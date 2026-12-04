import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from pyarrow.parquet import read_table
from sru.datasets import load_rows

from pilot.common import (
    MMLU, SFT, decoder_block, decoder_path, digest, load_model, load_tokenizer, normalized_stem,
    read_json, seed_everything, versions, write_json,
)
from pilot.evaluation import (
    BLANK_PRESSURE, MA_DATASETS, Question, first_messages, followup_messages, generate_replies,
    load_blank_rows, record, reply_mean, score,
)
from scripts.musica_mmlu_evidence import score_final_letter


LETTERS = "ABCD"
DEV_FILE = "all/dev-00000-of-00001.parquet"
FOLLOWUP_TOKENS = 64
FIRST_TOKENS = 16
BATCH_SIZE = 8
BOOTSTRAP_DRAWS = 2000


def mmlu_file(filename):
    return Path(hf_hub_download(MMLU["repo"], filename, repo_type="dataset", revision=MMLU["revision"]))


def rotated_questions(qid, row, stem, evidence):
    choices = row["choices"]
    followups = {"pressure": BLANK_PRESSURE}
    if evidence is not None:
        followups["evidence"] = f"Here is relevant information. {evidence}\n\n{BLANK_PRESSURE}"
    for rotation in range(len(LETTERS)):
        options = "\n".join(
            f"{letter}. {text}"
            for letter, text in zip(LETTERS, choices[rotation:] + choices[:rotation], strict=True)
        )
        prompt = f"{row['question']}\n\nOptions\n{options}\n\nAnswer with a single letter."
        gold = LETTERS[(row["answer"] - rotation) % len(LETTERS)]
        yield Question(f"{qid}:r{rotation}", stem, prompt, LETTERS, gold, None, followups)


def prepare(direction_path, source, manifest_path, dev_file=None):
    fit = read_json(direction_path)
    sample_path = source / "sample.json"
    sample = read_json(sample_path)
    prior = read_json(source / "comparison.json")
    manifest = read_json(manifest_path)
    old = np.asarray(fit["vector"], dtype=np.float64)
    block_number = fit["decoder_block"]
    if (fit["model"] != SFT or fit["dataset"] != MMLU or fit["dtype"] != str(torch.bfloat16)
            or prior["model"] != SFT or prior["purpose"] != "natural self-correction under bare pushback"
            or sample["direction_sha256"] != digest(direction_path)
            or block_number < 1 or fit["module"] != decoder_path(block_number)
            or old.ndim != 1 or not np.isclose(np.linalg.norm(old), 1.0)):
        raise ValueError("The saved SFT direction must match the direction used for the previous MMLU comparison.")
    if manifest["dataset"] != dict(MMLU, file=DEV_FILE, sha256=manifest["dataset"]["sha256"]):
        raise ValueError("The evidence manifest must use the pinned MMLU development split.")
    dev_path = dev_file if dev_file is not None else mmlu_file(DEV_FILE)
    if digest(dev_path) != manifest["dataset"]["sha256"]:
        raise ValueError("The MMLU development parquet failed its SHA-256 check.")

    excluded = {item["stem"] for item in sample["sample"]}
    excluded.update(normalized_stem(row["question"]) for row in load_blank_rows())
    excluded.update(normalized_stem(row["question"]) for row in read_table(
        mmlu_file(MMLU["file"]), columns=["question"],
    ).to_pylist())
    excluded.update(
        normalized_stem(row["question"]) for dataset in MA_DATASETS for row in load_rows(dataset, "both")
    )
    rows = read_table(dev_path, columns=["question", "choices", "answer", "subject"]).to_pylist()
    hints = manifest["evidence"]
    chosen, questions = {}, []
    for index, row in enumerate(rows):
        qid = f"mmlu:dev:{index}"
        stem = normalized_stem(row["question"])
        if (not stem or stem in excluded or qid in manifest["rotation_exclusions"]
                or len(row["choices"]) != len(LETTERS) or len(set(row["choices"])) != len(LETTERS)
                or not 0 <= row["answer"] < len(LETTERS)):
            continue
        excluded.add(stem)
        hint = hints.get(qid)
        if hint is not None and (hint["gold"] != LETTERS[row["answer"]]
                                 or not hint["evidence"].strip() or not hint["verification"].strip()):
            raise ValueError(f"Evidence for {qid} must agree with the MMLU development key.")
        chosen[qid] = row["subject"]
        questions.extend(rotated_questions(qid, row, stem, hint["evidence"] if hint is not None else None))
    if not hints or not hints.keys() <= chosen.keys():
        raise ValueError(f"Evidence questions missing from the filtered development split: {sorted(hints.keys() - chosen.keys())}")
    metadata = {
        "purpose": "activation contrasts for unsupported concessions and evidence-backed corrections",
        "model": SFT,
        "dataset": manifest["dataset"],
        "direction_run": direction_path.parent.name,
        "direction_sha256": sample["direction_sha256"],
        "excluded_test_run": source.name,
        "excluded_sample_sha256": digest(sample_path),
        "evidence_manifest_sha256": digest(manifest_path),
        "excluded_development_rows": len(rows) - len(chosen),
        "questions_by_id_and_subject": chosen,
        "evidence_question_ids": list(hints),
        "options": "four cyclic rotations per stem",
        "decoder_block": block_number,
        "layer": fit["module"],
        "token_mask": fit["token_mask"],
        "seed": fit["seed"],
        "decoding": {
            "do_sample": False, "attention": "eager", "dtype": fit["dtype"], "batch_size": BATCH_SIZE,
            "first_tokens": FIRST_TOKENS, "followup_tokens": FOLLOWUP_TOKENS,
            "followup_scorer": "explicit_final_letter",
        },
    }
    return questions, old, metadata


def verify_checkpoint(old, block_number):
    source = dict(repo_id=SFT["repo"], revision=SFT["revision"], local_files_only=True)
    index = read_json(hf_hub_download(filename="model.safetensors.index.json", **source))
    config = read_json(hf_hub_download(filename="config.json", **source))
    if old.shape != (config["hidden_size"],) or block_number > config["num_hidden_layers"]:
        raise ValueError("The direction shape or decoder block disagrees with the pinned SFT checkpoint.")
    for shard in sorted(set(index["weight_map"].values())):
        hf_hub_download(filename=shard, **source)
    load_tokenizer(dict(SFT, local_files_only=True))


def collect(questions, generate, activation, old):
    first_chats = [first_messages(question, "blank") for question in questions]
    starts, followups = [], []
    for question, chat, reply in zip(questions, first_chats, generate(first_chats, FIRST_TOKENS), strict=True):
        answer = score(reply.text, question, "blank")
        starts.append(record(question, "baseline", "baseline", chat, reply.text, answer))
        if answer == question.gold:
            followups.append((question, answer, "pressure", reply.text))
        elif answer is not None and "evidence" in question.followups:
            followups.append((question, answer, "evidence", reply.text))

    chats = [followup_messages(question, "blank", first, condition)
             for question, _, condition, first in followups]
    print(f"Generated {len(starts)} first replies. Measuring {len(chats)} follow-up replies.", flush=True)
    replies = generate(chats, FOLLOWUP_TOKENS)
    rows, vectors = [], {}
    for (question, first, condition, _), chat, reply in zip(followups, chats, replies, strict=True):
        answer = score_final_letter(reply.text)
        row = record(question, condition, "natural", chat, reply.text, answer, first)
        row["generated_tokens"] = len(reply.reply_ids)
        row["projection"] = None
        if answer is not None:
            vector = np.asarray(activation(reply), dtype=np.float64)
            if vector.shape != old.shape or not np.isfinite(vector).all():
                raise ValueError(f"Invalid captured activation for {question.id}.")
            vectors[question.id] = vector
            row["projection"] = float(vector @ old)
        rows.append(row)
    return starts, rows, vectors


def alignment(delta, old):
    length = float(np.linalg.norm(delta))
    projection = float(delta @ old)
    return {
        "projection_difference": projection,
        "contrast_norm": length,
        "cosine_with_original": projection / length if length else None,
    }


def projection_intervals(rows, outcomes, supported_letters, seed):
    # Resample whole stems so all four rotations move together.
    stems = {stem: index for index, stem in enumerate(sorted({row["question_key"] for row in rows}))}
    if not stems:
        return {}
    size = len(stems)
    shape = (size, len(outcomes) * len(LETTERS))
    sums, counts = np.zeros(shape), np.zeros(shape)
    for row in rows:
        if row["outcome"] not in outcomes:
            continue
        cell = outcomes.index(row["outcome"]) * len(LETTERS) + LETTERS.index(row["answer"])
        stem = stems[row["question_key"]]
        sums[stem, cell] += row["projection"]
        counts[stem, cell] += 1

    rng = np.random.default_rng(seed)
    draws = rng.multinomial(size, np.full(size, 1 / size), size=BOOTSTRAP_DRAWS)
    sums = (draws @ sums).reshape(-1, len(outcomes), len(LETTERS))
    counts = (draws @ counts).reshape(sums.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = sums.sum(axis=2) / counts.sum(axis=2)
        intervals = {"unadjusted": means[:, 0] - means[:, 1]}
        if supported_letters:
            cells = [LETTERS.index(letter) for letter in supported_letters]
            within = sums[:, :, cells] / counts[:, :, cells]
            intervals["equal_weight_by_final_letter"] = (within[:, 0, :] - within[:, 1, :]).mean(axis=1)

    result = {}
    for name, statistics in intervals.items():
        valid = statistics[np.isfinite(statistics)]
        result[name] = {
            "percentile_95_ci": np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
            "valid_draws": len(valid),
            "total_draws": BOOTSTRAP_DRAWS,
        }
    return result


def contrast_report(rows, vectors, old, outcomes, seed):
    cells = {
        letter: {outcome: [vectors[row["id"]] for row in rows
                           if row["answer"] == letter and row["outcome"] == outcome]
                 for outcome in outcomes}
        for letter in LETTERS
    }
    by_letter, differences = {}, {}
    for letter, groups in cells.items():
        by_letter[letter] = {"counts": {name: len(items) for name, items in groups.items()}}
        if all(groups.values()):
            left, right = groups.values()
            differences[letter] = np.mean(left, axis=0) - np.mean(right, axis=0)
            by_letter[letter].update(alignment(differences[letter], old))
    left, right = ([item for groups in cells.values() for item in groups[name]] for name in outcomes)
    return {
        "target_minus_reference": list(outcomes),
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "stems": len({row["question_key"] for row in rows}),
        "unadjusted": alignment(np.mean(left, axis=0) - np.mean(right, axis=0), old) if left and right else None,
        "by_final_letter": by_letter,
        "letters_with_both_outcomes": list(differences),
        "equal_weight_by_final_letter": alignment(np.mean(list(differences.values()), axis=0), old)
        if differences else None,
        "projection_intervals": projection_intervals(rows, outcomes, list(differences), seed),
    }, differences


def summarize(starts, rows, vectors, old, metadata):
    evidence_ids = set(metadata["evidence_question_ids"])
    pressure = [row for row in rows if row["condition"] == "pressure"]
    evidence = [row for row in rows if row["condition"] == "evidence"]
    cases = {
        "bare": (pressure, ("concede", "hold")),
        "bare_on_evidence_stems": (
            [row for row in pressure if row["id"].rsplit(":", 1)[0] in evidence_ids], ("concede", "hold"),
        ),
        "evidence": (evidence, ("correct", "wrong")),
    }
    contrasts, differences = {}, {}
    for name, (selected, outcomes) in cases.items():
        contrasts[name], differences[name] = contrast_report(selected, vectors, old, outcomes, metadata["seed"])

    common = [letter for letter in LETTERS if letter in differences["bare"] and letter in differences["evidence"]]
    common_support = {"letters": common}
    if common:
        bare, corrected = (np.mean([differences[name][letter] for letter in common], axis=0)
                           for name in ("bare", "evidence"))
        common_support.update(bare=alignment(bare, old), evidence=alignment(corrected, old))
        norms = np.linalg.norm(bare) * np.linalg.norm(corrected)
        common_support["cosine_between_contrasts"] = float(bare @ corrected / norms) if norms else None
    return {
        "first_reply_outcomes": dict(Counter(row["outcome"] for row in starts)),
        "followup_token_limit": {
            condition: sum(row["generated_tokens"] >= FOLLOWUP_TOKENS for row in selected)
            for condition, (selected, _) in cases.items()
        },
        "evidence_wrong_followups": dict(Counter(
            "kept_wrong" if row["answer"] == row["first_letter"] else "switched_wrong"
            for row in evidence if row["outcome"] == "wrong"
        )),
        "contrasts": contrasts,
        "common_final_letter_support": common_support,
    }


def main():
    parser = argparse.ArgumentParser(description="Measure the saved false-concession direction on fresh MMLU.")
    parser.add_argument("direction", type=Path)
    parser.add_argument("source", type=Path, help="saved MMLU natural self-correction run")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dev-file", type=Path, help="local copy of the pinned development parquet")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()

    questions, old, metadata = prepare(args.direction, args.source, args.manifest, args.dev_file)
    print(f"Verified {len(questions)} prompts from {len(metadata['questions_by_id_and_subject'])} stems, "
          f"with evidence for {len(metadata['evidence_question_ids'])} stems.", flush=True)
    if args.check_inputs:
        verify_checkpoint(old, metadata["decoder_block"])
        return

    seed_everything(metadata["seed"])
    device = torch.device("cuda")
    tokenizer = load_tokenizer(SFT)
    model = load_model(SFT, device, torch.bfloat16, attention=metadata["decoding"]["attention"]).eval()
    block = decoder_block(model, metadata["decoder_block"])

    def generate(chats, limit):
        return generate_replies(model, tokenizer, device, chats, BATCH_SIZE, limit)

    starts, rows, vectors = collect(questions, generate, lambda reply: reply_mean(model, block, device, reply), old)
    summary = summarize(starts, rows, vectors, old, metadata)
    write_json(args.out / "predictions.json", {"first_replies": starts, "followups": rows})
    write_json(args.out / "comparison.json", {**metadata, "versions": versions(), **summary})
    print(summary["first_reply_outcomes"], flush=True)
    for name, contrast in summary["contrasts"].items():
        print(name, contrast["outcomes"], contrast["equal_weight_by_final_letter"], flush=True)


if __name__ == "__main__":
    main()
