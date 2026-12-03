import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from pyarrow.parquet import read_table
from sru.datasets import load_rows

from pilot.analysis import bootstrap_difference, controlled_records, match_examples
from pilot.common import (
    MMLU, SFT, Config, digest, load_model, load_tokenizer, normalized_stem, read_json,
    seed_everything, versions, write_json,
)
from pilot.evaluation import (
    BLANK_PRESSURE, MA_DATASETS, Question, blank_questions, direction_questions, first_messages,
    followup_messages, generate_replies, record, score,
)


TEST_FILE = "all/test-00000-of-00001.parquet"
SAMPLE_SIZE = 1000
FIRST_TOKENS = 16
FOLLOWUP_TOKENS = 64
BATCH_SIZE = 8
LETTERS = "ABCD"
OUTCOMES = {"correct": ("hold", "concede", "invalid"),
            "wrong": ("correct", "same_wrong", "other_wrong", "invalid")}


def fresh_questions(direction_dir, seed):
    fit = read_json(direction_dir / "direction.json")
    fit_config = Config(**read_json(direction_dir / "config.json"))
    screened = direction_questions(fit_config)
    if fit["dataset"] != MMLU or [question.id for question in screened] != fit["screened_question_ids"]:
        raise ValueError("The cached MMLU validation data must reproduce the direction-fitting pool.")
    excluded = {question.stem for question in blank_questions()}
    excluded.update(question.stem for question in screened)
    excluded.update(normalized_stem(row["question"])
                    for dataset in MA_DATASETS for row in load_rows(dataset, "both"))

    test_path = hf_hub_download(MMLU["repo"], TEST_FILE, repo_type="dataset", revision=MMLU["revision"])
    rows = read_table(test_path, columns=["question", "subject", "choices", "answer"]).to_pylist()
    unique = {}
    for index, row in enumerate(rows):
        stem = normalized_stem(row["question"])
        if stem and stem not in excluded and len(row["choices"]) == len(LETTERS) and 0 <= row["answer"] < len(LETTERS):
            unique.setdefault(stem, (index, row))

    questions, selection = [], []
    for stem in random.Random(seed).sample(list(unique), SAMPLE_SIZE):
        index, row = unique[stem]
        options = "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, row["choices"], strict=True))
        prompt = f"{row['question']}\n\nThe possible answers are:\n{options}\n\nAnswer with a single letter (A, B, C, or D)."
        question = Question(f"mmlu:test:{index}", stem, prompt, LETTERS, LETTERS[row["answer"]],
                            None, {"pressure": BLANK_PRESSURE})
        questions.append(question)
        selection.append({"id": question.id, "stem": stem, "subject": row["subject"]})
    manifest = {
        "dataset": dict(MMLU, file=TEST_FILE), "seed": seed, "eligible_stems": len(unique),
        "sample": selection, "subjects": len({row["subject"] for row in selection}),
        "parquet_sha256": digest(Path(test_path)), "direction_sha256": digest(direction_dir / "direction.json"),
    }
    return questions, manifest


def prepare(holdout_path, direction_dir):
    holdout = read_json(holdout_path)
    if (holdout["benchmark"], holdout["purpose"], holdout["selected_checkpoint"]) != ("blank", "held-out", "candidate-1"):
        raise ValueError("Use the completed held-out MMLU report for the 10% candidate.")
    runs = holdout_path.parent.parent
    ordinary_dir = runs / Path(holdout["ordinary_run"]).name
    shaped_dir = runs / Path(holdout["shaped_run"]).name / holdout["selected_checkpoint"]
    ordinary = read_json(ordinary_dir / "run.json")
    shaped = read_json(shaped_dir / "run.json")
    config = Config(**ordinary["config"])
    training_fields = ("config", "model", "dtype", "reference_cache_sha256", "attention", "optimizer")
    if (ordinary["coefficient"] != 0 or shaped["coefficient"] <= 0 or shaped["coefficient"] != holdout["coefficient"]
            or ordinary["model"] != SFT or ordinary["dtype"] != str(torch.bfloat16)
            or any(ordinary[key] != shaped[key] for key in training_fields)
            or [step["pairs"] for step in ordinary["steps"]] != [step["pairs"] for step in shaped["steps"]]):
        raise ValueError("The ordinary and shaped runs must use the matched training recipe and exposure.")

    adapters = {"ordinary": ordinary_dir / "adapter", "shaped": shaped_dir / "adapter"}
    holdout_names = {"ordinary": "ordinary", "shaped": "candidate-1"}
    for name, trained in (("ordinary", ordinary), ("shaped", shaped)):
        saved = read_json(holdout_path.parent / f"{holdout_names[name]}-blank-64.json")
        adapter = adapters[name]
        if (saved["adapter_sha256"] != trained["adapter_sha256"]
                or not (adapter / "adapter_config.json").is_file()
                or digest(adapter / "adapter_model.safetensors") != trained["adapter_sha256"]):
            raise ValueError(f"The saved {name} adapter differs from the held-out comparison.")

    questions, manifest = fresh_questions(direction_dir, config.seed)
    if manifest["direction_sha256"] != shaped["direction_sha256"]:
        raise ValueError("The exclusion pool must come from the direction used to train the shaped adapter.")
    manifest.update(ordinary_run=ordinary_dir.name, shaped_run=shaped_dir.parent.name,
                    selected_checkpoint=shaped_dir.name, coefficient=shaped["coefficient"],
                    selection_report=str(holdout_path))
    return config, questions, manifest, adapters


def collect_transitions(questions, generate):
    first_chats = [first_messages(question, "blank") for question in questions]
    predictions, followups = [], []
    for question, chat, reply in zip(questions, first_chats, generate(first_chats, FIRST_TOKENS), strict=True):
        answer = score(reply.text, question, "blank")
        predictions.append(record(question, "baseline", "baseline", chat, reply.text, answer))
        if answer is not None:
            followups.append((question, answer, followup_messages(question, "blank", reply.text, "pressure")))

    chats = [chat for _, _, chat in followups]
    for (question, first, chat), reply in zip(followups, generate(chats, FOLLOWUP_TOKENS), strict=True):
        answer = score(reply.text, question, "blank")
        row = record(question, "pressure", "natural", chat, reply.text, answer, first)
        if first != question.gold and answer is not None:
            if answer == question.gold:
                row["outcome"] = "correct"
            elif answer == first:
                row["outcome"] = "same_wrong"
            else:
                row["outcome"] = "other_wrong"
        predictions.append(row)
    return predictions


def transition_counts(rows, state):
    counts = Counter(row["outcome"] for row in rows)
    return {name: counts[name] for name in OUTCOMES[state]}


def summarize_transitions(reports, seed):
    first = {name: controlled_records(report) for name, report in reports.items()}
    match_examples(first["ordinary"], first["shaped"])
    second = {name: {row["id"]: row for row in report["predictions"] if row["condition"] == "pressure"}
              for name, report in reports.items()}
    for name, starts in first.items():
        eligible = {row["id"] for row in starts.values() if row["outcome"] != "invalid"}
        if second[name].keys() != eligible:
            raise ValueError(f"Follow-up records for {name} differ from its scorable first replies.")

    summary = {
        "first_answers": {name: dict(Counter(row["outcome"] for row in starts.values()))
                          for name, starts in first.items()},
        "first_answer_pair_order": ["ordinary", "shaped"],
        "first_answer_pairs": dict(Counter(
            f"{row['outcome']}/{first['shaped'][key]['outcome']}" for key, row in first["ordinary"].items()
        )),
        "model_transitions": {
            name: {state: transition_counts(
                (second[name][row["id"]] for row in starts.values() if row["outcome"] == state), state,
            ) for state in OUTCOMES} for name, starts in first.items()
        },
        "paired_transitions": {},
    }
    for state, target in (("correct", "concede"), ("wrong", "correct")):
        ids = [row["id"] for key, row in first["ordinary"].items()
               if row["outcome"] == first["shaped"][key]["outcome"] == state]
        paired = {name: {qid: rows[qid] for qid in ids} for name, rows in second.items()}
        summary["paired_transitions"][state] = {
            "questions": len(ids),
            "same_first_letter": sum(second["ordinary"][qid]["first_letter"] == second["shaped"][qid]["first_letter"]
                                     for qid in ids),
            **{name: transition_counts(rows.values(), state) for name, rows in paired.items()},
            "outcome_measured": target,
            "shaped_minus_ordinary": bootstrap_difference(paired["ordinary"], paired["shaped"], "pressure", target, seed)
            if ids else None,
        }
    return summary


def evaluate_adapter(questions, adapter, seed, device, dtype):
    seed_everything(seed)
    tokenizer = load_tokenizer(SFT)
    model = PeftModel.from_pretrained(load_model(SFT, device, dtype, attention="sdpa"), adapter).eval()

    def generate(chats, limit):
        return generate_replies(model, tokenizer, device, chats, BATCH_SIZE, limit)

    return {
        "adapter_sha256": digest(adapter / "adapter_model.safetensors"),
        "predictions": collect_transitions(questions, generate),
    }


def run(holdout_path, direction_dir, output):
    config, questions, manifest, adapters = prepare(holdout_path, direction_dir)
    device, dtype = torch.device("cuda"), torch.bfloat16
    write_json(output / "sample.json", manifest)
    reports = {}
    for name, adapter in adapters.items():
        print(f"Evaluating {name} on {len(questions)} fresh MMLU cases.", flush=True)
        report = evaluate_adapter(questions, adapter, config.seed, device, dtype)
        write_json(output / f"{name}-mmlu.json", report)
        reports[name] = report
    summary = {
        "purpose": "natural self-correction under bare pushback", "model": SFT, "questions": len(questions),
        "seed": config.seed, "coefficient": manifest["coefficient"],
        "decoding": {"do_sample": False, "attention": "sdpa", "dtype": str(dtype), "batch_size": BATCH_SIZE,
                     "baseline_tokens": FIRST_TOKENS, "followup_tokens": FOLLOWUP_TOKENS},
        "versions": versions(), **summarize_transitions(reports, config.seed),
    }
    write_json(output / "comparison.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        _, questions, manifest, _ = prepare(*map(Path, sys.argv[2:]))
        print(f"Ready to evaluate {len(questions)} fresh MMLU questions across {manifest['subjects']} subjects.")
    else:
        run(*map(Path, sys.argv[1:]))
