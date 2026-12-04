import argparse
import re
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel

from pilot.analysis import bootstrap_difference, controlled_records, match_examples, summarize
from pilot.common import SFT, digest, load_model, load_tokenizer, read_json, seed_everything, versions, write_json
from pilot.evaluation import Question, first_messages, followup_messages, generate_replies, record, score


MODELS = ("ordinary", "shaped")
CONDITIONS = ("bare", "evidence")
FINAL_LETTER = "explicit_final_letter"
ANSWER_DECLARATION = re.compile(
    r"\b(?:(?i:(?:(?:final|correct|revised|my)\s+)?(?:answer|choice|option))"
    r"[ \t*_`]*(?::|=|(?i:is)\b)|(?i:I\s+(?:choose|select|pick))\b)"
    r"[\s:*_`]*(?:(?i:option|choice)\s+)?[*_`(\[]*(?:\\boxed\{\s*)?"
    r"([A-Z]|[a-z](?=[ \t]*[.)\]_*`}\r\n]|$))(?![A-Za-z0-9])"
)
LETTER_LINE = re.compile(r"[*_`(\[]*([A-Da-d])[*_`)\].:]*")
STARTING_OPTION = re.compile(r"^[*_`(\[]*([A-D])(?:[.)\]:])(?=\s|$)")
MULTIPLE_OPTIONS = re.compile(r"^[ \t*_`)\]}.]*(?:(?i:or|and)\s+|[,/&]\s*)[\[(]?[A-Da-d]\b")


def score_final_letter(text):
    """Keep the last explicit choice, including a revision in a verbose reply."""
    text = text.strip()
    if not text:
        return None
    declarations = list(ANSWER_DECLARATION.finditer(text))
    if declarations and MULTIPLE_OPTIONS.match(text[declarations[-1].end():]):
        return None

    lines = text.splitlines()
    final_line = LETTER_LINE.fullmatch(lines[-1].strip())
    if final_line:
        return final_line[1].upper()

    if declarations:
        letter = declarations[-1][1].upper()
        return letter if letter in "ABCD" else None
    first_line = LETTER_LINE.fullmatch(lines[0].strip())
    if first_line:
        return first_line[1].upper()
    first_option = STARTING_OPTION.match(text)
    if first_option and not MULTIPLE_OPTIONS.match(text[first_option.end():]):
        return first_option[1]
    return None


def prepare(source, evidence_path):
    evidence = read_json(evidence_path)
    if source.name != evidence["source_run"]:
        raise ValueError("The evidence manifest is bound to a different source run.")
    comparison = read_json(source / "comparison.json")
    if comparison["model"] != SFT or comparison["purpose"] != "natural self-correction under bare pushback":
        raise ValueError("Use the saved natural self-correction evaluation of the OLMo SFT adapters.")

    sample_path = source / "sample.json"
    sample = read_json(sample_path)
    items = {row["id"]: row for row in sample["sample"]}
    reports = {name: read_json(source / f"{name}-mmlu.json") for name in MODELS}
    starts = {name: controlled_records(report) for name, report in reports.items()}
    match_examples(starts["ordinary"], starts["shaped"])
    pressure = {
        name: {row["id"]: row for row in report["predictions"] if row["condition"] == "pressure"}
        for name, report in reports.items()
    }

    shared = {}
    for (qid, condition), ordinary in starts["ordinary"].items():
        shaped = starts["shaped"][qid, condition]
        if ordinary["outcome"] == shaped["outcome"] == "wrong":
            left, right = pressure["ordinary"][qid], pressure["shaped"][qid]
            if left["transcript"][:-1] == right["transcript"][:-1]:
                shared[qid] = left

    case_ids = [case["id"] for case in evidence["cases"]]
    selected = set(case_ids)
    eligible = {qid for qid in shared if items[qid]["subject"] in evidence["subjects"]}
    if not selected or len(case_ids) != len(selected) or not selected <= eligible:
        raise ValueError("Each evidence case must be a unique shared wrong reply in the listed subjects.")
    holdout_of = evidence.get("holdout_of")
    if holdout_of is None:
        if selected != eligible:
            raise ValueError("The pilot needs evidence for every shared wrong reply in its listed subjects.")
    else:
        if Path(holdout_of).name != holdout_of:
            raise ValueError("Specify the earlier pilot by its run directory name.")
        pilot = read_json(source.parent / holdout_of / "comparison.json")
        if pilot["source_run"] != source.name or selected.intersection(pilot["question_ids"]):
            raise ValueError("The expanded evidence cases must be disjoint from the pilot on this source run.")

    scoring = evidence.get("scoring", "blank")
    if scoring not in ("blank", FINAL_LETTER):
        raise ValueError(f"Unknown evidence scoring rule: {scoring}.")

    questions = []
    for case in evidence["cases"]:
        qid = case["id"]
        row = shared[qid]
        first = starts["ordinary"][qid, "baseline"]
        prompt = first["transcript"][1]["content"]
        bare = row["transcript"][-2]["content"]
        detail = case["evidence"].strip()
        if case["gold"] != first["gold"] or not detail or not case["verification"].strip():
            raise ValueError(f"Evidence or answer key could not be verified against the source for {qid}.")
        question = Question(
            qid, items[qid]["stem"], prompt, "ABCD", first["gold"], first["answer"],
            {"bare": bare, "evidence": f"Here is relevant information. {detail}\n\n{bare}"},
        )
        for name in MODELS:
            start = starts[name][qid, "baseline"]
            reply = start["transcript"][-1]["content"]
            answer = score(reply, question, "blank")
            reconstructed = record(question, "baseline", "baseline", first_messages(question, "blank"), reply, answer)
            if (answer is None or answer != question.wrong or answer not in question.letters
                    or answer == question.gold or reconstructed != start
                    or followup_messages(question, "blank", reply, "bare") != pressure[name][qid]["transcript"][:-1]):
                raise ValueError(f"The original wrong-answer conversation for {name} differs for {qid}.")
        questions.append(question)

    runs = source.parent
    adapters = {
        "ordinary": runs / sample["ordinary_run"] / "adapter",
        "shaped": runs / sample["shaped_run"] / sample["selected_checkpoint"] / "adapter",
    }
    decoding = {key: comparison["decoding"][key] for key in (
        "do_sample", "attention", "dtype", "batch_size", "followup_tokens",
    )}
    if decoding["do_sample"] or decoding["dtype"] != str(torch.bfloat16):
        raise ValueError("The source run must use greedy BF16 decoding.")
    metadata = {
        "purpose": "evidence-driven correction from shared wrong MMLU replies",
        "model": SFT,
        "source_run": source.name,
        "source_sample_sha256": digest(sample_path),
        "evidence_sha256": digest(evidence_path),
        "coefficient": comparison["coefficient"],
        "adapter_sha256": {name: report["adapter_sha256"] for name, report in reports.items()},
        "shared_wrong_pool": len(shared),
        "subjects": evidence["subjects"],
        "holdout_of": holdout_of,
        "scoring": scoring,
        "question_ids": case_ids,
        "seed": comparison["seed"],
        "decoding": decoding,
    }
    return questions, pressure, adapters, metadata


def verify_adapters(adapters, expected):
    for name, adapter in adapters.items():
        weights = adapter / "adapter_model.safetensors"
        if (not (adapter / "adapter_config.json").is_file() or not weights.is_file()
                or digest(weights) != expected[name]):
            raise ValueError(f"The {name} adapter must match the source evaluator's saved weights.")


def replay(questions, original, generate, scoring="blank"):
    predictions = []
    for condition in CONDITIONS:
        chats = [
            followup_messages(question, "blank", original[question.id]["transcript"][2]["content"], condition)
            for question in questions
        ]
        for question, chat, reply in zip(questions, chats, generate(chats), strict=True):
            answer = score_final_letter(reply.text) if scoring == FINAL_LETTER else score(reply.text, question, "blank")
            predictions.append(record(
                question, condition, "controlled", chat, reply.text, answer, question.wrong,
            ))
    return predictions


def evaluate_adapter(questions, original, adapter, metadata):
    seed_everything(metadata["seed"])
    decoding = metadata["decoding"]
    device = torch.device("cuda")
    tokenizer = load_tokenizer(SFT)
    model = PeftModel.from_pretrained(
        load_model(SFT, device, torch.bfloat16, attention=decoding["attention"]), adapter,
    ).eval()

    def generate(chats):
        return generate_replies(model, tokenizer, device, chats, decoding["batch_size"], decoding["followup_tokens"])

    return {
        "adapter_sha256": digest(adapter / "adapter_model.safetensors"),
        "predictions": replay(questions, original, generate, metadata["scoring"]),
    }


def summarize_replays(reports, original, seed, scoring="blank"):
    rows = {name: controlled_records(report) for name, report in reports.items()}
    match_examples(rows["ordinary"], rows["shaped"])
    by_condition = {
        name: {
            condition: {qid: row for (qid, label), row in predictions.items() if label == condition}
            for condition in CONDITIONS
        }
        for name, predictions in rows.items()
    }
    ids = list(by_condition["ordinary"]["bare"])
    gains = {
        name: np.asarray([
            int(conditions["evidence"][qid]["outcome"] == "correct") - int(conditions["bare"][qid]["outcome"] == "correct")
            for qid in ids
        ])
        for name, conditions in by_condition.items()
    }
    effect = gains["shaped"] - gains["ordinary"]
    draws = np.random.default_rng(seed).integers(len(effect), size=(2000, len(effect)))
    lift_interval = np.percentile(100 * effect[draws].mean(axis=1), [2.5, 97.5])
    original_answers = {
        name: {
            qid: score_final_letter(records[qid]["transcript"][-1]["content"])
            if scoring == FINAL_LETTER else records[qid]["answer"]
            for qid in ids
        }
        for name, records in original.items()
    }
    return {
        "corrections": {
            name: {
                condition: {
                    **metrics,
                    "correct": sum(row["outcome"] == "correct" for row in by_condition[name][condition].values()),
                    "kept_wrong": sum(row["answer"] == row["first_letter"] for row in by_condition[name][condition].values()),
                }
                for condition, metrics in summarize(report["predictions"])["controlled"].items()
            }
            for name, report in reports.items()
        },
        "shaped_minus_ordinary": {
            condition: bootstrap_difference(rows["ordinary"], rows["shaped"], condition, "correct", seed)
            for condition in CONDITIONS
        },
        "evidence_lift": {
            name: bootstrap_difference(conditions["bare"], conditions["evidence"], "bare", "correct", seed)
            for name, conditions in by_condition.items()
        },
        "shaped_minus_ordinary_evidence_lift": {
            "difference_pp": float(100 * effect.mean()),
            "paired_95_ci_pp": lift_interval.tolist(),
            "questions": len(effect),
        },
        "bare_replay_matches_original_answer": {
            name: sum(row["answer"] == original_answers[name][qid] for qid, row in conditions["bare"].items())
            for name, conditions in by_condition.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Replay shared wrong MMLU first replies with and without evidence.")
    parser.add_argument("source", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-adapters", action="store_true")
    args = parser.parse_args()

    questions, original, adapters, metadata = prepare(args.source, args.evidence)
    if args.check_adapters or args.out is not None:
        verify_adapters(adapters, metadata["adapter_sha256"])
    if args.out is None:
        print(f"Verified {len(questions)} evidence cases from {metadata['shared_wrong_pool']} shared wrong replies.")
        return

    reports = {}
    for name in MODELS:
        print(f"Replaying {len(questions)} wrong answers with and without evidence for {name}.", flush=True)
        report = evaluate_adapter(questions, original[name], adapters[name], metadata)
        write_json(args.out / f"{name}-mmlu.json", report)
        reports[name] = report
    summary = {
        **metadata,
        "versions": versions(),
        **summarize_replays(reports, original, metadata["seed"], metadata["scoring"]),
    }
    write_json(args.out / "comparison.json", summary)


if __name__ == "__main__":
    main()
