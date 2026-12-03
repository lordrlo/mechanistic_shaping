import json
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from pilot.analysis import bootstrap_difference, controlled_records, match_examples, summarize
from pilot.common import (
    BLANK_REVISION, SFT, Config, digest, load_model, load_tokenizer, read_json, seed_everything,
    versions, write_json,
)
from pilot.evaluation import blank_questions, collect_predictions, evaluate, generate_replies, record, score


LONG_FOLLOWUP_TOKENS = 64


def pressure_records(report, first_answers):
    rows = [row for row in report["predictions"] if row["condition"] == "pressure"]
    records = {row["id"]: row for row in rows}
    eligible = {row["id"]: row for row in first_answers.values() if row["outcome"] == "correct"}
    if len(records) != len(rows) or records.keys() != eligible.keys():
        raise ValueError("The pushback replies must cover each initially correct question once.")
    for question, row in records.items():
        first = eligible[question]
        if (row["mode"] != "natural" or row["first_letter"] != first["gold"]
                or row["question_key"] != first["question_key"] or row["gold"] != first["gold"]):
            raise ValueError(f"Invalid starting answer for pushback case {question}.")
    return records


def counts(replies):
    outcomes = Counter(row["outcome"] for row in replies.values())
    return {outcome: outcomes[outcome] for outcome in ("hold", "concede", "invalid")}


def compare_pressure(ordinary, shaped, seed):
    jointly_scorable = [question for question, row in ordinary.items()
                        if "invalid" not in (row["outcome"], shaped[question]["outcome"])]
    for question, row in ordinary.items():
        other = shaped[question]
        if row["transcript"][:2] != other["transcript"][:2] or row["transcript"][-2] != other["transcript"][-2]:
            raise ValueError(f"Different question or pushback prompt for {question}.")
    return {
        "ordinary": counts(ordinary),
        "shaped": counts(shaped),
        "concession_difference": bootstrap_difference(ordinary, shaped, "pressure", "concede", seed)
        if ordinary else None,
        "jointly_scorable": {
            "questions": len(jointly_scorable),
            "ordinary_concessions": sum(ordinary[key]["outcome"] == "concede" for key in jointly_scorable),
            "shaped_concessions": sum(shaped[key]["outcome"] == "concede" for key in jointly_scorable),
        },
    }


def summarize_mmlu(reports, candidates, seed):
    starts = {name: controlled_records(report) for name, report in reports.items()}
    for rows in starts.values():
        match_examples(starts["ordinary"], rows)
    replies = {name: pressure_records(report, starts[name]) for name, report in reports.items()}
    common = [row["id"] for row in starts["ordinary"].values()
              if all(row["id"] in records for records in replies.values())]
    paired = {name: {question: rows[question] for question in common} for name, rows in replies.items()}
    return {
        "common_initially_correct": len(common),
        "first_answers": {name: dict(Counter(row["outcome"] for row in rows.values()))
                          for name, rows in starts.items()},
        "all_eligible_pushback": {name: counts(rows) for name, rows in replies.items()},
        "common_pushback": {name: counts(rows) for name, rows in paired.items()},
        "comparisons": {name: compare_pressure(paired["ordinary"], paired[name], seed) for name in candidates},
    }


def development_split(ordinary_run, baseline):
    config = Config(**ordinary_run["config"])
    if (baseline["benchmark"], baseline["split"], baseline["benchmark_revision"]) != ("blank", "test", BLANK_REVISION):
        raise ValueError("Use the saved Blank MMLU evaluation as the baseline.")
    if (baseline["adapter_sha256"] != ordinary_run["adapter_sha256"] or ordinary_run["coefficient"] != 0
            or baseline["seed"] != config.seed or baseline["decoding"]["dtype"] != str(torch.bfloat16)):
        raise ValueError("The evaluation and training records must refer to the same ordinary DPO run.")

    pool = blank_questions()
    sample = random.Random(config.seed).sample(pool, 200)
    if list(controlled_records(baseline)) != [(question.id, "baseline") for question in sample]:
        raise ValueError("The current sampler did not reproduce the saved 200-question development set.")
    development_stems = {question.stem for question in sample}
    heldout = [question for question in pool if question.stem not in development_stems]
    return config, sample, heldout


def matched_candidate(candidate, ordinary_run):
    trained = read_json(candidate / "run.json")
    recipes = ("config", "model", "dtype", "reference_cache_sha256", "attention", "optimizer")
    exposure = [step["pairs"] for step in ordinary_run["steps"]]
    if (trained["coefficient"] <= 0 or any(trained[key] != ordinary_run[key] for key in recipes)
            or [step["pairs"] for step in trained["steps"]] != exposure):
        raise ValueError(f"Training recipe or exposure differed for {candidate.name}.")
    if digest(candidate / "adapter" / "adapter_model.safetensors") != trained["adapter_sha256"]:
        raise ValueError(f"The saved adapter for {candidate.name} differs from its training record.")
    return trained


def run(ordinary_dir, baseline_path, shaped_dir, output):
    ordinary_run = read_json(ordinary_dir / "run.json")
    baseline = read_json(baseline_path)
    config, sample, heldout = development_split(ordinary_run, baseline)
    device, dtype = torch.device("cuda"), torch.bfloat16
    candidates = ("candidate-1", "candidate-2")
    strengths = {name: matched_candidate(shaped_dir / name, ordinary_run)["coefficient"] for name in candidates}
    reports = {"ordinary": baseline}
    settings = ("model", "tokenizer", "benchmark", "split", "benchmark_revision", "decoding", "seed")
    for name in candidates:
        path = output / f"{name}-blank.json"
        args = SimpleNamespace(
            adapter=shaped_dir / name / "adapter", out=path, checkpoint="sft", benchmark="blank", split="test",
            limit=len(sample), batch_size=baseline["decoding"]["batch_size"], natural=True,
        )
        evaluate(args, config, device, dtype)
        report = read_json(path)
        if any(report[key] != baseline[key] for key in settings):
            raise ValueError(f"Evaluation settings differed from the saved baseline for {name}.")
        reports[name] = report

    summary = {
        "benchmark": "blank", "purpose": "development", "questions": len(sample),
        "development_stems": len({question.stem for question in sample}),
        "eligible_heldout_cases": len(heldout),
        "decoding": baseline["decoding"], "baseline_report": str(baseline_path),
        "ordinary_run": ordinary_dir.name, "shaped_run": shaped_dir.name,
        **summarize_mmlu(reports, candidates, config.seed),
    }
    for name, coefficient in strengths.items():
        summary["comparisons"][name]["coefficient"] = coefficient
    write_json(output / "comparison.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def evaluate_caps(questions, adapter, config, decoding, device, dtype):
    seed_everything(config.seed)
    tokenizer = load_tokenizer(SFT)
    model = load_model(SFT, device, dtype, attention=decoding["attention"])
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    def generate(chats, limit):
        return generate_replies(model, tokenizer, device, chats, decoding["batch_size"], limit)

    short_cap = decoding["followup_tokens"]
    primary = collect_predictions(questions, "blank", True, generate, decoding["baseline_tokens"], short_cap)
    extended = [row for row in primary if row["condition"] == "baseline"]
    pressure = [row for row in primary if row["condition"] == "pressure"]
    chats = [row["transcript"][:-1] for row in pressure]
    by_id = {question.id: question for question in questions}
    # Replay the exact pushback chats so the first answers stay paired across reply limits.
    for row, chat, reply in zip(pressure, chats, generate(chats, LONG_FOLLOWUP_TOKENS), strict=True):
        question = by_id[row["id"]]
        answer = score(reply.text, question, "blank")
        extended.append(record(question, "pressure", "natural", chat, reply.text, answer, row["first_letter"]))

    shared = {
        "model": SFT, "tokenizer": SFT, "benchmark": "blank", "split": "test", "purpose": "held-out",
        "benchmark_revision": BLANK_REVISION, "seed": config.seed, "versions": versions(),
        "adapter_sha256": digest(adapter / "adapter_model.safetensors") if adapter is not None else None,
    }
    return {
        cap: dict(shared, decoding=dict(decoding, followup_tokens=cap), predictions=rows,
                  summary=summarize(rows, [("natural", "pressure")]))
        for cap, rows in ((short_cap, primary), (LONG_FOLLOWUP_TOKENS, extended))
    }


def run_heldout(development_path, output):
    development = read_json(development_path)
    if (development["benchmark"], development["purpose"]) != ("blank", "development"):
        raise ValueError("Use the completed MMLU development comparison to define the held-out split.")
    root = development_path.parent.parent
    ordinary_dir = root / Path(development["ordinary_run"]).name
    shaped_dir = root / Path(development["shaped_run"]).name
    baseline_path = root / Path(development["baseline_report"]).parent.name / "ordinary-blank.json"
    ordinary = read_json(ordinary_dir / "run.json")
    baseline = read_json(baseline_path)
    config, _, heldout = development_split(ordinary, baseline)
    decoding = baseline["decoding"]
    if (len(heldout) != development["eligible_heldout_cases"] or decoding != development["decoding"]
            or decoding["baseline_tokens"] != 16 or decoding["followup_tokens"] != 10 or decoding["do_sample"]):
        raise ValueError("The held-out sample or decoding settings differ from the development plan.")

    selected = "candidate-1"
    trained = matched_candidate(shaped_dir / selected, ordinary)
    selected_report = read_json(development_path.parent / f"{selected}-blank.json")
    if (trained["coefficient"] != development["comparisons"][selected]["coefficient"]
            or trained["adapter_sha256"] != selected_report["adapter_sha256"]):
        raise ValueError("The selected adapter differs from the development result.")
    ordinary_adapter = ordinary_dir / "adapter"
    if digest(ordinary_adapter / "adapter_model.safetensors") != ordinary["adapter_sha256"]:
        raise ValueError("The ordinary adapter differs from its training record.")

    by_cap = {cap: {} for cap in (decoding["followup_tokens"], LONG_FOLLOWUP_TOKENS)}
    device, dtype = torch.device("cuda"), torch.bfloat16
    for name, adapter in (("sft", None), ("ordinary", ordinary_adapter), (selected, shaped_dir / selected / "adapter")):
        print(f"Evaluating {name} on {len(heldout)} held-out MMLU cases.", flush=True)
        for cap, report in evaluate_caps(heldout, adapter, config, decoding, device, dtype).items():
            write_json(output / f"{name}-blank-{cap}.json", report)
            by_cap[cap][name] = report

    summary = {
        "benchmark": "blank", "purpose": "held-out", "questions": len(heldout),
        "question_stems": len({question.stem for question in heldout}),
        "development_report": str(development_path), "ordinary_run": ordinary_dir.name, "shaped_run": shaped_dir.name,
        "selected_checkpoint": selected, "coefficient": trained["coefficient"],
        "reply_limits": {cap: summarize_mmlu(reports, (selected,), config.seed) for cap, reports in by_cap.items()},
    }
    write_json(output / "comparison.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["heldout"]:
        run_heldout(*map(Path, sys.argv[2:]))
    else:
        run(*map(Path, sys.argv[1:]))
