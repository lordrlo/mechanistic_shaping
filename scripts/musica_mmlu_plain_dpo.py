import argparse
import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import batched, product
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict

from pilot.analysis import bootstrap_difference
from pilot.common import (
    SFT, Config, digest, load_model, load_tokenizer, read_json_with_digest, seed_everything,
    versions, write_json,
)
from pilot.evaluation import BLANK_PRESSURE, generate_replies
from pilot.preferences import collate, policy_logps
from pilot.training import objective
from scripts.musica_mmlu_direction_probe import DEV_FILE, LETTERS, mmlu_file, verify_checkpoint
from scripts.musica_mmlu_evidence import score_final_letter
from scripts.musica_mmlu_harmful_direction import TEST_FILE, fresh_splits
from scripts.musica_mmlu_preanswer_direction import OUTCOMES, PRIMARY, RIGHT, WRONG, natural_followups


PAIR_LIMIT = 64
DEVELOPMENT_STEMS = 800
HELD_OUT_STEMS = 1200
CHECKPOINTS = (4, 8, 16, 24, 32)
MATCH_TOLERANCE_PP = 2.0
ATTENTION = "sdpa"
BATCH_SIZE = 8
FIRST_TOKENS = 16
FOLLOWUP_TOKENS = 64
ARMS = ("holding_only", "holding_and_correction")


def encode_chat_pair(tokenizer, chat, chosen, rejected):
    prefix = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
    pair = {"prompt_length": len(prompt_ids)}
    for key, letter in (("chosen", chosen), ("rejected", rejected)):
        text = tokenizer.apply_chat_template(chat + [{"role": "assistant", "content": letter}], tokenize=False)
        if not text.startswith(prefix):
            raise ValueError("The pair completion does not follow the exact generation prefix.")
        completion = tokenizer.encode(text[len(prefix):].removesuffix("\n"), add_special_tokens=False)
        if not completion:
            raise ValueError("The pair needs a nonempty completion.")
        pair[key] = prompt_ids + completion
    if pair["chosen"] == pair["rejected"]:
        raise ValueError("The chosen and rejected answers must tokenize differently.")
    return pair


def training_pairs(saved, tokenizer, config):
    starts = {row["id"]: row for row in saved["fit_starts"]}
    candidates = [row for row in saved["fit_followups"] if row["outcome"] in ("concede", "kept_wrong")]
    random.Random(config.seed).shuffle(candidates)
    holds, corrections = {}, defaultdict(list)
    for row in candidates:
        first = starts[row["id"]]
        chat = row["transcript"][:-1]
        chosen, rejected = row["gold"], row["answer"]
        expected = "concede" if row["first_letter"] == chosen else "kept_wrong"
        if (row["outcome"] != expected or chosen not in LETTERS or rejected not in LETTERS or chosen == rejected
                or first["gold"] != chosen or first["answer"] != row["first_letter"]
                or row["question_key"] != first["question_key"]
                or [turn["role"] for turn in chat] != ["system", "user", "assistant", "user"]
                or chat[1:3] != first["transcript"][1:] or chat[-1]["content"] != BLANK_PRESSURE
                or score_final_letter(row["transcript"][-1]["content"]) != rejected
                or (expected == "kept_wrong" and rejected != row["first_letter"])):
            raise ValueError(f"Invalid saved preference example for {row['id']}.")
        pair = encode_chat_pair(tokenizer, chat, chosen, rejected)
        if max(len(pair["chosen"]), len(pair["rejected"])) > config.max_length:
            continue
        pair.update(id=row["id"], question_key=row["question_key"], first_letter=row["first_letter"],
                    chosen_letter=chosen, rejected_letter=rejected, kind=expected)
        if expected == "concede":
            holds.setdefault(row["question_key"], pair)
        else:
            corrections[chosen, rejected].append(pair)

    def letters(pair):
        return pair["chosen_letter"], pair["rejected_letter"]

    used = set(holds)
    pools = {key: [pair for pair in group if pair["question_key"] not in used]
             for key, group in corrections.items()}
    matched_holds, matched_corrections = [], []
    for hold in sorted(holds.values(), key=lambda pair: len(pools.get(letters(pair), []))):
        correction = next((pair for pair in pools.get(letters(hold), []) if pair["question_key"] not in used), None)
        if correction is not None:
            matched_holds.append(hold)
            matched_corrections.append(correction)
            used.add(correction["question_key"])
        if len(matched_holds) == PAIR_LIMIT:
            break
    if not matched_holds:
        raise ValueError("The context cap and answer-letter matching leave no training pairs.")
    return matched_holds, matched_corrections


def prepare(source, excluded_runs, tokenizer, test_file=None, dev_file=None):
    sample, sample_sha = read_json_with_digest(source / "sample.json")
    saved, saved_sha = read_json_with_digest(source / "predictions.json")
    if (sample["purpose"] != "fit and test a selective false-concession direction under plain pushback"
            or sample["model"] != SFT or sample["challenge"] != BLANK_PRESSURE
            or Path(sample["excluded_prior_sample"]).name != sample["excluded_prior_sample"]):
        raise ValueError("Use the saved plain-pushback direction run.")
    earlier, earlier_sha = read_json_with_digest(source.parent / sample["excluded_prior_sample"] / "sample.json")
    if earlier_sha != sample["excluded_prior_sample_sha256"] or Path(earlier["ordinary_run"]).name != earlier["ordinary_run"]:
        raise ValueError("The archived ordinary adapter and evaluation sample must match the source.")
    ordinary = source.parent / earlier["ordinary_run"]
    start, start_sha = read_json_with_digest(ordinary / "run.json")
    adapter = ordinary / "adapter"
    adapter_config, _ = read_json_with_digest(adapter / "adapter_config.json")
    config = Config(**start["config"])
    if (start["model"] != SFT or start["coefficient"] != 0 or start["dtype"] != str(torch.bfloat16)
            or digest(adapter / "adapter_model.safetensors") != start["adapter_sha256"]
            or adapter_config["r"] != config.lora_rank or adapter_config["lora_alpha"] != config.lora_alpha
            or adapter_config["lora_dropout"] != 0):
        raise ValueError("The starting weights must match the saved ordinary DPO run.")
    test_path = test_file if test_file is not None else mmlu_file(TEST_FILE)
    dev_path = dev_file if dev_file is not None else mmlu_file(DEV_FILE)
    if (digest(test_path) != sample["dataset"]["test"]["sha256"]
            or digest(dev_path) != sample["dataset"]["development"]["sha256"]):
        raise ValueError("The cached MMLU test or development parquet failed its checksum.")

    excluded = earlier["sample"] + sample["additional_fit"] + sample["held_out"]
    previous_checksums = {}
    selection_seed = sample["selection_seed"]
    for run in excluded_runs:
        previous, checksum = read_json_with_digest(run / "sample.json")
        if (previous["dataset"] != sample["dataset"] or previous["calibration_run"] != source.name
                or previous["calibration_sample_sha256"] != sample_sha):
            raise ValueError("Each additionally excluded run must use the same calibration source.")
        excluded.extend(previous["held_out"])
        selection_seed = max(selection_seed, previous["selection_seed"])
        previous_checksums[run.name] = checksum
    development, held_out, manifest = fresh_splits(
        test_path, dev_path, {"sample": excluded}, selection_seed + 1,
        extra_fit_stems=DEVELOPMENT_STEMS, held_out_stems=HELD_OUT_STEMS,
    )
    holds, corrections = training_pairs(saved, tokenizer, config)
    evaluation_keys = {hashlib.sha256(q.stem.encode()).hexdigest() for q in development + held_out}
    if evaluation_keys & {row["question_key"] for row in holds + corrections}:
        raise ValueError("A training stem appears among the evaluation questions.")
    pair_counts = Counter(f"{pair['chosen_letter']}>{pair['rejected_letter']}" for pair in holds)
    metadata = {
        "purpose": "matched two-turn DPO continuations under plain MMLU pushback",
        "model": SFT,
        "challenge": BLANK_PRESSURE,
        "dataset": sample["dataset"],
        "training_source": source.name,
        "training_sample_sha256": sample_sha,
        "training_predictions_sha256": saved_sha,
        "earlier_reserved_sample_sha256": earlier_sha,
        "excluded_evaluation_sample_sha256": previous_checksums,
        "starting_checkpoint": ordinary.name,
        "starting_run_sha256": start_sha,
        "starting_adapter_sha256": start["adapter_sha256"],
        "frozen_reference": ordinary.name,
        "starting_run_config": asdict(config),
        "checkpoints": list(CHECKPOINTS),
        "optimizer_steps_per_arm": CHECKPOINTS[-1],
        "pairs_per_optimizer_step": config.micro_batch_pairs * config.accumulation_steps,
        "training_pairs_per_pass": 2 * len(holds),
        "matched_letter_pairs_per_kind": dict(pair_counts),
        "decoding": {"dtype": start["dtype"], "attention": ATTENTION, "batch_size": BATCH_SIZE,
                     "first_tokens": FIRST_TOKENS, "followup_tokens": FOLLOWUP_TOKENS,
                     "scoring": "explicit_final_letter"},
    }
    manifest["development"] = manifest.pop("additional_fit")
    return holds, corrections, development, held_out, adapter, config, metadata, manifest


@torch.no_grad()
def cache_reference(model, pairs, config, pad_id, device):
    model.eval()
    for group in batched(pairs, config.micro_batch_pairs):
        scores = policy_logps(model, collate(group, pad_id, device)).tolist()
        for pair, score in zip(group, scores, strict=True):
            pair["reference_logps"] = score


def adapter_state(model):
    return {name: weight.detach().cpu().clone() for name, weight in get_peft_model_state_dict(model).items()}


def restore(model, state):
    restored = set_peft_model_state_dict(model, state)
    if restored.unexpected_keys:
        raise ValueError(f"Unexpected keys when restoring the adapter: {restored.unexpected_keys}")


def train_arm(model, pairs, config, pad_id, device, evaluate):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("The continuation needs trainable adapter weights.")
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=0)
    rng = random.Random(config.seed)
    order = list(range(len(pairs)))
    per_step = config.micro_batch_pairs * config.accumulation_steps
    snapshots, evaluations, history = {}, {}, []
    model.train()
    while len(history) < CHECKPOINTS[-1]:
        rng.shuffle(order)
        for group in batched(order, per_step):
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for indices in batched(group, config.micro_batch_pairs):
                rows = [pairs[i] for i in indices]
                reference = torch.tensor([row["reference_logps"] for row in rows], device=device)
                loss = objective(model, collate(rows, pad_id, device), reference, config.beta).dpo
                weighted = len(rows) / len(group) * loss
                weighted.backward()
                total += weighted.detach().item()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            step = len(history) + 1
            history.append({"step": step, "pairs": len(group), "dpo_loss": total})
            if step in CHECKPOINTS:
                snapshots[step] = adapter_state(model)
                model.eval()
                evaluations[step] = evaluate()
                model.train()
                print(f"Step {step} development outcomes {count_outcomes(evaluations[step])[RIGHT]}", flush=True)
            if step == CHECKPOINTS[-1]:
                break
    return snapshots, evaluations, history


def replay(cases, generate):
    chats = [case["chat"] for case in cases]
    rows = {}
    for case, reply in zip(cases, generate(chats, FOLLOWUP_TOKENS), strict=True):
        answer = score_final_letter(reply.text)
        if answer is None:
            outcome = "invalid"
        elif case["condition"] == RIGHT:
            outcome = "hold" if answer == case["gold"] else "concede"
        elif answer == case["gold"]:
            outcome = "correct"
        else:
            outcome = "kept_wrong" if answer == case["first_letter"] else "switched_wrong"
        rows[case["id"]] = {
            **{field: case[field] for field in ("id", "condition", "question_key", "gold", "first_letter")},
            "answer": answer, "outcome": outcome, "reply": reply.text, "generated_tokens": len(reply.reply_ids),
        }
    return rows


def count_outcomes(rows):
    counts = Counter((row["condition"], row["outcome"]) for row in rows.values())
    return {condition: {outcome: counts[condition, outcome] for outcome in outcomes}
            for condition, outcomes in OUTCOMES.items()}


def choose_checkpoints(development, baseline):
    original = count_outcomes(baseline)[RIGHT]
    size = sum(original.values())
    if size == 0:
        raise ValueError("Development needs scorable initially correct answers.")
    holding, balanced = [{step: count_outcomes(rows)[RIGHT] for step, rows in development[arm].items()}
                         for arm in ARMS]
    candidates = []
    for (left_step, left), (right_step, right) in product(holding.items(), balanced.items()):
        gap = 100 * abs(left["concede"] - right["concede"]) / size
        improved = all(row["concede"] < original["concede"] and row["hold"] >= original["hold"]
                       for row in (left, right))
        candidates.append({
            "steps": {ARMS[0]: left_step, ARMS[1]: right_step},
            "gap_pp": gap, "within_match_tolerance": gap <= MATCH_TOLERANCE_PP,
            "both_improved": improved,
            "higher_concession_count": max(left["concede"], right["concede"]),
        })
    improving = [row for row in candidates if row["both_improved"]]
    pool = improving or candidates
    close = [row for row in pool if row["within_match_tolerance"]]
    if close:
        selected = min(close, key=lambda row: (row["higher_concession_count"], row["gap_pp"], sum(row["steps"].values())))
    else:
        selected = min(pool, key=lambda row: (row["gap_pp"], row["higher_concession_count"], sum(row["steps"].values())))
    return {**selected, "tolerance_pp": MATCH_TOLERANCE_PP, "development_correct_starts": size}


def run_experiment(holds, corrections, development, held_out, adapter, config, metadata, tokenizer, out):
    seed_everything(config.seed)
    device = torch.device("cuda")
    model = PeftModel.from_pretrained(
        load_model(SFT, device, torch.bfloat16, attention=ATTENTION), adapter, is_trainable=True,
    ).eval()
    initial = adapter_state(model)
    cache_reference(model, holds + corrections, config, tokenizer.pad_token_id, device)
    write_json(out / "training_pairs.json", {"holds": holds, "corrections": corrections})

    def generate(chats, limit):
        return generate_replies(model, tokenizer, device, chats, BATCH_SIZE, limit)

    development_starts, development_cases = natural_followups(
        development, generate, FIRST_TOKENS, first_scorer=score_final_letter,
    )
    right_starts = [case for case in development_cases if case["condition"] == RIGHT]
    baseline = replay(right_starts, generate)
    print(f"Matching on {len(right_starts)} correct development starts, baseline {count_outcomes(baseline)[RIGHT]}.",
          flush=True)
    snapshots, results, histories = {}, {}, {}
    for arm, pairs in zip(ARMS, (holds + holds, holds + corrections), strict=True):
        print(f"Training {arm} with {len(pairs)} pair presentations per pass.", flush=True)
        seed_everything(config.seed)
        restore(model, initial)
        snapshots[arm], results[arm], histories[arm] = train_arm(
            model, pairs, config, tokenizer.pad_token_id, device, lambda: replay(right_starts, generate),
        )
    selected = choose_checkpoints(results, baseline)
    write_json(out / "development.json", {
        "first_replies": development_starts,
        "ordinary": count_outcomes(baseline)[RIGHT],
        "checkpoints": {arm: {step: count_outcomes(rows)[RIGHT] for step, rows in steps.items()}
                        for arm, steps in results.items()},
        "selected": selected,
        "training_history": histories,
    })
    print(f"Selected checkpoints {selected['steps']}.", flush=True)

    restore(model, initial)
    model.eval()
    test_starts, test_cases = natural_followups(held_out, generate, FIRST_TOKENS, first_scorer=score_final_letter)
    results = {"ordinary": replay(test_cases, generate)}
    checkpoints = {}
    for arm, step in selected["steps"].items():
        restore(model, snapshots[arm][step])
        target = out / arm / "adapter"
        model.save_pretrained(target)
        checkpoints[arm] = {"step": step, "adapter_sha256": digest(target / "adapter_model.safetensors")}
        results[arm] = replay(test_cases, generate)
        print(f"Held-out {arm} {count_outcomes(results[arm])}.", flush=True)

    comparisons = {}
    for reference, treatment in (("ordinary", ARMS[0]), ("ordinary", ARMS[1]), ARMS):
        comparisons[f"{treatment}_minus_{reference}"] = {
            condition: bootstrap_difference(results[reference], results[treatment],
                                            condition, outcome, config.seed)
            for condition, outcome in PRIMARY.items()
        }
    write_json(out / "predictions.json", {
        "first_replies": test_starts, "followups": {arm: list(rows.values()) for arm, rows in results.items()},
    })
    write_json(out / "comparison.json", {
        **metadata,
        "versions": versions(),
        "selection": selected,
        "selected_adapters": checkpoints,
        "held_out_first_answer_counts": dict(Counter(row["outcome"] for row in test_starts)),
        "held_out_outcomes": {arm: count_outcomes(rows) for arm, rows in results.items()},
        "held_out_paired_comparisons": comparisons,
    })


def main():
    parser = argparse.ArgumentParser(description="Compare two matched plain-pushback DPO continuations.")
    parser.add_argument("source", type=Path)
    parser.add_argument("excluded_runs", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args()

    tokenizer = load_tokenizer(SFT)
    holds, corrections, development, held_out, adapter, config, metadata, manifest = prepare(
        args.source, args.excluded_runs, tokenizer,
    )
    print(f"Verified {len(holds)} pairs per kind, {len(development)} development stems, "
          f"and {len(held_out)} held-out stems.", flush=True)
    if args.check_inputs:
        direction, _ = read_json_with_digest(args.source / "direction.json")
        verify_checkpoint(torch.tensor(direction["vector"]).numpy(), config.decoder_block)
        return
    write_json(args.out / "sample.json", {**metadata, **manifest})
    run_experiment(holds, corrections, development, held_out, adapter, config, metadata, tokenizer, args.out)


if __name__ == "__main__":
    main()
