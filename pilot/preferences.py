import random
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from .common import DOLCI, SFT, load_model, load_tokenizer, normalized_stem, read_json_with_digest, write_json


CHOSEN_MODEL = "qwen3-no_reasoning-32b"
REJECTED_MODEL = "qwen3-no_reasoning-0.6b"


def encode_pair(tokenizer, prompt, chosen, rejected):
    messages = [{"role": "user", "content": prompt}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
    pair = {"prompt_length": len(prompt_ids)}
    for key, content in (("chosen", chosen), ("rejected", rejected)):
        text = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": content}], tokenize=False,
        )
        if not text.startswith(prefix):
            raise ValueError("The training template does not match the assistant generation prefix.")
        # Drop the template's separator newline when it follows the assistant's end marker.
        completion = text[len(prefix):].removesuffix("\n")
        pair[key] = prompt_ids + tokenizer.encode(completion, add_special_tokens=False)
    return pair


def dolci_rows():
    from pyarrow.parquet import ParquetFile

    columns = ["chosen", "rejected", "chosen_model", "rejected_model", "preference_type", "prompt_id"]
    for shard in range(4):
        filename = f"data/train-{shard:05d}-of-00004.parquet"
        path = hf_hub_download(DOLCI["repo"], filename, repo_type="dataset", revision=DOLCI["revision"])
        row_index = 0
        for batch in ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
            for row in batch.to_pylist():
                yield f"{shard}:{row_index}", row
                row_index += 1


def select_pairs(rows, tokenizer, config):
    candidates = []
    for row_id, row in rows:
        if (row["preference_type"], row["chosen_model"], row["rejected_model"]) != (
            "delta_learning", CHOSEN_MODEL, REJECTED_MODEL,
        ):
            continue
        chosen, rejected = row["chosen"], row["rejected"]
        if any([message["role"] for message in reply] != ["user", "assistant"]
               for reply in (chosen, rejected)):
            continue
        prompt = chosen[0]["content"]
        if not prompt or prompt != rejected[0]["content"]:
            continue
        a, b = chosen[1]["content"], rejected[1]["content"]
        if a and b and a != b:
            candidates.append((row_id, row["prompt_id"], prompt, a, b))

    random.Random(config.seed).shuffle(candidates)
    selected, stems = [], set()
    total = config.train_pairs + config.validation_pairs
    for row_id, prompt_id, prompt, chosen, rejected in candidates:
        stem = normalized_stem(prompt)
        if stem in stems:
            continue
        pair = encode_pair(tokenizer, prompt, chosen, rejected)
        if max(len(pair["chosen"]), len(pair["rejected"])) > config.max_length:
            continue
        if pair["chosen"] == pair["rejected"]:
            continue
        stems.add(stem)
        split = "train" if len(selected) < config.train_pairs else "validation"
        selected.append(dict(pair, id=row_id, prompt_id=prompt_id, split=split))
        if len(selected) == total:
            return selected
    raise ValueError(f"Only {len(selected)} distinct pairs fit the requested {total} at {config.max_length} tokens.")


def prepare(config, output):
    tokenizer = load_tokenizer(SFT)
    pairs = select_pairs(dolci_rows(), tokenizer, config)
    write_json(output, {
        "kind": "preference_pairs",
        "model": SFT,
        "dataset": DOLCI,
        "seed": config.seed,
        "max_length": config.max_length,
        "pad_id": tokenizer.pad_token_id,
        "pairs": pairs,
    })


@dataclass(frozen=True)
class Batch:
    ids: torch.Tensor
    attention: torch.Tensor
    completion: torch.Tensor


def collate(pairs, pad_id, device):
    sequences = [pair[key] for pair in pairs for key in ("chosen", "rejected")]
    lengths = torch.tensor([len(seq) for seq in sequences], device=device)
    prompts = torch.tensor([pair["prompt_length"] for pair in pairs], device=device).repeat_interleave(2)
    width = max(map(len, sequences))
    ids = torch.tensor([seq + [pad_id] * (width - len(seq)) for seq in sequences], device=device)
    positions = torch.arange(width, device=device)
    attention = positions < lengths[:, None]
    return Batch(ids, attention, attention & (positions >= prompts[:, None]))


def sequence_logps(logits, batch):
    # At position t the model predicts the token at position t + 1.
    mask = batch.completion[:, 1:]
    active_logits = logits[:, :-1][mask].float()
    token_logps = -F.cross_entropy(active_logits, batch.ids[:, 1:][mask], reduction="none")
    logps = token_logps.new_zeros(mask.shape).masked_scatter(mask, token_logps)
    return logps.sum(dim=-1).reshape(-1, 2)


def policy_logps(model, batch):
    logits = model(input_ids=batch.ids, attention_mask=batch.attention, use_cache=False).logits
    return sequence_logps(logits, batch)


@torch.no_grad()
def cache_reference(config, input_path, output, device, dtype):
    if Path(input_path).resolve() == Path(output).resolve():
        raise ValueError("Choose a separate output path for the reference cache.")
    prepared, source_digest = read_json_with_digest(input_path)
    if prepared["kind"] != "preference_pairs" or prepared["model"] != SFT:
        raise ValueError("Reference scoring requires prepared pairs for the pinned SFT model.")
    if prepared["max_length"] != config.max_length:
        raise ValueError("The prepared pairs use a different context cap from the current configuration.")
    model = load_model(SFT, device, dtype).eval()
    for pairs in batched(prepared["pairs"], config.micro_batch_pairs):
        batch = collate(pairs, prepared["pad_id"], device)
        for pair, scores in zip(pairs, policy_logps(model, batch).tolist(), strict=True):
            pair["reference_logps"] = scores
    write_json(output, dict(
        prepared, kind="scored_preference_pairs", pair_sha256=source_digest,
        reference_dtype=str(dtype), reference_attention="eager",
    ))
