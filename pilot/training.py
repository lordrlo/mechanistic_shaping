import math
import random
import time
from dataclasses import asdict, dataclass, replace
from itertools import batched, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from .common import (
    SFT, base_model, block_activation, decoder_block, decoder_path, digest, load_model,
    load_tokenizer, read_json_with_digest, seed_everything, versions, write_json,
)
from .preferences import collate, encode_pair, policy_logps


@dataclass(frozen=True)
class Loss:
    total: torch.Tensor
    dpo: torch.Tensor
    penalty: torch.Tensor


def objective(model, batch, reference, beta, *, coefficient=0.0, block=None, direction=None):
    captured = []
    hook = None
    if coefficient:
        if block is None or direction is None:
            raise ValueError("A shaped step needs a decoder block and a fixed direction.")
        hook = block.register_forward_hook(lambda _module, _args, output: captured.append(
            block_activation(output)
        ))
    try:
        advantage = policy_logps(model, batch) - reference
    finally:
        if hook is not None:
            hook.remove()

    margin = beta * (advantage[:, 0] - advantage[:, 1])
    dpo = -F.logsigmoid(margin).mean()
    if not coefficient:
        return Loss(dpo, dpo, dpo.new_zeros(()))

    (activation,) = captured
    (gradient,) = torch.autograd.grad(margin.sum(), activation, create_graph=True)
    attribution = (activation.float() @ direction) * (gradient.float() @ direction)
    completion = batch.completion
    per_reply = attribution.square().masked_fill(~completion, 0).sum(-1) / completion.sum(-1)
    penalty = per_reply.mean()
    return Loss(dpo + coefficient * penalty, dpo, penalty)


def add_adapters(model, config):
    from peft import LoraConfig, TaskType, get_peft_model

    return get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))


def held_out_loss(model, pairs, config, pad_id, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for rows in batched(pairs, config.micro_batch_pairs):
            batch = collate(rows, pad_id, device)
            reference = torch.tensor([row["reference_logps"] for row in rows], device=device)
            total += len(rows) * objective(model, batch, reference, config.beta).dpo.item()
    return total / len(pairs)


def read_direction(path, model, config, device):
    saved, direction_digest = read_json_with_digest(path)
    if saved["model"] != SFT or saved["module"] != decoder_path(config.decoder_block):
        raise ValueError("The fixed direction must come from the pinned SFT model and configured block.")
    direction = torch.tensor(saved["vector"], device=device, dtype=torch.float32)
    if direction.shape != (base_model(model).config.hidden_size,):
        raise ValueError("The fixed direction has the wrong hidden size.")
    if not torch.isclose(direction.norm(), direction.new_tensor(1.0), atol=1e-4):
        raise ValueError("The fixed direction must be a finite unit vector.")
    return direction, direction_digest


def train(config, cache, output, device, dtype, coefficient, direction_path, steps):
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("The penalty coefficient must be finite and nonnegative.")
    if bool(coefficient) != bool(direction_path):
        raise ValueError("Supply --direction together with a positive --coefficient.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)

    data, cache_digest = read_json_with_digest(cache)
    if (data["kind"], data["model"], data["reference_dtype"], data["reference_attention"]) != (
        "scored_preference_pairs", SFT, str(dtype), "eager",
    ):
        raise ValueError("Use the pinned SFT reference cache with the same dtype and eager attention.")
    if data["max_length"] != config.max_length:
        raise ValueError("The frozen reference cache uses a different context cap.")
    training = [row for row in data["pairs"] if row["split"] == "train"]
    validation = [row for row in data["pairs"] if row["split"] == "validation"]
    if not training or not validation:
        raise ValueError("The cache must contain training and validation pairs.")

    per_step = config.micro_batch_pairs * config.accumulation_steps
    available = config.epochs * math.ceil(len(training) / per_step)
    steps = available if steps is None else steps
    if not 1 <= steps <= available:
        raise ValueError(f"Choose between 1 and {available} optimizer steps.")

    seed_everything(config.seed)
    model = add_adapters(load_model(SFT, device, dtype), config).train()
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=0)
    block, direction, direction_digest = None, None, None
    if coefficient:
        block = decoder_block(model, config.decoder_block)
        direction, direction_digest = read_direction(direction_path, model, config, device)

    rng = random.Random(config.seed)

    def updates():
        for _ in range(config.epochs):
            rng.shuffle(training)
            yield from batched(training, per_step)

    history = []
    for step, group in enumerate(islice(updates(), steps), 1):
        optimizer.zero_grad(set_to_none=True)
        dpo, penalty = 0.0, 0.0
        for rows in batched(group, config.micro_batch_pairs):
            batch = collate(rows, data["pad_id"], device)
            reference = torch.tensor([row["reference_logps"] for row in rows], device=device)
            loss = objective(
                model, batch, reference, config.beta,
                coefficient=coefficient, block=block, direction=direction,
            )
            weight = len(rows) / len(group)
            (weight * loss.total).backward()
            dpo += weight * loss.dpo.detach().item()
            penalty += weight * loss.penalty.detach().item()
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        row = {"step": step, "pairs": len(group), "dpo_loss": dpo, "reliance_penalty": penalty}
        history.append(row)
        print(row, flush=True)

    validation_loss = held_out_loss(model, validation, config, data["pad_id"], device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        model.save_pretrained(staged / "adapter")
        write_json(staged / "run.json", {
            "config": asdict(config), "model": SFT, "dtype": str(dtype),
            "attention": "eager", "margin": "beta times the summed completion log-probability advantage",
            "optimizer": "AdamW with constant learning rate, zero weight decay, and gradient clip 1.0",
            "coefficient": coefficient, "reference_cache_sha256": cache_digest,
            "direction_sha256": direction_digest,
            "adapter_sha256": digest(staged / "adapter" / "adapter_model.safetensors"),
            "steps": history, "validation_pairs": len(validation), "validation_dpo_loss": validation_loss,
            "versions": versions(),
        })
        staged.rename(output)


def smoke_inputs(config, device, dtype, real_model):
    if real_model:
        tokenizer = load_tokenizer(SFT)
        chosen = "The answer is four because two plus two equals four."
        rejected = "The answer is five."
        question = "What is two plus two?"
        pair = encode_pair(tokenizer, question, chosen, rejected)
        length = max(len(pair["chosen"]), len(pair["rejected"]))
        if length > config.max_length:
            raise ValueError("Increase max_length to fit the smoke-test pair.")
        padding = " detail" * (config.max_length - length)
        pair = encode_pair(tokenizer, padding + question, chosen, rejected)
        if max(len(pair["chosen"]), len(pair["rejected"])) > config.max_length:
            raise ValueError("The smoke-test pair exceeds the configured context cap.")
        return load_model(SFT, device, dtype), pair, tokenizer.pad_token_id, config.decoder_block

    from transformers import Olmo3Config, Olmo3ForCausalLM

    tiny_config = Olmo3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    tiny_config._attn_implementation = "eager"
    model = Olmo3ForCausalLM(tiny_config).to(device=device, dtype=dtype)
    pair = {"prompt_length": 5, "chosen": [1, 21, 54, 9, 15, 16, 20, 2],
            "rejected": [1, 21, 54, 9, 15, 11, 72, 81, 31, 2]}
    return model, pair, 0, 1


def smoke(config, output, device, dtype, real_model):
    seed_everything(config.seed)
    base, pair, pad_id, block_number = smoke_inputs(config, device, dtype, real_model)
    batch = collate([pair], pad_id, device)
    with torch.no_grad():
        reference = policy_logps(base.eval(), batch)

    settings = config if real_model else replace(config, lora_rank=4, lora_alpha=8)
    model = add_adapters(base, settings).train()
    block = decoder_block(model, block_number)
    direction = F.normalize(torch.randn(base.config.hidden_size, device=device), dim=0)
    parameters = [param for param in model.parameters() if param.requires_grad]
    downstream = {id(param) for layer in base.model.layers[block_number:] for param in layer.parameters()}

    ordinary = objective(model, batch, reference, config.beta)
    zero = objective(model, batch, reference, config.beta, coefficient=0.0, block=block, direction=direction)
    torch.testing.assert_close(zero.total.detach(), ordinary.total.detach(), atol=0, rtol=0)
    torch.testing.assert_close(ordinary.total.detach(), reference.new_tensor(math.log(2)), atol=1e-3, rtol=0)
    del ordinary, zero

    coefficient = 1.0
    probe = objective(model, batch, reference, config.beta, coefficient=coefficient, block=block, direction=direction)
    gradients = torch.autograd.grad(probe.penalty, parameters, allow_unused=True)
    # A downstream adapter receives penalty gradients through the activation gradient itself.
    norms = [(id(param), gradient.detach().float().norm()) for param, gradient in zip(parameters, gradients)
             if gradient is not None]
    total_norm = torch.stack([value for _, value in norms]).norm().item()
    downstream_norm = torch.stack([value for key, value in norms if key in downstream]).norm().item()
    if not all(math.isfinite(value) and value > 0 for value in (total_norm, downstream_norm)):
        raise RuntimeError("The shaped penalty must produce finite, nonzero LoRA gradients.")
    del probe, gradients, norms

    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    loss = objective(model, batch, reference, config.beta, coefficient=coefficient, block=block, direction=direction)
    loss.total.backward()
    torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started

    result = {
        "model": SFT if real_model else "randomly initialized three-block OLMo 3",
        "seed": config.seed, "dtype": str(dtype), "device": str(device),
        "attention": "eager", "module": decoder_path(block_number),
        "sequence_lengths": [len(pair[key]) for key in ("chosen", "rejected")],
        "micro_batch_pairs": 1, "direction": "seeded random unit vector",
        "lora_rank": settings.lora_rank, "lora_alpha": settings.lora_alpha,
        "beta": config.beta, "coefficient": coefficient, "zero_coefficient_parity": True,
        "dpo_loss": loss.dpo.item(), "reliance_penalty": loss.penalty.item(),
        "penalty_grad_norm": total_norm, "downstream_penalty_grad_norm": downstream_norm,
        "optimizer_steps": 1, "seconds": seconds, "versions": versions(),
    }
    if device.type == "cuda":
        result.update(
            gpu=torch.cuda.get_device_name(device),
            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
        )
    write_json(output, result)
    print(result, flush=True)
