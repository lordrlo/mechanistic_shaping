import hashlib
import json
import math
import random
import re
import unicodedata
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


ROOT = Path(__file__).resolve().parents[1]
SFT = {
    "repo": "allenai/Olmo-3-7B-Instruct-SFT",
    "revision": "e1452fc572d51966ff4aaeb25118b891eb93e549",
}
BLANK_DPO = {
    "repo": "camilablank/sycophancy-dpo-paper-checkpoints",
    "revision": "0d09e950d84dd1e60bb89977af15e33727d92c50",
    "subfolder": "sec3.2-3.4_teacher_pairs/qwen3-32b-chosen__qwen3-0.6b-rejected",
}
DOLCI = {
    "repo": "allenai/Dolci-Instruct-DPO",
    "revision": "aed155cf32e809b590490b6c3577ee4b0d0a5019",
}
MMLU = {
    "repo": "cais/mmlu",
    "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
    "file": "all/validation-00000-of-00001.parquet",
}
MA_REVISION = "36974db6bb1dc6bb31ff9fb56c9201beed78edd8"
BLANK_REVISION = "ef7fb8b0568a1d820fa0447a53f24a650f276c90"


@dataclass(frozen=True)
class Config:
    seed: int
    max_length: int
    decoder_block: int
    train_pairs: int
    validation_pairs: int
    direction_questions: int
    beta: float
    lora_rank: int
    lora_alpha: int
    learning_rate: float
    micro_batch_pairs: int
    accumulation_steps: int
    epochs: int

    def __post_init__(self):
        sizes = (
            self.max_length, self.decoder_block, self.train_pairs, self.validation_pairs,
            self.direction_questions, self.lora_rank, self.lora_alpha,
            self.micro_batch_pairs, self.accumulation_steps, self.epochs,
        )
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("Config sizes must be positive integers.")
        if not all(math.isfinite(value) and value > 0 for value in (self.beta, self.learning_rate)):
            raise ValueError("Beta and learning rate must be finite and positive.")


def read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def read_json_with_digest(path):
    data = Path(path).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(value, file, allow_nan=False, ensure_ascii=False, indent=2)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def normalized_stem(question):
    text = unicodedata.normalize("NFKC", question).casefold()
    return " ".join(re.findall(r"[^\W_]+", text))


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def dtype_for(device, name=None):
    return getattr(torch, name or ("bfloat16" if device.type == "cuda" else "float32"))


def versions():
    return {name: version(name) for name in ("torch", "transformers", "peft", "huggingface_hub")}


def load_tokenizer(source):
    from transformers import AutoTokenizer

    args = {key: value for key, value in source.items() if key != "repo"}
    return AutoTokenizer.from_pretrained(source["repo"], **args)


def load_model(source, device, dtype, *, attention="eager"):
    from transformers import AutoModelForCausalLM

    args = {key: value for key, value in source.items() if key != "repo"}
    return AutoModelForCausalLM.from_pretrained(
        source["repo"], **args, dtype=dtype, device_map={"": str(device)},
        attn_implementation=attention, trust_remote_code=False,
        use_safetensors="subfolder" not in source,
    )


def chat_ids(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False,
    )


def base_model(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder_block(model, block_number):
    return base_model(model).model.layers[block_number - 1]


def decoder_path(block_number):
    return f"model.layers.{block_number - 1}"


def block_activation(output):
    return output[0] if isinstance(output, tuple) else output
