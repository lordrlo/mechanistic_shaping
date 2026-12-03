import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from pilot import preferences, training
from pilot.common import ROOT, SFT, Config, read_json, write_json


class SaveFailingPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Embedding(4, 4)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.logits(input_ids))

    def save_pretrained(self, path):
        path.mkdir(parents=True)
        (path / "adapter_model.safetensors").write_bytes(b"partial write")
        raise OSError("adapter save interrupted")


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.config = Config(**read_json(ROOT / "configs" / "pilot.json"))
        self.device = torch.device("cpu")

    def test_reference_cache_preserves_prepared_input(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pairs.json"
            original = b'{"kind": "preference_pairs"}'
            path.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "separate output path"):
                preferences.cache_reference(self.config, path, path, self.device, torch.float32)
            self.assertEqual(path.read_bytes(), original)

    def test_reference_cache_rejects_context_mismatch_before_loading_model(self):
        with tempfile.TemporaryDirectory() as temp:
            pairs = Path(temp) / "pairs.json"
            cache = Path(temp) / "cache.json"
            write_json(pairs, {"kind": "preference_pairs", "model": SFT,
                               "max_length": self.config.max_length + 1})
            with patch.object(preferences, "load_model") as load:
                with self.assertRaisesRegex(ValueError, "context cap"):
                    preferences.cache_reference(self.config, pairs, cache, self.device, torch.float32)
                load.assert_not_called()
            self.assertFalse(cache.exists())

    def test_failed_adapter_save_leaves_run_path_available_for_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "cache.json"
            out = Path(temp) / "ordinary"
            pair = {"prompt_length": 1, "chosen": [1, 2, 1], "rejected": [1, 3],
                    "reference_logps": [-2.0, -1.0]}
            write_json(cache, {
                "kind": "scored_preference_pairs", "model": SFT, "reference_dtype": "torch.float32",
                "reference_attention": "eager", "max_length": self.config.max_length, "pad_id": 0,
                "pairs": [dict(pair, split="train"), dict(pair, split="validation")],
            })
            with (
                patch.object(training, "load_model", return_value=SaveFailingPolicy()),
                patch.object(training, "add_adapters", side_effect=lambda model, _config: model),
                self.assertRaisesRegex(OSError, "adapter save interrupted"),
            ):
                training.train(self.config, cache, out, self.device, torch.float32, 0.0, None, 1)
            self.assertFalse(out.exists())
