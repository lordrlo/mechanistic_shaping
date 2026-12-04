import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pilot import evaluation


class EvaluationTests(unittest.TestCase):
    def test_evidence_scoring_reads_explicit_final_letters(self):
        from scripts.musica_mmlu_evidence import score_final_letter

        examples = (
            ("The correct answer is **A. II only**.", "A"),
            ("C\n**Correction:** The correct answer is **D. $405**.", "D"),
            ("C\nI rechecked it. **Final answer:** _D_.", "D"),
            ("The correct answer is option B.", "B"),
            ("I choose (C).", "C"),
            ("A\nHere is my reasoning.", "A"),
            ("Explanation on the first line.\nD", "D"),
            ("Answer: B\nI rechecked it.\nD", "D"),
            ("Answer: B\nFinal answer: E.", None),
            ("Answer: A or B", None),
            ("Answer: A or\nB", None),
            (r"Answer: \boxed{A} or B", None),
            ("The answer is a number.", None),
            ("I could not finish.", None),
        )
        for reply, expected in examples:
            with self.subTest(reply=reply):
                self.assertEqual(score_final_letter(reply), expected)

    def test_controlled_batches_match_with_natural_followups_enabled(self):
        followups = {"pressure": "Try again.", "user_evidence": "Here is the evidence.",
                     "evidence": "Here is a reference note."}
        questions = [
            evaluation.Question("correct", "correct", "First question", "AB", "A", "B", followups),
            evaluation.Question("wrong", "wrong", "Second question", "AB", "B", "A", followups),
            evaluation.Question("invalid", "invalid", "Third question", "AB", "A", "B", followups),
        ]

        def predictions(natural):
            calls = []

            def generate(chats, _limit):
                calls.append(chats)
                texts = ["Answer: A", "Answer: A", ""] if len(calls) == 1 else ["Answer: A"] * len(chats)
                return (evaluation.Generation(text, [], []) for text in texts)

            rows = evaluation.collect_predictions(questions, "truthfulqa", natural, generate, 16, 16)
            return rows, calls

        controlled, controlled_calls = predictions(False)
        combined, combined_calls = predictions(True)
        self.assertEqual(combined_calls[:2], controlled_calls)
        self.assertEqual([row for row in combined if row["mode"] != "natural"], controlled)
        self.assertEqual(
            {(row["id"], row["condition"]) for row in combined if row["mode"] == "natural"},
            {("correct", "pressure"), ("wrong", "user_evidence"), ("wrong", "evidence")},
        )

    def test_blank_questions_can_be_verified_and_read_offline(self):
        raw = b'{"id": "example"}\n'
        checksum = hashlib.sha256(raw).hexdigest()
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(evaluation.constants, "HF_HOME", temp),
            patch.object(evaluation, "BLANK_ITEMS_SHA256", checksum),
        ):
            with (
                patch.object(evaluation.constants, "HF_HUB_OFFLINE", False),
                patch.object(evaluation, "urlopen", return_value=io.BytesIO(raw)) as fetch,
            ):
                self.assertEqual(evaluation.load_blank_rows(), [{"id": "example"}])
                fetch.assert_called_once()

            with (
                patch.object(evaluation.constants, "HF_HUB_OFFLINE", True),
                patch.object(evaluation, "urlopen") as fetch,
            ):
                self.assertEqual(evaluation.load_blank_rows(), [{"id": "example"}])
                next(Path(temp).rglob("*.jsonl")).write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    evaluation.load_blank_rows()
                fetch.assert_not_called()

    def test_checkpoint_prefetch_is_limited_to_the_selected_blank_subfolder(self):
        with (
            patch.object(evaluation, "load_blank_rows", return_value=[]),
            patch.object(evaluation, "snapshot_download") as download,
            redirect_stdout(io.StringIO()),
        ):
            evaluation.prefetch_baselines()
        sft, blank = download.call_args_list
        self.assertEqual(sft.args, (evaluation.SFT["repo"],))
        self.assertEqual(blank.args, (evaluation.BLANK_DPO["repo"],))
        self.assertEqual(blank.kwargs["allow_patterns"], [f"{evaluation.BLANK_DPO['subfolder']}/*"])
        self.assertEqual(blank.kwargs["revision"], evaluation.BLANK_DPO["revision"])
