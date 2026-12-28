"""Unit tests for log anomaly dataset integrity, tokenizer <UNK>, scoring, and metrics."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from anomaly import (
    calibrate_val_thresholds,
    compute_binary_metrics,
    compute_pr_auc,
    compute_roc_auc,
    score_line,
    score_lines_batch,
)
from data_utils import CharTokenizer
from gpt import GPTConfig, GPTLanguageModel
from log_dataset import ANOMALY_CATEGORIES, generate_dataset


class TestLogDatasetIntegrity(unittest.TestCase):
    def test_splits_are_leak_free_and_balanced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta = generate_dataset(
                out_dir=Path(tmp),
                train_lines=140,
                val_lines=40,
                test_normal=30,
                test_hard_normal=10,
                test_per_anomaly=6,
                seed=77,
            )
            train_lines = (Path(tmp) / "train_normal.txt").read_text(encoding="utf-8").splitlines()
            val_lines = (Path(tmp) / "val_normal.txt").read_text(encoding="utf-8").splitlines()
            test_rows = [
                json.loads(ln)
                for ln in (Path(tmp) / "test_labeled.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(train_lines), 140)
            self.assertEqual(len(val_lines), 40)
            self.assertTrue(meta["splits"]["train_normal"]["only_normal"])
            self.assertTrue(meta["splits"]["val_normal"]["only_normal"])

            # Every train/val line must be valid JSON with normal status codes (no 5xx/429/attack strings)
            for ln in train_lines + val_lines:
                obj = json.loads(ln)
                self.assertIn(obj["status"], (200, 201, 204, 304, 400, 401, 404))
                self.assertLessEqual(obj["attempts"], 2)
                self.assertNotIn("<script>", ln)
                self.assertNotIn("UNION SELECT", ln)

            # No exact train/test overlap
            self.assertEqual(len(set(train_lines) & {r["line"] for r in test_rows}), 0)
            cats = {r["category"] for r in test_rows}
            for c in ANOMALY_CATEGORIES:
                self.assertIn(c, cats)

            # Ensure normal test logs share the exact vocabulary of train_normal
            train_chars = set("\n".join(train_lines))
            normal_test_chars = set("".join(r["line"] for r in test_rows if r["label"] == 0))
            self.assertEqual(normal_test_chars - train_chars, set())


class TestTokenizerAndScoring(unittest.TestCase):
    def test_unk_token_flags_oov(self) -> None:
        tok = CharTokenizer.from_text("abc\n", include_unk=True)
        self.assertIsNotNone(tok.unk_id)
        ids, oov = tok.encode_with_oov("a<b'")
        self.assertEqual(oov, [False, True, False, True])
        self.assertEqual(ids[1], tok.unk_id)
        self.assertEqual(ids[3], tok.unk_id)
        restored = CharTokenizer.from_dict(tok.to_dict())
        self.assertEqual(restored.unk_id, tok.unk_id)

    def test_sliding_window_and_batch_match(self) -> None:
        torch.manual_seed(11)
        tok = CharTokenizer.from_text("abcd1234{}\":,\n", include_unk=True)
        cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=12, n_embd=16, n_head=4, n_layer=2, dropout=0.0)
        model = GPTLanguageModel(cfg)
        model.eval()

        # Short line (<= block_size) must match batch scoring identically
        short_line = '{"a":1}'
        s1 = score_line(model, tok, short_line, device="cpu", model_type="gpt", include_per_char=True)
        b1 = score_lines_batch(model, tok, [short_line], device="cpu", model_type="gpt")[0]
        self.assertAlmostEqual(s1["mean_nll"], b1["mean_nll"], places=4)
        self.assertAlmostEqual(s1["eos_nll"], b1["eos_nll"], places=4)
        self.assertEqual(len(s1["per_char"]), len(short_line))
        self.assertAlmostEqual(s1["perplexity"], math.exp(s1["mean_nll"]), places=2)

        # Long line (> block_size) must score every single char via sliding window
        long_line = '{"a":"' + "abcd1234" * 4 + '<>"}'
        s_long = score_line(model, tok, long_line, device="cpu", model_type="gpt", include_per_char=True)
        self.assertEqual(len(s_long["per_char"]), len(long_line))
        self.assertEqual(s_long["oov_count"], 2)
        self.assertIn("<", s_long["oov_chars"])
        self.assertIn(">", s_long["oov_chars"])

    def test_metrics_and_roc_auc(self) -> None:
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        perfect_scores = np.array([0.1, 0.2, 0.3, 0.4, 1.1, 1.2, 1.5, 2.0])
        auc, curve = compute_roc_auc(y, perfect_scores)
        self.assertAlmostEqual(auc, 1.0, places=5)
        self.assertGreaterEqual(len(curve), 2)
        self.assertAlmostEqual(compute_pr_auc(y, perfect_scores), 1.0, places=5)

        m = compute_binary_metrics(y, perfect_scores, threshold=0.9)
        self.assertEqual((m["tp"], m["fp"], m["tn"], m["fn"]), (4, 0, 4, 0))
        self.assertEqual(m["f1"], 1.0)
        self.assertEqual(m["fpr"], 0.0)

        # Threshold calibration uses only normal validation array
        thrs = calibrate_val_thresholds(np.linspace(0.0, 1.0, 101))
        self.assertAlmostEqual(thrs["val_p95"], 0.95, places=3)
        self.assertAlmostEqual(thrs["val_p99"], 0.99, places=3)


if __name__ == "__main__":
    unittest.main()
