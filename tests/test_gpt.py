"""Unit tests for mini-GPT components, masking invariants, and checkpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from bigram import BigramLanguageModel
from data_utils import CharTokenizer, get_batch, split_data
from gpt import PRESETS, GPTConfig, GPTLanguageModel, load_checkpoint, save_checkpoint
from self_attention_steps import (
    self_attention_v1,
    self_attention_v2,
    self_attention_v3,
    self_attention_v4,
)


class TestDataUtils(unittest.TestCase):
    def test_tokenizer_round_trip(self) -> None:
        text = "To be, or not to be:\nThat is the question."
        tok = CharTokenizer.from_text(text)
        ids = tok.encode(text)
        self.assertEqual(tok.decode(ids), text)
        self.assertEqual(CharTokenizer.from_dict(tok.to_dict()).chars, tok.chars)

    def test_tokenizer_unknown_char(self) -> None:
        tok = CharTokenizer.from_text("abc")
        with self.assertRaises(ValueError):
            tok.encode("az")
        self.assertEqual(tok.encode("az", skip_unknown=True), [0])

    def test_split_and_batch_alignment(self) -> None:
        data = torch.arange(100, dtype=torch.long)
        train_d, val_d = split_data(data, 0.8)
        self.assertEqual(len(train_d), 80)
        self.assertEqual(len(val_d), 20)

        x, y = get_batch(train_d, block_size=8, batch_size=5, device="cpu")
        self.assertEqual(x.shape, (5, 8))
        self.assertEqual(y.shape, (5, 8))
        # Every target must be shifted forward by exactly one token
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))

        with self.assertRaises(ValueError):
            get_batch(torch.arange(5), block_size=5, batch_size=2, device="cpu")


class TestSelfAttentionSteps(unittest.TestCase):
    def test_v1_v2_v3_match(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(3, 6, 12)
        a = self_attention_v1(x)
        b = self_attention_v2(x)
        c = self_attention_v3(x)
        self.assertTrue(torch.allclose(a, b, atol=1e-6))
        self.assertTrue(torch.allclose(a, c, atol=1e-6))

    def test_v4_is_causal_and_normalized(self) -> None:
        x = torch.randn(2, 6, 12)
        out, wei = self_attention_v4(x, head_size=8)
        self.assertEqual(out.shape, (2, 6, 8))
        self.assertEqual(wei.shape, (2, 6, 6))
        row_sums = wei.sum(dim=-1)
        self.assertTrue(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5))
        upper = torch.triu(wei, diagonal=1)
        self.assertTrue(torch.allclose(upper, torch.zeros_like(upper)))


class TestModels(unittest.TestCase):
    def test_bigram_forward_and_generate(self) -> None:
        model = BigramLanguageModel(vocab_size=20)
        x = torch.randint(0, 20, (4, 8))
        y = torch.randint(0, 20, (4, 8))
        logits, loss = model(x, y)
        self.assertEqual(logits.shape, (32, 20))
        self.assertTrue(torch.isfinite(loss))
        gen = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=10)
        self.assertEqual(gen.shape, (1, 11))

    def test_karpathy_preset_param_count(self) -> None:
        p = PRESETS["karpathy"]
        cfg = GPTConfig(
            vocab_size=65,
            block_size=p["block_size"],
            n_embd=p["n_embd"],
            n_head=p["n_head"],
            n_layer=p["n_layer"],
            dropout=p["dropout"],
        )
        model = GPTLanguageModel(cfg)
        n_params = model.count_parameters()
        # Video GPT with vocab=65 has ~10.78M parameters
        self.assertGreater(n_params, 10_500_000)
        self.assertLess(n_params, 11_000_000)

    def test_causal_mask_and_attention_output(self) -> None:
        torch.manual_seed(42)
        cfg = GPTConfig(vocab_size=16, block_size=12, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
        model = GPTLanguageModel(cfg)
        model.eval()

        x1 = torch.randint(0, 16, (2, 10))
        x2 = x1.clone()
        x2[:, 5:] = (x2[:, 5:] + 1) % 16  # perturb future tokens

        logits1, _, all_attn = model(x1, return_attn=True)
        logits2, _ = model(x2)

        # Past logits [0..4] must be completely invariant to changes at [5..9]
        self.assertTrue(torch.allclose(logits1[:, :5, :], logits2[:, :5, :], atol=1e-6))
        self.assertEqual(len(all_attn), cfg.n_layer)
        for w in all_attn:
            self.assertEqual(w.shape, (2, cfg.n_head, 10, 10))
            self.assertTrue(torch.allclose(w.sum(dim=-1), torch.ones(2, cfg.n_head, 10), atol=1e-5))
            self.assertTrue(torch.allclose(torch.triu(w, diagonal=1), torch.zeros_like(w)))

    def test_backward_and_generation_and_checkpoint(self) -> None:
        torch.manual_seed(7)
        tok = CharTokenizer.from_text("abcdefghij")
        cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_embd=16, n_head=4, n_layer=2, dropout=0.1)
        model = GPTLanguageModel(cfg)

        x = torch.randint(0, tok.vocab_size, (3, 8))
        y = torch.randint(0, tok.vocab_size, (3, 8))
        _, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad for {name}")

        prompt = torch.tensor([[0, 1, 2]], dtype=torch.long)
        g1 = model.generate(prompt, max_new_tokens=6, temperature=0.0)
        g2 = list(model.stream_generate(prompt, max_new_tokens=6, temperature=0.0))
        self.assertEqual(g1.shape, (1, 9))
        self.assertEqual(g1[0, 3:].tolist(), g2)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "test.pt"
            save_checkpoint(ckpt_path, model, tok, history=[], step=1, best_val_loss=float(loss.item()), preset="test")
            loaded, loaded_tok, meta = load_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(loaded_tok.chars, tok.chars)
            self.assertEqual(meta["step"], 1)
            model.eval()
            loaded.eval()
            with torch.no_grad():
                l1, _ = model(x)
                l2, _ = loaded(x)
            self.assertTrue(torch.allclose(l1, l2, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
