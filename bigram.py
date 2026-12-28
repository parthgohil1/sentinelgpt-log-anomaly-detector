"""Baseline Bigram Language Model (first stage of Karpathy's GPT walkthrough)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

from data_utils import (
    CharTokenizer,
    encode_to_tensor,
    get_batch,
    load_text,
    split_data,
)


class BigramLanguageModel(nn.Module):
    """Predicts the next character using only the current character."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # idx and targets are both (B, T) tensors of integer token IDs
        logits = self.token_embedding_table(idx)  # (B, T, C) where C = vocab_size

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]  # focus on the last time step: (B, C)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    model.eval()
    for split_name, split_tensor in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split_tensor, block_size, batch_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split_name] = float(losses.mean().item())
    model.train()
    return out


def save_bigram_checkpoint(
    path: str | Path,
    model: BigramLanguageModel,
    tokenizer: CharTokenizer,
    history: list[dict],
    step: int,
    best_val_loss: float | None = None,
) -> Path:
    """Save Bigram weights, tokenizer, and history safely (weights_only=True)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": "bigram",
        "model_state_dict": model.state_dict(),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer": tokenizer.to_dict(),
        "history": history,
        "step": int(step),
        "best_val_loss": best_val_loss,
    }
    torch.save(payload, out_path)
    return out_path


def load_bigram_checkpoint(
    path: str | Path, device: str = "cpu"
) -> tuple[BigramLanguageModel, CharTokenizer, dict]:
    """Load a Bigram checkpoint saved by save_bigram_checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    tokenizer = CharTokenizer.from_dict(ckpt["tokenizer"])
    model = BigramLanguageModel(tokenizer.vocab_size).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    meta = {
        "model_type": "bigram",
        "history": ckpt.get("history", []),
        "step": ckpt.get("step", 0),
        "best_val_loss": ckpt.get("best_val_loss"),
    }
    return model, tokenizer, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the baseline Bigram model.")
    parser.add_argument("--data", type=str, default=None, help="Path to text corpus.")
    parser.add_argument("--val-data", type=str, default=None, help="Optional separate validation text file.")
    parser.add_argument("--include-unk", action="store_true", help="Reserve an <UNK> token slot in tokenizer.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--max-iters", type=int, default=3000)
    parser.add_argument("--eval-interval", type=int, default=300)
    parser.add_argument("--eval-iters", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--save", type=str, default=None, help="Optional path to save Bigram .pt checkpoint.")
    parser.add_argument(
        "--save-history",
        type=str,
        default="checkpoints/bigram_history.json",
        help="Where to write JSON loss history.",
    )
    parser.add_argument("--skip-sample", action="store_true", help="Skip printing generated sample.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    text = load_text(args.data)
    tokenizer = CharTokenizer.from_text(text, include_unk=args.include_unk)
    if args.val_data:
        val_text = load_text(args.val_data, auto_download=False)
        train_data = encode_to_tensor(text, tokenizer)
        val_data = encode_to_tensor(val_text, tokenizer)
    else:
        data = encode_to_tensor(text, tokenizer)
        train_data, val_data = split_data(data, train_ratio=0.9)

    model = BigramLanguageModel(tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Bigram baseline | device={device} | vocab={tokenizer.vocab_size} | params={n_params:,}")

    history: list[dict[str, float | int]] = []
    best_val = float("inf")
    start = time.time()

    for step in range(args.max_iters + 1):
        if step % args.eval_interval == 0 or step == args.max_iters:
            losses = estimate_loss(
                model,
                train_data,
                val_data,
                args.block_size,
                args.batch_size,
                args.eval_iters,
                device,
            )
            elapsed = time.time() - start
            marker = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                if args.save:
                    save_bigram_checkpoint(
                        args.save,
                        model=model,
                        tokenizer=tokenizer,
                        history=history
                        + [
                            {
                                "step": step,
                                "train_loss": round(losses["train"], 5),
                                "val_loss": round(losses["val"], 5),
                            }
                        ],
                        step=step,
                        best_val_loss=best_val,
                    )
                    marker = " *saved best*"
            print(
                f"step {step:4d}/{args.max_iters} | "
                f"train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | "
                f"{elapsed:.1f}s{marker}"
            )
            history.append(
                {
                    "step": step,
                    "train_loss": round(losses["train"], 5),
                    "val_loss": round(losses["val"], 5),
                }
            )
            if step == end_step_val(args.max_iters):
                break

        xb, yb = get_batch(train_data, args.block_size, args.batch_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    if args.save_history:
        out_path = Path(args.save_history)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "model": "bigram",
                    "vocab_size": tokenizer.vocab_size,
                    "params": n_params,
                    "best_val_loss": best_val,
                    "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved history to {out_path}")

    if not args.skip_sample:
        context = torch.zeros((1, 1), dtype=torch.long, device=device)
        sample = tokenizer.decode(model.generate(context, max_new_tokens=args.max_new_tokens)[0].tolist())
        print("\n--- Generated Sample ---")
        print(sample)


def end_step_val(max_iters: int) -> int:
    return max_iters


if __name__ == "__main__":
    main()
