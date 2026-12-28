"""From-scratch decoder-only Transformer (GPT) built in PyTorch.

Follows Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out."
Includes:
  - Token + learned positional embeddings
  - Causal scaled dot-product multi-head self-attention
  - Pre-LayerNorm Transformer blocks with residual connections and ReLU MLPs
  - Dropout regularization, mixed precision option, top-k/temperature sampling
  - Safe checkpoint save/load (weights_only=True) and attention weight inspection
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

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


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.n_embd <= 0 or self.n_head <= 0 or self.n_layer <= 0:
            raise ValueError("n_embd, n_head, and n_layer must all be positive.")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")


PRESETS: dict[str, dict] = {
    "tiny": {
        "block_size": 64,
        "n_embd": 128,
        "n_head": 4,
        "n_layer": 4,
        "dropout": 0.1,
        "batch_size": 32,
        "lr": 1e-3,
        "max_iters": 1500,
        "eval_interval": 250,
    },
    "small": {
        "block_size": 128,
        "n_embd": 256,
        "n_head": 4,
        "n_layer": 4,
        "dropout": 0.2,
        "batch_size": 32,
        "lr": 5e-4,
        "max_iters": 3000,
        "eval_interval": 300,
    },
    "karpathy": {
        "block_size": 256,
        "n_embd": 384,
        "n_head": 6,
        "n_layer": 6,
        "dropout": 0.2,
        "batch_size": 64,
        "lr": 3e-4,
        "max_iters": 5000,
        "eval_interval": 500,
    },
}


class Head(nn.Module):
    """One head of causal scaled dot-product self-attention."""

    def __init__(self, config: GPTConfig, head_size: int) -> None:
        super().__init__()
        self.key = nn.Linear(config.n_embd, head_size, bias=False)
        self.query = nn.Linear(config.n_embd, head_size, bias=False)
        self.value = nn.Linear(config.n_embd, head_size, bias=False)
        self.register_buffer(
            "tril", torch.tril(torch.ones(config.block_size, config.block_size))
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Input shape: (B, T, C)
        _, T, _ = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        head_size = k.shape[-1]

        # Compute attention scores ("affinities") and scale by 1 / sqrt(head_size)
        wei = q @ k.transpose(-2, -1) * (head_size**-0.5)  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)  # (B, T, T)
        attn_weights = wei if return_attn else None

        wei = self.dropout(wei)
        v = self.value(x)  # (B, T, head_size)
        out = wei @ v      # (B, T, head_size)
        return out, attn_weights


class MultiHeadAttention(nn.Module):
    """Multiple causal self-attention heads in parallel + output projection."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        head_size = config.n_embd // config.n_head
        self.heads = nn.ModuleList(
            [Head(config, head_size) for _ in range(config.n_head)]
        )
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        outputs: list[torch.Tensor] = []
        weights: list[torch.Tensor] = []
        for head in self.heads:
            out_h, w_h = head(x, return_attn=return_attn)
            outputs.append(out_h)
            if return_attn and w_h is not None:
                weights.append(w_h)

        out = torch.cat(outputs, dim=-1)  # (B, T, n_embd)
        out = self.dropout(self.proj(out))
        attn_stack = torch.stack(weights, dim=1) if return_attn else None  # (B, n_head, T, T)
        return out, attn_stack


class FeedForward(nn.Module):
    """Per-token MLP: expand 4x, ReLU, project back, dropout."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.ReLU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication (attention) followed by computation (MLP)."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.sa = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Pre-LayerNorm with residual skip connections
        sa_out, attn_w = self.sa(self.ln1(x), return_attn=return_attn)
        x = x + sa_out
        x = x + self.ffwd(self.ln2(x))
        return x, attn_w


class GPTLanguageModel(nn.Module):
    """Decoder-only Transformer language model."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds model block_size {self.config.block_size}."
            )

        tok_emb = self.token_embedding_table(idx)  # (B, T, C)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )  # (T, C)
        x = tok_emb + pos_emb  # (B, T, C)

        all_attn: list[torch.Tensor] = []
        for block in self.blocks:
            x, attn_w = block(x, return_attn=return_attn)
            if return_attn and attn_w is not None:
                all_attn.append(attn_w)

        x = self.ln_f(x)          # (B, T, C)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        if return_attn:
            return logits, loss, all_attn
        return logits, loss

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        if temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        logits = logits / temperature
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            top_vals, _ = torch.topk(logits, k)
            logits = logits.masked_fill(logits < top_vals[:, [-1]], float("-inf"))

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.config.block_size :]
                logits, _ = self(idx_cond)
                idx_next = self._sample_next_token(
                    logits[:, -1, :], temperature=temperature, top_k=top_k
                )
                idx = torch.cat((idx, idx_next), dim=1)
        finally:
            if was_training:
                self.train()
        return idx

    @torch.no_grad()
    def stream_generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> Iterator[int]:
        """Yield generated token IDs one step at a time for batch size 1."""
        if idx.shape[0] != 1:
            raise ValueError(
                f"stream_generate expects batch size 1, got {idx.shape[0]}."
            )
        was_training = self.training
        self.eval()
        try:
            cur = idx
            for _ in range(max_new_tokens):
                idx_cond = cur[:, -self.config.block_size :]
                logits, _ = self(idx_cond)
                idx_next = self._sample_next_token(
                    logits[:, -1, :], temperature=temperature, top_k=top_k
                )
                cur = torch.cat((cur, idx_next), dim=1)
                yield int(idx_next.item())
        finally:
            if was_training:
                self.train()


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _autocast_context(device: str, use_amp: bool):
    if use_amp and device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    eval_iters: int,
    device: str,
    use_amp: bool = False,
) -> dict[str, float]:
    out: dict[str, float] = {}
    model.eval()
    for split_name, split_tensor in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split_tensor, model.config.block_size, batch_size, device)
            with _autocast_context(device, use_amp):
                _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split_name] = float(losses.mean().item())
    model.train()
    return out


def save_checkpoint(
    path: str | Path,
    model: GPTLanguageModel,
    tokenizer: CharTokenizer,
    history: list[dict],
    step: int,
    best_val_loss: float | None = None,
    preset: str | None = None,
    domain: str | None = None,
) -> Path:
    """Save model weights, config, vocab, and training history safely."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "config": asdict(model.config),
        "tokenizer": tokenizer.to_dict(),
        "history": history,
        "step": int(step),
        "best_val_loss": best_val_loss,
        "preset": preset,
    }
    if domain is not None:
        payload["domain"] = domain
    torch.save(payload, out_path)
    history_path = out_path.with_name(f"{out_path.stem}_history.json")
    history_path.write_text(
        json.dumps(
            {
                "model": "gpt",
                "preset": preset,
                "domain": domain,
                "config": asdict(model.config),
                "params": model.count_parameters(),
                "best_val_loss": best_val_loss,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


def load_checkpoint(
    path: str | Path, device: str = "cpu"
) -> tuple[GPTLanguageModel, CharTokenizer, dict]:
    """Load a checkpoint created by save_checkpoint using weights_only=True."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    config = GPTConfig(**ckpt["config"])
    tokenizer = CharTokenizer.from_dict(ckpt["tokenizer"])
    model = GPTLanguageModel(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    meta = {
        "history": ckpt.get("history", []),
        "step": ckpt.get("step", 0),
        "best_val_loss": ckpt.get("best_val_loss"),
        "preset": ckpt.get("preset"),
        "domain": ckpt.get("domain"),
    }
    return model, tokenizer, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a decoder-only GPT from scratch.")
    parser.add_argument(
        "--preset",
        type=str,
        default="small",
        choices=list(PRESETS.keys()),
        help="Hyperparameter preset (default: small, friendly for 4GB GPUs).",
    )
    parser.add_argument("--data", type=str, default=None, help="Path to UTF-8 training text.")
    parser.add_argument("--val-data", type=str, default=None, help="Optional separate UTF-8 validation text.")
    parser.add_argument("--include-unk", action="store_true", help="Reserve an <UNK> token slot in tokenizer.")
    parser.add_argument("--domain", type=str, default=None, help="Optional model role metadata (e.g. 'anomaly').")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--n-embd", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-iters", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--save", type=str, default="checkpoints/gpt.pt")
    parser.add_argument("--resume", type=str, default=None, help="Resume model weights from checkpoint.")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--skip-sample", action="store_true", help="Skip text generation after training.")
    return parser.parse_args()


def _pick(override, preset_dict: dict, key: str):
    return preset_dict[key] if override is None else override


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    preset_cfg = PRESETS[args.preset]
    batch_size = _pick(args.batch_size, preset_cfg, "batch_size")
    lr = _pick(args.lr, preset_cfg, "lr")
    max_iters = _pick(args.max_iters, preset_cfg, "max_iters")
    eval_interval = _pick(args.eval_interval, preset_cfg, "eval_interval")

    text = load_text(args.data)

    start_step = 0
    history: list[dict] = []
    best_val_loss = math.inf

    if args.resume:
        model, tokenizer, meta = load_checkpoint(args.resume, device=device)
        history = list(meta["history"])
        start_step = int(meta["step"])
        if meta["best_val_loss"] is not None:
            best_val_loss = float(meta["best_val_loss"])
        print(f"Resumed weights from {args.resume} at step {start_step}")
    else:
        tokenizer = CharTokenizer.from_text(text, include_unk=args.include_unk)
        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=_pick(args.block_size, preset_cfg, "block_size"),
            n_embd=_pick(args.n_embd, preset_cfg, "n_embd"),
            n_head=_pick(args.n_head, preset_cfg, "n_head"),
            n_layer=_pick(args.n_layer, preset_cfg, "n_layer"),
            dropout=_pick(args.dropout, preset_cfg, "dropout"),
        )
        model = GPTLanguageModel(config).to(device)

    if args.val_data:
        val_text = load_text(args.val_data, auto_download=False)
        train_data = encode_to_tensor(text, tokenizer)
        val_data = encode_to_tensor(val_text, tokenizer)
    else:
        data = encode_to_tensor(text, tokenizer)
        train_data, val_data = split_data(data, train_ratio=0.9)

    n_params = model.count_parameters()
    print(
        f"GPT ({args.preset}) | device={device} | amp={bool(args.amp and device == 'cuda')} | "
        f"params={n_params:,} ({n_params / 1e6:.2f}M) | vocab={tokenizer.vocab_size}"
    )
    print(f"Config: {asdict(model.config)} | batch_size={batch_size} | lr={lr} | max_iters={max_iters}")

    use_scaler = bool(args.amp and device == "cuda" and not torch.cuda.is_bf16_supported())
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    start_time = time.time()
    end_step = start_step + max_iters

    for step in range(start_step, end_step + 1):
        should_eval = (step - start_step) % eval_interval == 0 or step == end_step
        if should_eval:
            losses = estimate_loss(
                model,
                train_data,
                val_data,
                batch_size=batch_size,
                eval_iters=args.eval_iters,
                device=device,
                use_amp=args.amp,
            )
            elapsed = time.time() - start_time
            marker = ""
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(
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
                    best_val_loss=best_val_loss,
                    preset=args.preset,
                    domain=args.domain,
                )
                marker = " *saved best*"

            print(
                f"step {step:5d}/{end_step} | "
                f"train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | "
                f"{elapsed:6.1f}s{marker}"
            )
            history.append(
                {
                    "step": step,
                    "train_loss": round(losses["train"], 5),
                    "val_loss": round(losses["val"], 5),
                }
            )
            if step == end_step:
                break

        xb, yb = get_batch(train_data, model.config.block_size, batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, args.amp):
            _, loss = model(xb, yb)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

    # Ensure history file reflects the final step even if the last step was not a new best.
    history_path = Path(args.save).with_name(f"{Path(args.save).stem}_history.json")
    history_path.write_text(
        json.dumps(
            {
                "model": "gpt",
                "preset": args.preset,
                "domain": args.domain,
                "config": asdict(model.config),
                "params": n_params,
                "best_val_loss": best_val_loss,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Best checkpoint saved to {args.save} (best val loss: {best_val_loss:.4f})")

    if not args.skip_sample:
        print("\n--- Generated Sample ---")
        context = torch.zeros((1, 1), dtype=torch.long, device=device)
        out_ids = model.generate(
            context,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )[0].tolist()
        print(tokenizer.decode(out_ids))


if __name__ == "__main__":
    train(parse_args())
