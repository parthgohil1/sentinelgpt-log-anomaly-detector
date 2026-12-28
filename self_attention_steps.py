"""Interactive walkthrough of Self-Attention v1 -> v2 -> v3 -> v4.

Mirrors the core derivation in Andrej Karpathy's "Let's build GPT: from scratch":
  - v1: Nested Python loops averaging past context vectors
  - v2: Batched matrix multiply with a normalized lower-triangular mask
  - v3: Masked softmax (-inf on future tokens)
  - v4: Single-head scaled dot-product self-attention with Key, Query, Value
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F


def self_attention_v1(x: torch.Tensor) -> torch.Tensor:
    """Average past tokens (including current) using explicit loops."""
    B, T, C = x.shape
    xbow = torch.zeros((B, T, C), dtype=x.dtype, device=x.device)
    for b in range(B):
        for t in range(T):
            xprev = x[b, : t + 1]  # (t+1, C)
            xbow[b, t] = torch.mean(xprev, dim=0)
    return xbow


def self_attention_v2(x: torch.Tensor) -> torch.Tensor:
    """Same causal average via lower-triangular matrix multiplication."""
    _, T, _ = x.shape
    wei = torch.tril(torch.ones(T, T, dtype=x.dtype, device=x.device))
    wei = wei / wei.sum(dim=1, keepdim=True)
    return wei @ x  # (T, T) @ (B, T, C) -> (B, T, C)


def self_attention_v3(x: torch.Tensor) -> torch.Tensor:
    """Same causal average expressed with masked_fill(-inf) and softmax."""
    _, T, _ = x.shape
    tril = torch.tril(torch.ones(T, T, dtype=x.dtype, device=x.device))
    wei = torch.zeros((T, T), dtype=x.dtype, device=x.device)
    wei = wei.masked_fill(tril == 0, float("-inf"))
    wei = F.softmax(wei, dim=-1)
    return wei @ x


def self_attention_v4(
    x: torch.Tensor, head_size: int = 16, seed: int = 1337
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-head scaled dot-product self-attention (Q, K, V)."""
    torch.manual_seed(seed)
    _, T, C = x.shape
    key = nn.Linear(C, head_size, bias=False)
    query = nn.Linear(C, head_size, bias=False)
    value = nn.Linear(C, head_size, bias=False)

    k = key(x)    # (B, T, head_size)
    q = query(x)  # (B, T, head_size)
    v = value(x)  # (B, T, head_size)

    # Scale by 1 / sqrt(head_size) so dot-product variance stays near 1
    wei = q @ k.transpose(-2, -1) * (head_size**-0.5)  # (B, T, T)
    tril = torch.tril(torch.ones(T, T, dtype=x.dtype, device=x.device))
    wei = wei.masked_fill(tril == 0, float("-inf"))
    wei = F.softmax(wei, dim=-1)
    out = wei @ v  # (B, T, head_size)
    return out, wei


def main() -> None:
    torch.manual_seed(1337)
    B, T, C = 4, 8, 32
    x = torch.randn(B, T, C)

    xbow1 = self_attention_v1(x)
    xbow2 = self_attention_v2(x)
    xbow3 = self_attention_v3(x)

    assert torch.allclose(xbow1, xbow2, atol=1e-6), "v1 and v2 diverged!"
    assert torch.allclose(xbow1, xbow3, atol=1e-6), "v1 and v3 diverged!"
    print("v1 == v2 == v3 verified (max abs diff:", (xbow1 - xbow3).abs().max().item(), ")")

    head_size = 16
    out, wei = self_attention_v4(x, head_size=head_size)
    print(f"\nv4 output shape: {tuple(out.shape)} | attention matrix shape: {tuple(wei.shape)}")
    print("\nAttention weights for batch 0 (rows sum to 1, upper triangle is 0):")
    print(wei[0].detach().round(decimals=3))

    # Show why scaling by 1 / sqrt(head_size) matters
    k_rand = torch.randn(B, T, head_size)
    q_rand = torch.randn(B, T, head_size)
    unscaled_wei = q_rand @ k_rand.transpose(-2, -1)
    scaled_wei = unscaled_wei * (head_size**-0.5)
    print(
        f"\nVariance check (head_size={head_size}): "
        f"k.var={k_rand.var():.3f}, q.var={q_rand.var():.3f}, "
        f"unscaled wei.var={unscaled_wei.var():.3f}, scaled wei.var={scaled_wei.var():.3f}"
    )


if __name__ == "__main__":
    main()
