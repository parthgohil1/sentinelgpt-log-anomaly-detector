"""Generate text from a trained mini-GPT checkpoint."""

from __future__ import annotations

import argparse
import sys
import time

import torch

from gpt import load_checkpoint, resolve_device


def generate_once(
    model,
    tokenizer,
    device: str,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    skip_unknown: bool,
    stream: bool,
) -> str:
    if prompt:
        ids = tokenizer.encode(prompt, skip_unknown=skip_unknown)
        if not ids:
            ids = [0]
    else:
        ids = [0]

    context = torch.tensor([ids], dtype=torch.long, device=device)
    if prompt and stream:
        print(tokenizer.decode(ids), end="", flush=True)

    t0 = time.time()
    generated_ids: list[int] = []
    if stream:
        for tok_id in model.stream_generate(
            context,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        ):
            generated_ids.append(tok_id)
            print(tokenizer.decode([tok_id]), end="", flush=True)
        print()
    else:
        out = model.generate(
            context,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )[0].tolist()
        generated_ids = out[len(ids) :]
        print(tokenizer.decode(out))

    elapsed = max(time.time() - t0, 1e-6)
    print(
        f"\n[{len(generated_ids)} tokens in {elapsed:.2f}s "
        f"({len(generated_ids) / elapsed:.1f} tok/s)]",
        file=sys.stderr,
    )
    return tokenizer.decode(ids + generated_ids)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a saved GPT checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/gpt.pt")
    parser.add_argument("--prompt", type=str, default="ROMEO:\n")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--skip-unknown", action="store_true")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--interactive", action="store_true", help="Loop over prompts interactively.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    model, tokenizer, meta = load_checkpoint(args.checkpoint, device=device)
    model.eval()
    print(
        f"Loaded {args.checkpoint} | params={model.count_parameters():,} | "
        f"step={meta['step']} | best_val={meta['best_val_loss']} | device={device}"
    )

    if not args.interactive:
        generate_once(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            skip_unknown=args.skip_unknown,
            stream=not args.no_stream,
        )
        return

    print("Interactive mode (press Ctrl+C or submit 'exit' to quit).")
    while True:
        try:
            prompt = input("\nPrompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip().lower() in {"exit", "quit"}:
            break
        try:
            generate_once(
                model=model,
                tokenizer=tokenizer,
                device=device,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k if args.top_k > 0 else None,
                skip_unknown=args.skip_unknown,
                stream=not args.no_stream,
            )
        except ValueError as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
