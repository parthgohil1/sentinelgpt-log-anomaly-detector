"""Streamlit playground for exploring a trained mini-GPT checkpoint.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch

from gpt import load_checkpoint, resolve_device

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

VIDEO_BENCHMARKS = [
    {"Stage": "1. Bigram baseline", "Approx. Val Loss": 2.49},
    {"Stage": "2. Single-head self-attention", "Approx. Val Loss": 2.40},
    {"Stage": "3. Multi-head self-attention", "Approx. Val Loss": 2.28},
    {"Stage": "4. + Feed-forward network", "Approx. Val Loss": 2.27},
    {"Stage": "5. + Residual connections", "Approx. Val Loss": 2.09},
    {"Stage": "6. + Layer normalization", "Approx. Val Loss": 2.07},
    {"Stage": "7. Scaled up + Dropout (~10.7M)", "Approx. Val Loss": 1.48},
]


@st.cache_resource
def cached_load(ckpt_path: str, mtime: float, device: str):
    del mtime  # part of cache key so retrained checkpoints reload cleanly
    model, tokenizer, meta = load_checkpoint(ckpt_path, device=device)
    model.eval()
    return model, tokenizer, meta


def display_char(ch: str) -> str:
    if ch == "\n":
        return "\\n"
    if ch == " ":
        return "␣"
    if ch == "\t":
        return "\\t"
    return ch


def main() -> None:
    st.set_page_config(page_title="mini-GPT Playground", page_icon="🧠", layout="wide")
    st.title("mini-GPT Playground")
    st.caption(
        "From-scratch decoder-only Transformer inspired by Andrej Karpathy's "
        "\"Let's build GPT: from scratch, in code, spelled out.\""
    )

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(CHECKPOINTS_DIR.glob("*.pt"))

    if not ckpts:
        st.info(
            "No trained checkpoints found in `checkpoints/`. "
            "Train a model first, then refresh this page:"
        )
        st.code(
            "python bigram.py\n"
            "python gpt.py --preset tiny\n"
            "# Or on GPU (RTX 3050 4GB):\n"
            "python gpt.py --preset small --amp",
            language="powershell",
        )
        return

    with st.sidebar:
        st.header("Model")
        selected = st.selectbox(
            "Checkpoint",
            options=[str(p) for p in ckpts],
            format_func=lambda p: Path(p).name,
        )
        device_choice = st.selectbox(
            "Device",
            options=["auto", "cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
        )
        device = resolve_device(device_choice)

        mtime = Path(selected).stat().st_mtime
        model, tokenizer, meta = cached_load(selected, mtime, device)

        st.metric("Parameters", f"{model.count_parameters():,}")
        best_val = meta.get("best_val_loss")
        st.metric("Best Val Loss", f"{best_val:.4f}" if best_val is not None else "n/a")
        st.json(
            {
                "preset": meta.get("preset"),
                "step": meta.get("step"),
                "block_size": model.config.block_size,
                "n_embd": model.config.n_embd,
                "n_head": model.config.n_head,
                "n_layer": model.config.n_layer,
                "vocab_size": tokenizer.vocab_size,
            }
        )

    tab_gen, tab_curves, tab_attn = st.tabs(
        ["Generate", "Training Curves", "Attention Inspector"]
    )

    with tab_gen:
        col1, col2, col3 = st.columns(3)
        with col1:
            max_new_tokens = st.slider("Max new tokens", 20, 800, 300, step=20)
        with col2:
            temperature = st.slider("Temperature (0 = greedy)", 0.0, 1.5, 0.8, step=0.05)
        with col3:
            top_k = st.slider("Top-k (0 = off)", 0, tokenizer.vocab_size, min(40, tokenizer.vocab_size))

        starter = st.selectbox(
            "Quick starter prompt",
            ["ROMEO:\n", "JULIET:\n", "First Citizen:\n", "To be, or not to be", "Custom"],
        )
        default_prompt = "" if starter == "Custom" else starter
        prompt = st.text_area("Prompt", value=default_prompt, height=100)
        skip_unknown = st.checkbox("Ignore characters outside vocabulary", value=True)
        seed = st.number_input("Seed (0 for random)", min_value=0, value=0, step=1)

        if st.button("Generate text", type="primary"):
            try:
                if seed > 0:
                    torch.manual_seed(int(seed))
                ids = tokenizer.encode(prompt, skip_unknown=skip_unknown) if prompt else [0]
                if not ids:
                    ids = [0]
                context = torch.tensor([ids], dtype=torch.long, device=device)
                t0 = time.time()
                out_ids = model.generate(
                    context,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k if top_k > 0 else None,
                )[0].tolist()
                dt = max(time.time() - t0, 1e-6)
                st.caption(f"Generated {max_new_tokens} tokens in {dt:.2f}s ({max_new_tokens/dt:.1f} tok/s)")
                st.code(tokenizer.decode(out_ids), language="text")
            except ValueError as exc:
                st.error(str(exc))

    with tab_curves:
        history_files = sorted(CHECKPOINTS_DIR.glob("*_history.json"))
        rows: list[dict] = []
        for hf in history_files:
            payload = json.loads(hf.read_text(encoding="utf-8"))
            label = f"{hf.stem} ({payload.get('model', 'model')})"
            for entry in payload.get("history", []):
                rows.append(
                    {
                        "run": label,
                        "step": entry["step"],
                        "split": "train",
                        "loss": entry["train_loss"],
                    }
                )
                rows.append(
                    {
                        "run": label,
                        "step": entry["step"],
                        "split": "val",
                        "loss": entry["val_loss"],
                    }
                )

        if rows:
            df = pd.DataFrame(rows)
            chart = (
                alt.Chart(df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("step:Q", title="Training Step"),
                    y=alt.Y("loss:Q", title="Cross-Entropy Loss"),
                    color=alt.Color("run:N", title="Run"),
                    strokeDash=alt.StrokeDash("split:N", title="Split"),
                    tooltip=["run", "split", "step", "loss"],
                )
                .properties(height=360)
                .interactive()
            )
            st.altair_chart(chart, width="stretch")
        else:
            st.info("No `*_history.json` files found yet.")

        st.subheader("Lecture Reference Progression (Tiny Shakespeare)")
        st.dataframe(pd.DataFrame(VIDEO_BENCHMARKS), hide_index=True, width="stretch")

    with tab_attn:
        st.write(
            "Inspect the lower-triangular causal self-attention matrix (`wei`) for any prompt. "
            "Each row shows where a token attends among itself and earlier tokens."
        )
        attn_text = st.text_input(
            "Text to inspect (max 40 characters shown)",
            value="ROMEO: O speak again!",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            layer_idx = st.slider("Layer", 0, model.config.n_layer - 1, 0)
        with c2:
            head_mode = st.selectbox(
                "Head",
                options=["Mean across heads"] + [f"Head {h}" for h in range(model.config.n_head)],
            )
        with c3:
            show_values = st.checkbox("Show weight labels", value=False)

        ids = tokenizer.encode(attn_text, skip_unknown=True)
        max_len = min(40, model.config.block_size)
        ids = ids[:max_len]
        if not ids:
            st.warning("Enter at least one character present in the model vocabulary.")
        else:
            idx = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.no_grad():
                _, _, all_attn = model(idx, return_attn=True)
            layer_attn = all_attn[layer_idx][0]  # (n_head, T, T)
            if head_mode == "Mean across heads":
                matrix = layer_attn.mean(dim=0).cpu().numpy()
            else:
                h_idx = int(head_mode.split()[-1])
                matrix = layer_attn[h_idx].cpu().numpy()

            labels = [f"{i}:{display_char(tokenizer.decode([tid]))}" for i, tid in enumerate(ids)]
            cells = []
            for q_i, q_lbl in enumerate(labels):
                for k_i, k_lbl in enumerate(labels):
                    cells.append(
                        {
                            "Query": q_lbl,
                            "Key": k_lbl,
                            "q_pos": q_i,
                            "k_pos": k_i,
                            "weight": round(float(matrix[q_i, k_i]), 4),
                        }
                    )
            attn_df = pd.DataFrame(cells)
            base = alt.Chart(attn_df).encode(
                x=alt.X("Key:N", sort=labels, title="Attended Key Token (past)"),
                y=alt.Y("Query:N", sort=labels, title="Query Token (current)"),
                tooltip=["Query", "Key", "weight"],
            )
            heatmap = base.mark_rect().encode(
                color=alt.Color(
                    "weight:Q",
                    scale=alt.Scale(scheme="viridis", domain=[0.0, 1.0]),
                    title="Weight",
                )
            )
            if show_values and len(ids) <= 20:
                text_layer = base.mark_text(fontSize=9).encode(
                    text=alt.Text("weight:Q", format=".2f"),
                    color=alt.condition(
                        alt.datum.weight > 0.5, alt.value("black"), alt.value("white")
                    ),
                )
                heatmap = heatmap + text_layer

            st.altair_chart(heatmap.properties(height=520), width="stretch")


if __name__ == "__main__":
    main()
