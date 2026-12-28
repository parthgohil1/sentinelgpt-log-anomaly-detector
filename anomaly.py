"""Perplexity & per-character surprise scoring plus leak-free binary evaluation metrics.

Supports both ``GPTLanguageModel`` (with sliding window for lines exceeding ``block_size``)
and ``BigramLanguageModel`` as a fair baseline comparison.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from data_utils import CharTokenizer


def _display_char(ch: str) -> str:
    if ch == "\n":
        return "↵"
    if ch == "\r":
        return "␍"
    if ch == "\t":
        return "⇥"
    if ch == " ":
        return "␣"
    return ch


def _encode_line_with_boundaries(
    text: str, tokenizer: CharTokenizer
) -> tuple[list[int], list[bool], str, bool]:
    """Wrap line with leading/trailing newlines if present in vocab so line start & end are scored."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    has_nl = "\n" in tokenizer.stoi
    body_ids, body_oov = tokenizer.encode_with_oov(cleaned) if tokenizer.unk_id is not None else (
        tokenizer.encode(cleaned, skip_unknown=False),
        [False] * len(cleaned),
    )
    if has_nl:
        nl_id = tokenizer.stoi["\n"]
        return [nl_id] + body_ids + [nl_id], [False] + body_oov + [False], cleaned, True
    return body_ids, body_oov, cleaned, False


@torch.no_grad()
def _forward_next_token_nll(
    model: torch.nn.Module,
    seq_ids: list[int],
    device: str,
    model_type: str = "gpt",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (target_nlls, target_probs, pred_top_ids) for positions 1..len(seq_ids)-1.

    Uses a sliding window when ``len(seq_ids) - 1 > block_size`` so every character in a
    long payload is scored with maximum prior context rather than silently truncated.
    """
    n_targets = len(seq_ids) - 1
    if n_targets <= 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64), np.array([], dtype=np.int64)

    nlls = np.empty(n_targets, dtype=np.float64)
    probs_out = np.empty(n_targets, dtype=np.float64)
    pred_ids = np.empty(n_targets, dtype=np.int64)

    was_training = model.training
    model.eval()
    try:
        if model_type == "bigram":
            inp = torch.tensor([seq_ids[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor(seq_ids[1:], dtype=torch.long, device=device)
            logits, _ = model(inp)
            logits = logits.view(n_targets, -1).float()
            log_probs = F.log_softmax(logits, dim=-1)
            t_lp = log_probs[torch.arange(n_targets, device=device), tgt]
            nlls[:] = (-t_lp).cpu().numpy()
            probs_out[:] = torch.exp(t_lp).cpu().numpy()
            pred_ids[:] = torch.argmax(logits, dim=-1).cpu().numpy()
            return nlls, probs_out, pred_ids

        block_size = int(model.config.block_size)
        if n_targets <= block_size:
            inp = torch.tensor([seq_ids[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor(seq_ids[1:], dtype=torch.long, device=device)
            logits, _ = model(inp)
            logits = logits[0].float()
            log_probs = F.log_softmax(logits, dim=-1)
            t_lp = log_probs[torch.arange(n_targets, device=device), tgt]
            nlls[:] = (-t_lp).cpu().numpy()
            probs_out[:] = torch.exp(t_lp).cpu().numpy()
            pred_ids[:] = torch.argmax(logits, dim=-1).cpu().numpy()
            return nlls, probs_out, pred_ids

        # Sliding window with 50% stride overlap so targets past block_size keep rich context.
        stride = max(1, block_size // 2)
        filled = 0
        # First window covers targets [0 .. block_size - 1]
        end = block_size
        while filled < n_targets:
            start = max(0, end - block_size)
            win_inp = seq_ids[start:end]
            win_tgt = seq_ids[start + 1 : end + 1]
            inp = torch.tensor([win_inp], dtype=torch.long, device=device)
            tgt = torch.tensor(win_tgt, dtype=torch.long, device=device)
            logits, _ = model(inp)
            logits = logits[0].float()
            log_probs = F.log_softmax(logits, dim=-1)
            t_lp = log_probs[torch.arange(len(win_tgt), device=device), tgt]

            offset = filled - start
            nlls[filled:end] = (-t_lp[offset:]).cpu().numpy()
            probs_out[filled:end] = torch.exp(t_lp[offset:]).cpu().numpy()
            pred_ids[filled:end] = torch.argmax(logits[offset:], dim=-1).cpu().numpy()
            filled = end
            end = min(n_targets, end + stride)
        return nlls, probs_out, pred_ids
    finally:
        if was_training:
            model.train()


def _extract_anomalous_spans(
    per_char: list[dict[str, Any]], nll_threshold: float = 2.8, max_spans: int = 5
) -> list[dict[str, Any]]:
    """Group contiguous high-surprise characters into readable suspicious substrings."""
    spans: list[dict[str, Any]] = []
    start: int | None = None
    peak = 0.0
    total = 0.0

    for item in per_char:
        is_hot = item["nll"] >= nll_threshold or item["is_oov"]
        if is_hot:
            if start is None:
                start = item["index"]
                peak = item["nll"]
                total = item["nll"]
            else:
                peak = max(peak, item["nll"])
                total += item["nll"]
        elif start is not None:
            end = item["index"]
            length = end - start
            text_slice = "".join(c["char"] for c in per_char[start:end])
            spans.append(
                {
                    "start": start,
                    "end": end,
                    "text": text_slice,
                    "peak_nll": round(peak, 3),
                    "mean_nll": round(total / length, 3),
                }
            )
            start = None

    if start is not None:
        end = len(per_char)
        length = end - start
        text_slice = "".join(c["char"] for c in per_char[start:end])
        spans.append(
            {
                "start": start,
                "end": end,
                "text": text_slice,
                "peak_nll": round(peak, 3),
                "mean_nll": round(total / length, 3),
            }
        )

    spans.sort(key=lambda s: (s["peak_nll"], s["mean_nll"], len(s["text"])), reverse=True)
    return spans[:max_spans]


def score_line(
    model: torch.nn.Module,
    tokenizer: CharTokenizer,
    text: str,
    device: str = "cpu",
    model_type: str = "gpt",
    include_per_char: bool = True,
    val_stats: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Score one log line with overall perplexity + per-character surprise metrics."""
    t0 = time.perf_counter()
    seq_ids, seq_oov, cleaned, has_nl = _encode_line_with_boundaries(text, tokenizer)
    if len(seq_ids) < 2:
        raise ValueError("Log line must contain at least 1 character.")

    nlls, probs, pred_ids = _forward_next_token_nll(model, seq_ids, device, model_type=model_type)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # All target positions include trailing newline boundary when has_nl=True
    mean_nll = float(np.mean(nlls))
    max_nll = float(np.max(nlls))
    p95_nll = float(np.percentile(nlls, 95))
    k = min(8, len(nlls))
    top8_nll = float(np.mean(np.sort(nlls)[-k:]))
    eos_nll = float(nlls[-1]) if has_nl else 0.0
    ppl = float(math.exp(min(mean_nll, 30.0)))

    body_len = len(cleaned)
    body_nlls = nlls[:body_len]
    body_probs = probs[:body_len]
    body_preds = pred_ids[:body_len]
    body_oov = seq_oov[1 : 1 + body_len] if has_nl else seq_oov[1:]

    oov_chars: list[str] = []
    if has_nl:
        for ch, flag in zip(cleaned, body_oov):
            if flag and ch not in oov_chars:
                oov_chars.append(ch)
        oov_count = int(sum(body_oov))
    else:
        oov_count = 0

    hybrid_score = float(0.45 * mean_nll + 0.55 * top8_nll)
    if val_stats and val_stats.get("mean_nll_std", 0) > 1e-9 and val_stats.get("top8_nll_std", 0) > 1e-9:
        z_mean = (mean_nll - val_stats["mean_nll_mean"]) / max(val_stats["mean_nll_std"], 0.02)
        z_top8 = (top8_nll - val_stats["top8_nll_mean"]) / max(val_stats["top8_nll_std"], 0.15)
        # Floor eos_nll_std so near-deterministic '}\n' endings do not explode z-scores to 40,000+
        z_eos = (eos_nll - val_stats["eos_nll_mean"]) / max(val_stats["eos_nll_std"], 0.25)
        hybrid_score = float(0.4 * z_mean + 0.4 * z_top8 + 0.2 * max(0.0, z_eos))

    result: dict[str, Any] = {
        "line": cleaned,
        "chars_scored": int(len(nlls)),
        "mean_nll": round(mean_nll, 5),
        "perplexity": round(ppl, 3),
        "p95_nll": round(p95_nll, 5),
        "top8_nll": round(top8_nll, 5),
        "max_nll": round(max_nll, 5),
        "eos_nll": round(eos_nll, 5),
        "hybrid_score": round(hybrid_score, 5),
        "oov_count": oov_count,
        "oov_chars": oov_chars,
        "latency_ms": round(elapsed_ms, 2),
    }

    if include_per_char:
        per_char: list[dict[str, Any]] = []
        for idx, ch in enumerate(cleaned):
            if idx < len(body_nlls):
                nll_val = float(body_nlls[idx])
                prob_val = float(body_probs[idx])
                pred_tok = tokenizer.decode([int(body_preds[idx])])
                is_oov = bool(body_oov[idx]) if idx < len(body_oov) else False
            else:
                nll_val = 0.0
                prob_val = 1.0
                pred_tok = ch
                is_oov = False
            norm = max(0.0, min(1.0, nll_val / 6.5))
            per_char.append(
                {
                    "index": idx,
                    "char": ch,
                    "display": _display_char(ch),
                    "nll": round(nll_val, 3),
                    "ppl": round(math.exp(min(nll_val, 20.0)), 2),
                    "prob": round(prob_val, 5),
                    "expected_char": pred_tok,
                    "expected_display": _display_char(pred_tok) if len(pred_tok) == 1 else pred_tok,
                    "is_oov": is_oov,
                    "surprise_norm": round(norm, 3),
                }
            )
        result["per_char"] = per_char
        result["top_anomalous_spans"] = _extract_anomalous_spans(per_char, nll_threshold=2.8, max_spans=5)

    return result


@torch.no_grad()
def score_lines_batch(
    model: torch.nn.Module,
    tokenizer: CharTokenizer,
    lines: list[str],
    device: str = "cpu",
    model_type: str = "gpt",
    batch_size: int = 32,
) -> list[dict[str, float]]:
    """Fast metric-only batch scoring for evaluation/calibration (exact match to single-line scores)."""
    results: list[dict[str, float]] = [{} for _ in lines]
    # Bucket normal-length lines that fit inside block_size for fast GPU batching; fall back to score_line for long lines.
    max_seq_len = int(model.config.block_size) + 1 if model_type == "gpt" else 4096
    short_indices: list[int] = []
    short_seqs: list[list[int]] = []
    short_oovs: list[int] = []

    for i, line in enumerate(lines):
        seq_ids, seq_oov, _, has_nl = _encode_line_with_boundaries(line, tokenizer)
        if len(seq_ids) < 2:
            results[i] = {"mean_nll": 0.0, "perplexity": 1.0, "p95_nll": 0.0, "top8_nll": 0.0, "max_nll": 0.0, "eos_nll": 0.0, "oov_count": 0}
            continue
        if len(seq_ids) <= max_seq_len and model_type == "gpt":
            short_indices.append(i)
            short_seqs.append(seq_ids)
            short_oovs.append(int(sum(seq_oov)))
        else:
            s = score_line(model, tokenizer, line, device=device, model_type=model_type, include_per_char=False)
            results[i] = {
                "mean_nll": float(s["mean_nll"]),
                "perplexity": float(s["perplexity"]),
                "p95_nll": float(s["p95_nll"]),
                "top8_nll": float(s["top8_nll"]),
                "max_nll": float(s["max_nll"]),
                "eos_nll": float(s["eos_nll"]),
                "oov_count": int(s["oov_count"]),
            }

    if short_seqs:
        was_training = model.training
        model.eval()
        try:
            # Sort by length to minimize padding waste (causal mask ensures padding at the right never affects earlier positions!)
            order = sorted(range(len(short_seqs)), key=lambda idx: len(short_seqs[idx]))
            for start in range(0, len(order), batch_size):
                chunk = order[start : start + batch_size]
                max_len = max(len(short_seqs[idx]) for idx in chunk)
                inp_len = max_len - 1
                inp = torch.zeros((len(chunk), inp_len), dtype=torch.long, device=device)
                tgt = torch.zeros((len(chunk), inp_len), dtype=torch.long, device=device)
                lengths: list[int] = []
                for row_i, idx in enumerate(chunk):
                    seq = short_seqs[idx]
                    n_t = len(seq) - 1
                    inp[row_i, :n_t] = torch.tensor(seq[:-1], dtype=torch.long)
                    tgt[row_i, :n_t] = torch.tensor(seq[1:], dtype=torch.long)
                    lengths.append(n_t)
                logits, _ = model(inp)
                log_probs = F.log_softmax(logits.float(), dim=-1)
                gathered = log_probs.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)  # (B, inp_len)
                nll_mat = (-gathered).cpu().numpy()

                for row_i, idx in enumerate(chunk):
                    n_t = lengths[row_i]
                    arr = nll_mat[row_i, :n_t]
                    mean_nll = float(np.mean(arr))
                    k = min(8, len(arr))
                    orig_i = short_indices[idx]
                    results[orig_i] = {
                        "mean_nll": mean_nll,
                        "perplexity": float(math.exp(min(mean_nll, 30.0))),
                        "p95_nll": float(np.percentile(arr, 95)),
                        "top8_nll": float(np.mean(np.sort(arr)[-k:])),
                        "max_nll": float(np.max(arr)),
                        "eos_nll": float(arr[-1]),
                        "oov_count": short_oovs[idx],
                    }
        finally:
            if was_training:
                model.train()

    return results


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, list[dict[str, float]]]:
    """Exact ROC-AUC via Mann-Whitney rank statistic + downsampled ROC curve points."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.0, []

    # Sort descending by score
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]

    # Exact ROC curve walking through unique score thresholds (handles ties accurately)
    distinct_indices = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_indices, len(y_sorted) - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]

    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    # Downsample cleanly for JSON/SVG chart rendering (preserving endpoints)
    max_pts = 100
    if len(tpr) > max_pts:
        picks = np.unique(np.linspace(0, len(tpr) - 1, max_pts, dtype=int))
    else:
        picks = np.arange(len(tpr))
    curve = [{"fpr": round(float(fpr[i]), 5), "tpr": round(float(tpr[i]), 5)} for i in picks]
    return auc, curve


def compute_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average Precision / PR-AUC handling score ties cleanly."""
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]
    distinct_indices = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_indices, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    recalls = np.r_[0.0, tps / n_pos]
    precisions = np.r_[1.0, tps / np.maximum(tps + fps, 1)]
    return float(np.sum((recalls[1:] - recalls[:-1]) * precisions[1:]))


def compute_binary_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, Confusion Matrix, FPR, and accuracy at a given threshold."""
    preds = (scores >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / max(len(y_true), 1)
    return {
        "threshold": round(float(threshold), 5),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "fpr": round(fpr, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def find_oracle_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Upper-bound reference threshold maximizing F1 on test (explicitly labeled as non-deployed)."""
    candidates = np.unique(scores)
    if len(candidates) > 400:
        candidates = np.quantile(scores, np.linspace(0.05, 0.995, 400))
    best: dict[str, Any] | None = None
    for thr in candidates:
        m = compute_binary_metrics(y_true, scores, float(thr))
        if best is None or m["f1"] > best["f1"]:
            best = m
    assert best is not None
    return best


def calibrate_val_thresholds(val_scores: np.ndarray) -> dict[str, float]:
    """Strictly leak-free threshold calibration derived ONLY from normal validation logs."""
    mean = float(np.mean(val_scores))
    std = float(np.std(val_scores))
    return {
        "val_p95": round(float(np.percentile(val_scores, 95)), 5),
        "val_p98": round(float(np.percentile(val_scores, 98)), 5),
        "val_p99": round(float(np.percentile(val_scores, 99)), 5),
        "val_p995": round(float(np.percentile(val_scores, 99.5)), 5),
        "val_mean_plus_3std": round(mean + 3.0 * std, 5),
    }


def build_histogram(
    normal_scores: np.ndarray, anomaly_scores: np.ndarray, bins: int = 36
) -> dict[str, Any]:
    """Histogram bins clipped at P99 of anomalies so outliers don't squash normal vs anomaly separation."""
    all_min = float(min(np.min(normal_scores), np.min(anomaly_scores)))
    upper = float(max(np.percentile(normal_scores, 99.5), np.percentile(anomaly_scores, 96)))
    upper = max(upper, all_min + 0.5)
    edges = np.linspace(all_min, upper, bins + 1)
    n_counts, _ = np.histogram(np.clip(normal_scores, all_min, upper), bins=edges)
    a_counts, _ = np.histogram(np.clip(anomaly_scores, all_min, upper), bins=edges)
    return {
        "edges": [round(float(e), 4) for e in edges.tolist()],
        "normal": [int(c) for c in n_counts.tolist()],
        "anomaly": [int(c) for c in a_counts.tolist()],
        "clipped_above": round(upper, 4),
    }
