"""Leak-free threshold calibration and evaluation suite comparing GPT vs Bigram baseline.

1. Calibrates ALL deployed thresholds strictly on ``data/logs/val_normal.txt`` (normal logs ONLY).
2. Evaluates on held-out ``data/logs/test_labeled.jsonl`` (normal + hard normal + 7 anomaly categories).
3. Computes Precision, Recall, F1, Confusion Matrix, ROC-AUC, PR-AUC, per-category recall,
   score histograms, and curated live-demo examples.
4. Writes ``checkpoints/logs_eval.json`` consumed by the web UI dashboard and scanner.

Usage:
    python evaluate.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from anomaly import (
    build_histogram,
    calibrate_val_thresholds,
    compute_binary_metrics,
    compute_pr_auc,
    compute_roc_auc,
    find_oracle_f1_threshold,
    score_lines_batch,
)
from bigram import load_bigram_checkpoint
from gpt import load_checkpoint, resolve_device

PROJECT_ROOT = Path(__file__).resolve().parent


def _attach_hybrid_score(rows: list[dict[str, float]], val_stats: dict[str, float]) -> np.ndarray:
    """Compute unsupervised z-score blend using ONLY normal validation mean/std."""
    out = np.empty(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        z_mean = (r["mean_nll"] - val_stats["mean_nll_mean"]) / max(val_stats["mean_nll_std"], 0.02)
        z_top8 = (r["top8_nll"] - val_stats["top8_nll_mean"]) / max(val_stats["top8_nll_std"], 0.15)
        # Floor eos_nll_std so near-deterministic '}\n' endings stay on the same scale as z_mean/z_top8
        z_eos = (r["eos_nll"] - val_stats["eos_nll_mean"]) / max(val_stats["eos_nll_std"], 0.25)
        out[i] = 0.4 * z_mean + 0.4 * z_top8 + 0.2 * max(0.0, z_eos)
    return out


def _evaluate_score_vector(
    name: str,
    label: str,
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    y_true: np.ndarray,
    categories: list[str],
    default_thr_key: str = "val_p99",
) -> dict[str, Any]:
    thresholds = calibrate_val_thresholds(val_scores)
    by_threshold: dict[str, dict[str, Any]] = {}
    for key, thr in thresholds.items():
        by_threshold[key] = compute_binary_metrics(y_true, test_scores, thr)
    oracle = find_oracle_f1_threshold(y_true, test_scores)
    by_threshold["oracle_f1_ref"] = oracle

    roc_auc, roc_curve = compute_roc_auc(y_true, test_scores)
    pr_auc = compute_pr_auc(y_true, test_scores)
    default_thr = thresholds[default_thr_key]

    # Per-category recall (or FPR for normal categories) at default leak-free threshold
    cat_breakdown: list[dict[str, Any]] = []
    for cat in sorted(set(categories)):
        mask = np.array([c == cat for c in categories])
        count = int(np.sum(mask))
        flagged = int(np.sum(test_scores[mask] >= default_thr))
        is_normal = cat in ("normal", "normal_edge")
        cat_breakdown.append(
            {
                "category": cat,
                "count": count,
                "flagged": flagged,
                "rate": round(flagged / max(count, 1), 4),
                "is_normal": is_normal,
                "mean_score": round(float(np.mean(test_scores[mask])), 4),
                "median_score": round(float(np.median(test_scores[mask])), 4),
            }
        )

    return {
        "key": name,
        "label": label,
        "default_threshold_key": default_thr_key,
        "default_threshold": default_thr,
        "thresholds": thresholds,
        "metrics_by_threshold": by_threshold,
        "default_metrics": by_threshold[default_thr_key],
        "oracle_f1_ref": oracle,
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "roc_curve": roc_curve,
        "val_normal_stats": {
            "mean": round(float(np.mean(val_scores)), 5),
            "std": round(float(np.std(val_scores)), 5),
            "median": round(float(np.median(val_scores)), 5),
            "p95": thresholds["val_p95"],
            "p99": thresholds["val_p99"],
        },
        "histogram": build_histogram(test_scores[y_true == 0], test_scores[y_true == 1]),
        "category_breakdown": cat_breakdown,
    }


def _select_demo_examples(test_records: list[dict], gpt_scores: np.ndarray) -> list[dict]:
    """Select curated real held-out test lines (never hand-crafted to game scores)."""
    examples: list[dict] = []
    wanted = [
        ("normal", "Normal API Log", "pick_median"),
        ("normal_edge", "Hard Normal (401/404/slow)", "pick_high"),
        ("sql_injection", "SQL Injection", "pick_median"),
        ("xss", "XSS Payload", "pick_median"),
        ("path_traversal", "Path Traversal", "pick_median"),
        ("crash_exception", "Crash / Stack Trace", "pick_median"),
        ("malformed_json", "Malformed / Truncated JSON", "pick_median"),
        ("brute_force", "Brute-Force Spike", "pick_median"),
        ("latency_status_anomaly", "Latency / Status Anomaly", "pick_median"),
    ]
    for cat, display, strategy in wanted:
        idxs = [i for i, r in enumerate(test_records) if r["category"] == cat]
        if not idxs:
            continue
        idxs.sort(key=lambda i: gpt_scores[i])
        chosen = idxs[len(idxs) // 2] if strategy == "pick_median" else idxs[int(len(idxs) * 0.8)]
        rec = test_records[chosen]
        examples.append(
            {
                "id": rec["id"],
                "category": cat,
                "label": rec["label"],
                "display": display,
                "line": rec["line"],
                "gpt_hybrid_score": round(float(gpt_scores[chosen]), 4),
            }
        )
    return examples


def _build_scorers_dict(
    gpt_val_hybrid: np.ndarray,
    gpt_test_hybrid: np.ndarray,
    gpt_val_mean: np.ndarray,
    gpt_test_mean: np.ndarray,
    gpt_val_p95: np.ndarray,
    gpt_test_p95: np.ndarray,
    bg_val_mean: np.ndarray,
    bg_test_mean: np.ndarray,
    y_true: np.ndarray,
    categories: list[str],
) -> dict[str, Any]:
    return {
        "gpt_hybrid": _evaluate_score_vector(
            "gpt_hybrid", "GPT Localized Hybrid (Mean + Top-8 + EOS z-score)",
            gpt_val_hybrid, gpt_test_hybrid, y_true, categories,
        ),
        "gpt_mean_nll": _evaluate_score_vector(
            "gpt_mean_nll", "GPT Mean NLL (Perplexity)",
            gpt_val_mean, gpt_test_mean, y_true, categories,
        ),
        "gpt_p95_nll": _evaluate_score_vector(
            "gpt_p95_nll", "GPT P95 Char Surprise",
            gpt_val_p95, gpt_test_p95, y_true, categories,
        ),
        "bigram_mean_nll": _evaluate_score_vector(
            "bigram_mean_nll", "Bigram Baseline Mean NLL (Perplexity)",
            bg_val_mean, bg_test_mean, y_true, categories,
        ),
    }


def run_evaluation(
    gpt_ckpt: Path,
    bigram_ckpt: Path,
    log_dir: Path,
    out_path: Path,
    device: str = "auto",
) -> dict[str, Any]:
    target_device = resolve_device(device)
    val_lines = [
        ln for ln in (log_dir / "val_normal.txt").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    test_records = [
        json.loads(ln)
        for ln in (log_dir / "test_labeled.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    test_lines = [r["line"] for r in test_records]
    y_true = np.array([int(r["label"]) for r in test_records], dtype=int)
    categories = [str(r["category"]) for r in test_records]

    print(f"Scoring {len(val_lines)} val-normal + {len(test_lines)} held-out test logs on {target_device}...")

    gpt_model, gpt_tok, gpt_meta = load_checkpoint(gpt_ckpt, device=target_device)
    gpt_model.eval()
    gpt_val_rows = score_lines_batch(gpt_model, gpt_tok, val_lines, device=target_device, model_type="gpt")
    gpt_test_rows = score_lines_batch(gpt_model, gpt_tok, test_lines, device=target_device, model_type="gpt")

    gpt_val_mean = np.array([r["mean_nll"] for r in gpt_val_rows], dtype=np.float64)
    gpt_test_mean = np.array([r["mean_nll"] for r in gpt_test_rows], dtype=np.float64)
    gpt_val_ppl = np.exp(np.clip(gpt_val_mean, 0, 30))
    gpt_test_ppl = np.exp(np.clip(gpt_test_mean, 0, 30))
    gpt_val_p95 = np.array([r["p95_nll"] for r in gpt_val_rows], dtype=np.float64)
    gpt_test_p95 = np.array([r["p95_nll"] for r in gpt_test_rows], dtype=np.float64)
    gpt_val_top8 = np.array([r["top8_nll"] for r in gpt_val_rows], dtype=np.float64)
    gpt_val_eos = np.array([r["eos_nll"] for r in gpt_val_rows], dtype=np.float64)

    gpt_val_stats = {
        "mean_nll_mean": float(np.mean(gpt_val_mean)),
        "mean_nll_std": float(np.std(gpt_val_mean)),
        "top8_nll_mean": float(np.mean(gpt_val_top8)),
        "top8_nll_std": float(np.std(gpt_val_top8)),
        "eos_nll_mean": float(np.mean(gpt_val_eos)),
        "eos_nll_std": float(np.std(gpt_val_eos)),
    }
    gpt_val_hybrid = _attach_hybrid_score(gpt_val_rows, gpt_val_stats)
    gpt_test_hybrid = _attach_hybrid_score(gpt_test_rows, gpt_val_stats)

    bg_model, bg_tok, bg_meta = load_bigram_checkpoint(bigram_ckpt, device=target_device)
    bg_model.eval()
    bg_val_rows = score_lines_batch(bg_model, bg_tok, val_lines, device=target_device, model_type="bigram")
    bg_test_rows = score_lines_batch(bg_model, bg_tok, test_lines, device=target_device, model_type="bigram")
    bg_val_mean = np.array([r["mean_nll"] for r in bg_val_rows], dtype=np.float64)
    bg_test_mean = np.array([r["mean_nll"] for r in bg_test_rows], dtype=np.float64)
    bg_val_ppl = np.exp(np.clip(bg_val_mean, 0, 30))
    bg_test_ppl = np.exp(np.clip(bg_test_mean, 0, 30))

    scorers = _build_scorers_dict(
        gpt_val_hybrid, gpt_test_hybrid, gpt_val_mean, gpt_test_mean,
        gpt_val_p95, gpt_test_p95, bg_val_mean, bg_test_mean, y_true, categories,
    )
    report = {
        "model_checkpoint": gpt_ckpt.name,
        "bigram_checkpoint": bigram_ckpt.name,
        "gpt_params": gpt_model.count_parameters(),
        "gpt_best_val_loss": gpt_meta.get("best_val_loss"),
        "bigram_params": sum(p.numel() for p in bg_model.parameters()),
        "bigram_best_val_loss": bg_meta.get("best_val_loss"),
        "gpt_vocab_size": gpt_tok.vocab_size,
        "gpt_block_size": gpt_model.config.block_size,
        "gpt_val_stats": {k: round(v, 6) for k, v in gpt_val_stats.items()},
        "ppl_reference": {
            "gpt_val_median_ppl": round(float(np.median(gpt_val_ppl)), 3),
            "gpt_val_p99_ppl": round(float(np.percentile(gpt_val_ppl, 99)), 3),
            "gpt_test_normal_median_ppl": round(float(np.median(gpt_test_ppl[y_true == 0])), 3),
            "gpt_test_anomaly_median_ppl": round(float(np.median(gpt_test_ppl[y_true == 1])), 3),
            "bigram_val_median_ppl": round(float(np.median(bg_val_ppl)), 3),
            "bigram_test_normal_median_ppl": round(float(np.median(bg_test_ppl[y_true == 0])), 3),
            "bigram_test_anomaly_median_ppl": round(float(np.median(bg_test_ppl[y_true == 1])), 3),
        },
        "dataset": {
            "val_normal_lines": len(val_lines),
            "test_total_lines": len(test_lines),
            "test_normal_lines": int(np.sum(y_true == 0)),
            "test_anomaly_lines": int(np.sum(y_true == 1)),
            "calibration_split": "val_normal.txt (normal-only, zero test leakage)",
        },
        "scorers": scorers,
        "demo_examples": _select_demo_examples(test_records, gpt_test_hybrid),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate thresholds and evaluate GPT vs Bigram log anomaly detector.")
    parser.add_argument("--gpt", type=str, default="checkpoints/logs_gpt.pt")
    parser.add_argument("--bigram", type=str, default="checkpoints/logs_bigram.pt")
    parser.add_argument("--log-dir", type=str, default="data/logs")
    parser.add_argument("--out", type=str, default="checkpoints/logs_eval.json")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_evaluation(
        gpt_ckpt=Path(args.gpt),
        bigram_ckpt=Path(args.bigram),
        log_dir=Path(args.log_dir),
        out_path=Path(args.out),
        device=args.device,
    )
    print("\n=== Leak-Free Evaluation Summary (Default Threshold: val_normal P99) ===")
    for key in ("gpt_hybrid", "gpt_mean_nll", "gpt_p95_nll", "bigram_mean_nll"):
        sc = report["scorers"][key]
        m = sc["default_metrics"]
        oracle = sc["oracle_f1_ref"]
        print(
            f"{sc['label']:52s} | AUC={sc['roc_auc']:.4f} | PR-AUC={sc['pr_auc']:.4f} | "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} FPR={m['fpr']:.4f} "
            f"| thr={m['threshold']:.4f} | oracle_F1={oracle['f1']:.4f}"
        )
    print("\nPer-category Recall / Normal FPR (GPT Hybrid @ Val P99):")
    for row in report["scorers"]["gpt_hybrid"]["category_breakdown"]:
        tag = "FPR   " if row["is_normal"] else "Recall"
        print(f"  {row['category']:24s} {tag}={row['rate']*100:5.1f}% ({row['flagged']:3d}/{row['count']:3d}) | median={row['median_score']:.3f}")
    print(f"\nSaved full evaluation report to {args.out}")


if __name__ == "__main__":
    main()
