"""Interactive Starlette + Uvicorn backend for mini-GPT Studio.

Run with:
    python server.py
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import re
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from anomaly import score_line
from bigram import load_bigram_checkpoint
from data_utils import (
    DEFAULT_DATA_PATH,
    CharTokenizer,
    encode_to_tensor,
    get_batch,
    split_data,
)
from gpt import (
    GPTConfig,
    GPTLanguageModel,
    estimate_loss,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
WEB_DIR = PROJECT_ROOT / "web"
LOG_DATA_DIR = PROJECT_ROOT / "data" / "logs"
EVAL_REPORT_PATH = CHECKPOINTS_DIR / "logs_eval.json"
DEFAULT_BIGRAM_CKPT = CHECKPOINTS_DIR / "logs_bigram.pt"

VIDEO_BENCHMARKS = [
    {"stage": "1. Bigram baseline", "val_loss": 2.49, "notes": "1-char lookup only"},
    {"stage": "2. Single-head self-attention", "val_loss": 2.40, "notes": "Past token communication"},
    {"stage": "3. Multi-head self-attention", "val_loss": 2.28, "notes": "Parallel attention heads"},
    {"stage": "4. + Feed-forward network", "val_loss": 2.27, "notes": "Per-token computation"},
    {"stage": "5. + Residual connections", "val_loss": 2.09, "notes": "Skip-connection gradient flow"},
    {"stage": "6. + Layer normalization", "val_loss": 2.07, "notes": "Pre-LN stability"},
    {"stage": "7. Scaled up + Dropout (~10.79M)", "val_loss": 1.48, "notes": "Full video GPT config"},
]

LOCAL_BENCHMARKS = [
    {
        "run": "Bigram baseline",
        "params": "4,225",
        "steps": "3,000",
        "time": "11.6s",
        "vram": "—",
        "val_loss": "2.4897",
    },
    {
        "run": "GPT tiny (smoke)",
        "params": "816,705",
        "steps": "500",
        "time": "31.6s",
        "vram": "—",
        "val_loss": "1.9942",
    },
    {
        "run": "GPT small (current)",
        "params": "3,222,593",
        "steps": "3,000",
        "time": "203.5s",
        "vram": "364 MB",
        "val_loss": "1.5899",
    },
    {
        "run": "GPT karpathy (benchmark)",
        "params": "10,788,929",
        "steps": "5,000 (est.)",
        "time": "~43.5 min*",
        "vram": "3,792 MB",
        "val_loss": "not run",
    },
]

TRAIN_PROFILES: dict[str, dict[str, Any]] = {
    "quick": {
        "label": "Quick Demo (300 steps · ~15s)",
        "block_size": 64,
        "n_embd": 128,
        "n_head": 4,
        "n_layer": 4,
        "dropout": 0.1,
        "batch_size": 32,
        "lr": 1e-3,
        "max_iters": 300,
        "eval_interval": 50,
        "eval_iters": 20,
    },
    "tiny": {
        "label": "Tiny (1,000 steps · ~45s)",
        "block_size": 64,
        "n_embd": 128,
        "n_head": 4,
        "n_layer": 4,
        "dropout": 0.1,
        "batch_size": 32,
        "lr": 1e-3,
        "max_iters": 1000,
        "eval_interval": 100,
        "eval_iters": 40,
    },
    "small": {
        "label": "Small 3.2M (2,000 steps · ~2.5 min)",
        "block_size": 128,
        "n_embd": 256,
        "n_head": 4,
        "n_layer": 4,
        "dropout": 0.2,
        "batch_size": 32,
        "lr": 5e-4,
        "max_iters": 2000,
        "eval_interval": 200,
        "eval_iters": 60,
    },
}


class ModelCache:
    """Thread-safe cache of loaded PyTorch checkpoints keyed by path, mtime, and device."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._cache: dict[tuple[str, float, str], tuple[Any, CharTokenizer, dict]] = {}

    def get(self, name: str, device: str | None = None):
        ckpt_path = self._resolve_checkpoint(name)
        target_device = resolve_device(device or "auto")
        if target_device == "cuda" and not torch.cuda.is_available():
            target_device = "cpu"
        mtime = ckpt_path.stat().st_mtime
        key = (str(ckpt_path), mtime, target_device)

        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                model, tokenizer, meta = load_checkpoint(ckpt_path, device=target_device)
                model.eval()
                entry = (model, tokenizer, meta)
                for old_key in [k for k in self._cache if k[0] == str(ckpt_path)]:
                    del self._cache[old_key]
                self._cache[key] = entry
            return ckpt_path.name, target_device, entry

    def _resolve_checkpoint(self, name: str) -> Path:
        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        if not name:
            ckpts = sorted(CHECKPOINTS_DIR.glob("*.pt"))
            if not ckpts:
                raise FileNotFoundError("No checkpoints found in checkpoints/.")
            return ckpts[0]
        candidate = (CHECKPOINTS_DIR / Path(name).name).resolve()
        if candidate.parent != CHECKPOINTS_DIR.resolve() or candidate.suffix != ".pt":
            raise ValueError(f"Invalid checkpoint name: {name!r}")
        if not candidate.exists():
            raise FileNotFoundError(f"Checkpoint not found: {candidate.name}")
        return candidate

    @property
    def infer_lock(self) -> threading.Lock:
        return self._infer_lock


MODEL_CACHE = ModelCache()
TRAIN_CANCEL_EVENT = threading.Event()
TRAIN_LOCK = threading.Lock()
_AUX_CACHE_LOCK = threading.Lock()
_EVAL_CACHE: dict[str, Any] = {"mtime": None, "data": None}
_BIGRAM_CACHE: dict[str, Any] = {"mtime": None, "device": None, "entry": None}


def _load_eval_report() -> dict[str, Any] | None:
    if not EVAL_REPORT_PATH.exists():
        return None
    mtime = EVAL_REPORT_PATH.stat().st_mtime
    with _AUX_CACHE_LOCK:
        if _EVAL_CACHE["mtime"] != mtime:
            _EVAL_CACHE["data"] = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
            _EVAL_CACHE["mtime"] = mtime
        return _EVAL_CACHE["data"]


def _get_bigram_baseline(device: str):
    if not DEFAULT_BIGRAM_CKPT.exists():
        return None
    target_device = resolve_device(device or "auto")
    if target_device == "cuda" and not torch.cuda.is_available():
        target_device = "cpu"
    mtime = DEFAULT_BIGRAM_CKPT.stat().st_mtime
    with _AUX_CACHE_LOCK:
        if _BIGRAM_CACHE["mtime"] != mtime or _BIGRAM_CACHE["device"] != target_device:
            model, tok, meta = load_bigram_checkpoint(DEFAULT_BIGRAM_CKPT, device=target_device)
            model.eval()
            _BIGRAM_CACHE["mtime"] = mtime
            _BIGRAM_CACHE["device"] = target_device
            _BIGRAM_CACHE["entry"] = (model, tok, meta, target_device)
        return _BIGRAM_CACHE["entry"]


def _is_anomaly_model(name: str, domain: str | None) -> bool:
    return domain == "anomaly" or name.lower().startswith("logs_")


def _compute_severity(score: float, threshold: float, val_mean: float, val_std: float) -> tuple[str, float]:
    """Return (severity_label, ratio_above_mean_vs_threshold)."""
    margin = max(threshold - val_mean, max(val_std, 0.25))
    ratio = (score - val_mean) / margin
    if score < threshold:
        return ("Normal", max(0.0, round(ratio, 3)))
    if ratio < 1.8:
        return ("Elevated", round(ratio, 3))
    if ratio < 3.2:
        return ("High", round(ratio, 3))
    return ("Critical", round(ratio, 3))


def _display_token(ch: str) -> str:
    if ch == "\n":
        return "↵"
    if ch == " ":
        return "␣"
    if ch == "\t":
        return "⇥"
    return ch


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _safe_run_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip()).strip("_").lower()
    if not cleaned:
        cleaned = f"custom_{int(time.time())}"
    return cleaned[:40]


def _extract_uploaded_text(filename: str, raw_bytes: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    return raw_bytes.decode("utf-8", errors="replace")


async def index(request: Request):
    del request
    return FileResponse(WEB_DIR / "index.html")


async def api_models(request: Request):
    del request
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    cuda_ok = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())

    models = []
    for ckpt in sorted(CHECKPOINTS_DIR.glob("*.pt")):
        try:
            payload = torch.load(ckpt, map_location="cpu", weights_only=True)
            if payload.get("model_type") == "bigram":
                continue
            cfg = payload.get("config", {})
            tok_chars = payload.get("tokenizer", {}).get("chars", [])
            state = payload.get("model_state_dict", {})
            # Exclude registered causal mask buffers (tril) so count matches model.count_parameters()
            n_params = sum(int(t.numel()) for k, t in state.items() if not k.endswith(".tril"))
            domain = payload.get("domain")
            is_anomaly = _is_anomaly_model(ckpt.name, domain)
            models.append(
                {
                    "name": ckpt.name,
                    "domain": "anomaly" if is_anomaly else "language",
                    "role": "Primary · Log Anomaly Detector" if is_anomaly else "Secondary · Shakespeare GPT",
                    "size_mb": round(ckpt.stat().st_size / (1024 * 1024), 2),
                    "params": n_params,
                    "step": payload.get("step", 0),
                    "best_val_loss": payload.get("best_val_loss"),
                    "preset": payload.get("preset"),
                    "config": cfg,
                    "vocab_size": len(tok_chars),
                }
            )
        except Exception as exc:
            models.append({"name": ckpt.name, "error": str(exc)})

    # Put log anomaly detector models first so logs_gpt.pt is the default showcase.
    models.sort(key=lambda m: (0 if m.get("domain") == "anomaly" else 1, m.get("name", "")))

    return JSONResponse(
        {
            "device": "cuda" if cuda_ok else "cpu",
            "device_name": device_name,
            "bf16": bf16_ok,
            "torch_version": torch.__version__,
            "models": models,
            "train_profiles": TRAIN_PROFILES,
            "eval_available": EVAL_REPORT_PATH.exists(),
        }
    )


async def api_history(request: Request):
    del request
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    runs = []
    for hf in sorted(CHECKPOINTS_DIR.glob("*_history.json")):
        try:
            payload = json.loads(hf.read_text(encoding="utf-8"))
            runs.append(
                {
                    "id": hf.stem,
                    "model": payload.get("model", "model"),
                    "preset": payload.get("preset"),
                    "domain": payload.get("domain") or ("anomaly" if hf.stem.startswith("logs_") else "language"),
                    "params": payload.get("params"),
                    "best_val_loss": payload.get("best_val_loss"),
                    "config": payload.get("config"),
                    "history": payload.get("history", []),
                }
            )
        except Exception:
            continue

    runs.sort(key=lambda r: (0 if r.get("domain") == "anomaly" else 1, r["id"]))
    return JSONResponse(
        {
            "runs": runs,
            "video_benchmarks": VIDEO_BENCHMARKS,
            "local_benchmarks": LOCAL_BENCHMARKS,
        }
    )


async def api_dataset(request: Request):
    source = request.query_params.get("source", "logs")
    if source != "shakespeare" and (LOG_DATA_DIR / "train_normal.txt").exists():
        train_path = LOG_DATA_DIR / "train_normal.txt"
        val_path = LOG_DATA_DIR / "val_normal.txt"
        meta_path = LOG_DATA_DIR / "metadata.json"
        text = train_path.read_text(encoding="utf-8")
        tok = CharTokenizer.from_text(text, include_unk=True)
        lines = text.splitlines()
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return JSONResponse(
            {
                "exists": True,
                "source": "logs",
                "name": "data/logs/ (HTTP/API/Auth JSON logs)",
                "size_bytes": train_path.stat().st_size,
                "val_size_bytes": val_path.stat().st_size if val_path.exists() else 0,
                "chars": len(text),
                "lines": len(lines),
                "words": len(text.split()),
                "vocab_size": tok.vocab_size,
                "characters": "".join(tok.chars[:-1]) + " + <UNK>",
                "sample": "\n".join(lines[:10]),
                "metadata": meta,
            }
        )

    if not DEFAULT_DATA_PATH.exists():
        return JSONResponse({"exists": False, "path": str(DEFAULT_DATA_PATH)})

    text = DEFAULT_DATA_PATH.read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)
    lines = text.splitlines()
    return JSONResponse(
        {
            "exists": True,
            "source": "shakespeare",
            "name": DEFAULT_DATA_PATH.name,
            "size_bytes": DEFAULT_DATA_PATH.stat().st_size,
            "chars": len(text),
            "lines": len(lines),
            "words": len(text.split()),
            "vocab_size": tok.vocab_size,
            "characters": "".join(tok.chars),
            "sample": "\n".join(lines[:20]),
        }
    )


async def api_anomaly_report(request: Request):
    del request
    report = _load_eval_report()
    if report is None:
        return JSONResponse(
            {"exists": False, "error": "Evaluation report not found. Run 'python evaluate.py' first."},
            status_code=404,
        )
    return JSONResponse({"exists": True, **report})


def _resolve_scorer_and_threshold(
    report: dict[str, Any] | None,
    score_mode: str,
    threshold_mode: str,
    custom_threshold: float | None,
) -> tuple[str, float, float, float, float, float]:
    """Return (resolved_score_mode, threshold, val_mean, val_std, gauge_min, gauge_max)."""
    valid_modes = {"gpt_hybrid", "gpt_mean_nll", "gpt_p95_nll"}
    mode = score_mode if score_mode in valid_modes else "gpt_hybrid"

    if report and mode in report.get("scorers", {}):
        sc = report["scorers"][mode]
        stats = sc.get("val_normal_stats", {})
        val_mean = float(stats.get("mean", 0.0))
        val_std = float(stats.get("std", 0.5))
        if threshold_mode == "custom" and custom_threshold is not None:
            thr = float(custom_threshold)
        elif threshold_mode == "oracle_f1_ref":
            thr = float(sc["oracle_f1_ref"]["threshold"])
        else:
            thr = float(sc["thresholds"].get(threshold_mode, sc["default_threshold"]))
        if mode == "gpt_hybrid":
            gauge_min = min(-1.5, val_mean - 2.0 * max(val_std, 0.5))
            gauge_max = max(thr * 2.8, val_mean + 8.0)
        else:
            gauge_min = max(0.0, val_mean - 2.0 * max(val_std, 0.1))
            gauge_max = max(thr * 2.4, val_mean + 2.5)
        return mode, thr, val_mean, val_std, gauge_min, gauge_max

    defaults = {
        "gpt_hybrid": (2.5, 0.0, 1.0, -1.5, 9.0),
        "gpt_mean_nll": (0.85, 0.55, 0.1, 0.2, 2.8),
        "gpt_p95_nll": (2.2, 1.4, 0.3, 0.4, 6.5),
    }
    thr, val_mean, val_std, g_min, g_max = defaults[mode]
    if threshold_mode == "custom" and custom_threshold is not None:
        thr = float(custom_threshold)
    return mode, thr, val_mean, val_std, g_min, g_max


def _compute_bigram_comparison(
    active_device: str,
    log_line: str,
    report: dict | None,
    threshold_mode: str,
) -> dict | None:
    """Optionally score a log line with the Bigram baseline for side-by-side comparison."""
    bg_entry = _get_bigram_baseline(active_device)
    if bg_entry is None:
        return None
    bg_model, bg_tok, _, bg_dev = bg_entry
    try:
        with MODEL_CACHE.infer_lock:
            bg_s = score_line(
                bg_model, bg_tok, log_line, device=bg_dev, model_type="bigram", include_per_char=False
            )
    except Exception:
        return None

    bg_scorer = (report or {}).get("scorers", {}).get("bigram_mean_nll")
    if bg_scorer:
        default_thr = float(bg_scorer["default_threshold"])
        bg_thr = (
            float(bg_scorer["thresholds"].get(threshold_mode, default_thr))
            if threshold_mode != "custom"
            else default_thr
        )
    else:
        bg_thr = 1.5

    return {
        "mean_nll": bg_s["mean_nll"],
        "perplexity": bg_s["perplexity"],
        "threshold": round(bg_thr, 5),
        "verdict": "ANOMALOUS" if bg_s["mean_nll"] >= bg_thr else "NORMAL",
        "latency_ms": bg_s["latency_ms"],
    }


async def api_anomaly_scan(request: Request):
    """Score a single server log line with perplexity + character-level surprise heatmap."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    log_line = str(body.get("log_line", "")).strip("\r\n")
    if not log_line.strip():
        return JSONResponse({"error": "Enter a log line to scan."}, status_code=400)

    ckpt_name = str(body.get("checkpoint", ""))
    score_mode = str(body.get("score_mode", "gpt_hybrid"))
    threshold_mode = str(body.get("threshold_mode", "val_p99"))
    raw_custom_thr = body.get("custom_threshold")
    custom_thr = float(raw_custom_thr) if raw_custom_thr not in (None, "") else None
    device_req = str(body.get("device", "auto"))

    report = _load_eval_report()
    if not ckpt_name and report and (CHECKPOINTS_DIR / report.get("model_checkpoint", "")).exists():
        ckpt_name = report["model_checkpoint"]

    try:
        model_name, active_device, (model, tokenizer, meta) = MODEL_CACHE.get(ckpt_name, device_req)
    except (FileNotFoundError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    is_log_model = _is_anomaly_model(model_name, meta.get("domain"))
    val_stats = report.get("gpt_val_stats") if (report and is_log_model) else None
    mode, threshold, val_mean, val_std, g_min, g_max = _resolve_scorer_and_threshold(
        report if is_log_model else None, score_mode, threshold_mode, custom_thr
    )

    try:
        with MODEL_CACHE.infer_lock:
            scored = score_line(
                model,
                tokenizer,
                log_line,
                device=active_device,
                model_type="gpt",
                include_per_char=True,
                val_stats=val_stats,
            )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    score_map = {
        "gpt_hybrid": scored["hybrid_score"],
        "gpt_mean_nll": scored["mean_nll"],
        "gpt_p95_nll": scored["p95_nll"],
    }
    active_score = float(score_map[mode])
    verdict = "ANOMALOUS" if active_score >= threshold else "NORMAL"
    severity, ratio = _compute_severity(active_score, threshold, val_mean, val_std)
    bigram_comp = (
        _compute_bigram_comparison(active_device, log_line, report, threshold_mode)
        if is_log_model
        else None
    )

    return JSONResponse(
        {
            "checkpoint": model_name,
            "is_log_model": is_log_model,
            "device": active_device,
            "score_mode": mode,
            "threshold_mode": threshold_mode,
            "active_score": round(active_score, 5),
            "threshold": round(threshold, 5),
            "verdict": verdict,
            "severity": severity,
            "threshold_ratio": ratio,
            "gauge": {
                "min": round(g_min, 4),
                "max": round(g_max, 4),
                "threshold": round(threshold, 4),
                "value": round(active_score, 4),
                "val_mean": round(val_mean, 4),
            },
            "bigram": bigram_comp,
            **scored,
        }
    )


async def api_anomaly_batch(request: Request):
    """Score multiple pasted log lines (up to 100) and sort by anomaly score descending."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    raw_text = str(body.get("logs", ""))
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return JSONResponse({"error": "Paste at least one log line to scan."}, status_code=400)
    if len(lines) > 100:
        lines = lines[:100]

    ckpt_name = str(body.get("checkpoint", ""))
    score_mode = str(body.get("score_mode", "gpt_hybrid"))
    threshold_mode = str(body.get("threshold_mode", "val_p99"))
    raw_custom_thr = body.get("custom_threshold")
    custom_thr = float(raw_custom_thr) if raw_custom_thr not in (None, "") else None
    device_req = str(body.get("device", "auto"))

    report = _load_eval_report()
    if not ckpt_name and report and (CHECKPOINTS_DIR / report.get("model_checkpoint", "")).exists():
        ckpt_name = report["model_checkpoint"]

    try:
        model_name, active_device, (model, tokenizer, meta) = MODEL_CACHE.get(ckpt_name, device_req)
    except (FileNotFoundError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    is_log_model = _is_anomaly_model(model_name, meta.get("domain"))
    val_stats = report.get("gpt_val_stats") if (report and is_log_model) else None
    mode, threshold, val_mean, val_std, _, _ = _resolve_scorer_and_threshold(
        report if is_log_model else None, score_mode, threshold_mode, custom_thr
    )

    items = []
    t0 = time.perf_counter()
    with MODEL_CACHE.infer_lock:
        for idx, line in enumerate(lines, start=1):
            s = score_line(
                model,
                tokenizer,
                line,
                device=active_device,
                model_type="gpt",
                include_per_char=False,
                val_stats=val_stats,
            )
            score_map = {
                "gpt_hybrid": s["hybrid_score"],
                "gpt_mean_nll": s["mean_nll"],
                "gpt_p95_nll": s["p95_nll"],
            }
            active_score = float(score_map[mode])
            verdict = "ANOMALOUS" if active_score >= threshold else "NORMAL"
            severity, _ = _compute_severity(active_score, threshold, val_mean, val_std)
            items.append(
                {
                    "line_no": idx,
                    "line": line,
                    "verdict": verdict,
                    "severity": severity,
                    "active_score": round(active_score, 4),
                    "mean_nll": s["mean_nll"],
                    "perplexity": s["perplexity"],
                    "p95_nll": s["p95_nll"],
                    "oov_count": s["oov_count"],
                }
            )
    total_ms = (time.perf_counter() - t0) * 1000.0
    anomalous_count = sum(1 for it in items if it["verdict"] == "ANOMALOUS")
    items.sort(key=lambda it: it["active_score"], reverse=True)

    return JSONResponse(
        {
            "checkpoint": model_name,
            "score_mode": mode,
            "threshold_mode": threshold_mode,
            "threshold": round(threshold, 5),
            "summary": {
                "total": len(items),
                "anomalous_count": anomalous_count,
                "normal_count": len(items) - anomalous_count,
                "flagged_pct": round(100.0 * anomalous_count / len(items), 1),
                "total_latency_ms": round(total_ms, 2),
                "avg_latency_ms": round(total_ms / len(items), 2),
            },
            "results": items,
        }
    )


async def api_next_tokens(request: Request):
    """Return top-k next-token probabilities, entropy, and perplexity for interactive stepping."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    ckpt_name = str(body.get("checkpoint", ""))
    prompt = str(body.get("prompt", ""))
    temperature = max(0.0, min(float(body.get("temperature", 0.8)), 2.0))
    raw_top_k = body.get("top_k", 40)
    top_k = int(raw_top_k) if raw_top_k not in (None, "", 0) else 0
    display_n = max(5, min(int(body.get("display_n", 14)), 30))
    skip_unknown = bool(body.get("skip_unknown", True))
    device_req = str(body.get("device", "auto"))

    try:
        model_name, active_device, (model, tokenizer, _) = MODEL_CACHE.get(
            ckpt_name, device_req
        )
        ids = tokenizer.encode(prompt, skip_unknown=skip_unknown) if prompt else [0]
        if not ids:
            ids = [0]
    except (FileNotFoundError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    ids_cond = ids[-model.config.block_size :]
    with MODEL_CACHE.infer_lock:
        context = torch.tensor([ids_cond], dtype=torch.long, device=active_device)
        with torch.no_grad():
            logits, _ = model(context)
        raw_logits = logits[0, -1, :].float()  # (vocab_size,)

        # Compute full probability distribution after temperature + top_k filtering
        if temperature <= 0.0:
            probs = torch.zeros_like(raw_logits)
            best_idx = int(torch.argmax(raw_logits).item())
            probs[best_idx] = 1.0
            allowed_mask = probs > 0
        else:
            scaled = raw_logits / temperature
            if top_k > 0:
                k = min(top_k, scaled.numel())
                top_vals, _ = torch.topk(scaled, k)
                cutoff = top_vals[-1]
                allowed_mask = scaled >= cutoff
                filtered = scaled.masked_fill(~allowed_mask, float("-inf"))
            else:
                allowed_mask = torch.ones_like(scaled, dtype=torch.bool)
                filtered = scaled
            probs = torch.softmax(filtered, dim=-1)

        # Unfiltered reference probs to display faint candidates if truncated by top_k
        ref_probs = torch.softmax(raw_logits / max(temperature, 1e-4), dim=-1)
        order = torch.argsort(ref_probs, descending=True)[:display_n].tolist()

        # Shannon entropy in bits
        nz = probs[probs > 1e-12]
        entropy_bits = float(-(nz * torch.log2(nz)).sum().item()) if nz.numel() else 0.0
        perplexity = float(2.0**entropy_bits)

    candidates = []
    for rank, tid in enumerate(order, start=1):
        ch = tokenizer.decode([tid])
        candidates.append(
            {
                "rank": rank,
                "id": int(tid),
                "token": ch,
                "display": _display_token(ch),
                "logit": round(float(raw_logits[tid].item()), 3),
                "prob": round(float(probs[tid].item()), 5),
                "ref_prob": round(float(ref_probs[tid].item()), 5),
                "kept": bool(allowed_mask[tid].item()),
            }
        )

    return JSONResponse(
        {
            "checkpoint": model_name,
            "context_used": len(ids_cond),
            "block_size": model.config.block_size,
            "truncated": len(ids) > model.config.block_size,
            "temperature": temperature,
            "top_k": top_k,
            "entropy_bits": round(entropy_bits, 3),
            "perplexity": round(perplexity, 2),
            "candidates": candidates,
        }
    )


def _stream_generate_worker(
    model,
    tokenizer,
    model_name: str,
    active_device: str,
    prompt_text: str,
    ids: list[int],
    meta: dict,
    max_new_tokens: int,
    temperature: float,
    effective_top_k: int | None,
    seed,
    cancel_event: threading.Event,
    emit,
    on_finish,
) -> None:
    """Run autoregressive token streaming in a background thread."""
    t0 = time.perf_counter()
    count = 0
    try:
        with MODEL_CACHE.infer_lock:
            if seed not in (None, "", 0):
                torch.manual_seed(int(seed))
            context = torch.tensor([ids], dtype=torch.long, device=active_device)
            emit(
                {
                    "type": "start",
                    "checkpoint": model_name,
                    "device": active_device,
                    "prompt": prompt_text,
                    "prompt_tokens": len(ids),
                    "block_size": model.config.block_size,
                    "best_val_loss": meta.get("best_val_loss"),
                }
            )
            for tok_id in model.stream_generate(
                context,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=effective_top_k,
            ):
                if cancel_event.is_set():
                    break
                count += 1
                ch = tokenizer.decode([tok_id])
                emit({"type": "token", "text": ch, "count": count})
            elapsed = max(time.perf_counter() - t0, 1e-6)
            emit(
                {
                    "type": "done",
                    "tokens": count,
                    "elapsed_s": round(elapsed, 3),
                    "tok_per_s": round(count / elapsed, 1),
                }
            )
    except Exception as exc:
        emit({"type": "error", "message": str(exc)})
    finally:
        on_finish()


async def api_generate_stream(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    ckpt_name = str(body.get("checkpoint", ""))
    prompt = str(body.get("prompt", ""))
    max_new_tokens = max(1, min(int(body.get("max_new_tokens", 240)), 1000))
    temperature = max(0.0, min(float(body.get("temperature", 0.8)), 2.0))
    raw_top_k = body.get("top_k", 40)
    top_k = int(raw_top_k) if raw_top_k not in (None, "", 0) else None
    skip_unknown = bool(body.get("skip_unknown", True))
    seed = body.get("seed")
    device_req = str(body.get("device", "auto"))

    try:
        model_name, active_device, (model, tokenizer, meta) = MODEL_CACHE.get(
            ckpt_name, device_req
        )
        if prompt:
            ids = tokenizer.encode(prompt, skip_unknown=skip_unknown)
            if not ids:
                ids = [0]
        else:
            ids = [0]
    except (FileNotFoundError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    prompt_text = tokenizer.decode(ids) if prompt else ""
    effective_top_k = top_k if (top_k is not None and top_k > 0) else None

    async def event_stream():
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        cancel_event = threading.Event()

        def emit(payload: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, _sse_event(payload))

        def on_finish() -> None:
            loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(
            target=_stream_generate_worker,
            args=(
                model,
                tokenizer,
                model_name,
                active_device,
                prompt_text,
                ids,
                meta,
                max_new_tokens,
                temperature,
                effective_top_k,
                seed,
                cancel_event,
                emit,
                on_finish,
            ),
            daemon=True,
        ).start()

        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            cancel_event.set()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def api_attention(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    ckpt_name = str(body.get("checkpoint", ""))
    text = str(body.get("text", "ROMEO: O speak again!"))
    layer = int(body.get("layer", 0))
    head = body.get("head", "mean")
    include_all_heads = bool(body.get("include_all_heads", False))
    device_req = str(body.get("device", "auto"))

    try:
        model_name, active_device, (model, tokenizer, _) = MODEL_CACHE.get(
            ckpt_name, device_req
        )
    except (FileNotFoundError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    ids = tokenizer.encode(text, skip_unknown=True)[: min(40, model.config.block_size)]
    if not ids:
        return JSONResponse(
            {"error": "Enter at least one character present in the model vocabulary."},
            status_code=400,
        )

    layer = max(0, min(layer, model.config.n_layer - 1))
    with MODEL_CACHE.infer_lock:
        idx = torch.tensor([ids], dtype=torch.long, device=active_device)
        with torch.no_grad():
            _, _, all_attn = model(idx, return_attn=True)
        layer_attn = all_attn[layer][0].cpu()  # (n_head, T, T)
        if head == "mean" or head is None:
            matrix_tensor = layer_attn.mean(dim=0)
            selected_head: str | int = "mean"
        else:
            h_idx = max(0, min(int(head), model.config.n_head - 1))
            matrix_tensor = layer_attn[h_idx]
            selected_head = h_idx

        matrix = [[round(float(v), 4) for v in row] for row in matrix_tensor.tolist()]
        heads_list = None
        if include_all_heads:
            heads_list = [
                [[round(float(v), 4) for v in row] for row in layer_attn[h].tolist()]
                for h in range(model.config.n_head)
            ]

    tokens = [_display_token(tokenizer.decode([tid])) for tid in ids]
    return JSONResponse(
        {
            "checkpoint": model_name,
            "layer": layer,
            "head": selected_head,
            "n_layer": model.config.n_layer,
            "n_head": model.config.n_head,
            "config": asdict(model.config),
            "tokens": tokens,
            "matrix": matrix,
            "all_heads": heads_list,
        }
    )


async def api_causal_test(request: Request):
    """Live proof that mutating a token at mutate_pos never alters earlier logits."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    ckpt_name = str(body.get("checkpoint", ""))
    text = str(body.get("text", "ROMEO: O speak again!"))
    device_req = str(body.get("device", "auto"))

    try:
        model_name, active_device, (model, tokenizer, _) = MODEL_CACHE.get(
            ckpt_name, device_req
        )
    except (FileNotFoundError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    ids = tokenizer.encode(text, skip_unknown=True)[: min(40, model.config.block_size)]
    if len(ids) < 2:
        return JSONResponse({"error": "Enter at least 2 valid characters to test causal masking."}, status_code=400)

    mutate_pos = int(body.get("mutate_pos", len(ids) // 2))
    mutate_pos = max(1, min(mutate_pos, len(ids) - 1))

    ids_mod = list(ids)
    orig_id = ids_mod[mutate_pos]
    new_id = (orig_id + 1) % tokenizer.vocab_size
    if body.get("replacement_char"):
        enc = tokenizer.encode(str(body["replacement_char"])[0], skip_unknown=True)
        if enc and enc[0] != orig_id:
            new_id = enc[0]
    ids_mod[mutate_pos] = new_id

    with MODEL_CACHE.infer_lock:
        t1 = torch.tensor([ids], dtype=torch.long, device=active_device)
        t2 = torch.tensor([ids_mod], dtype=torch.long, device=active_device)
        with torch.no_grad():
            l1, _ = model(t1)
            l2, _ = model(t2)
        diffs = (l1[0] - l2[0]).abs().max(dim=-1).values.cpu().tolist()

    past_max = max(diffs[:mutate_pos])
    future_max = max(diffs[mutate_pos:])
    return JSONResponse(
        {
            "checkpoint": model_name,
            "mutate_pos": mutate_pos,
            "original_char": _display_token(tokenizer.decode([orig_id])),
            "replacement_char": _display_token(tokenizer.decode([new_id])),
            "tokens": [_display_token(tokenizer.decode([tid])) for tid in ids],
            "diffs": [round(float(d), 8) for d in diffs],
            "past_max_diff": float(past_max),
            "future_max_diff": float(future_max),
            "passed": bool(past_max < 1e-5),
        }
    )


async def api_train_stop(request: Request):
    del request
    TRAIN_CANCEL_EVENT.set()
    return JSONResponse({"status": "cancelling"})


async def _parse_train_request(request: Request) -> tuple[dict | None, JSONResponse | None]:
    """Extract and validate run_name, profile, text, and source label from JSON or multipart form."""
    content_type = request.headers.get("content-type", "")
    run_name_raw = ""
    profile_key = "quick"
    text = ""
    source_label = "pasted text"

    if "multipart/form-data" in content_type:
        form = await request.form()
        run_name_raw = str(form.get("run_name", "custom"))
        profile_key = str(form.get("profile", "quick"))
        pasted = str(form.get("text", "") or "")
        uploaded = form.get("file")
        if uploaded is not None and hasattr(uploaded, "read"):
            raw_bytes = await uploaded.read()
            if len(raw_bytes) > 10 * 1024 * 1024:
                return None, JSONResponse({"error": "Uploaded file exceeds 10 MB limit."}, status_code=400)
            if raw_bytes:
                fname = getattr(uploaded, "filename", "upload.txt") or "upload.txt"
                source_label = fname
                try:
                    text = _extract_uploaded_text(fname, raw_bytes)
                except Exception as exc:
                    return None, JSONResponse({"error": f"Failed to read file: {exc}"}, status_code=400)
        if not text:
            text = pasted
    else:
        try:
            body = await request.json()
        except Exception:
            return None, JSONResponse({"error": "Invalid request body."}, status_code=400)
        run_name_raw = str(body.get("run_name", "custom"))
        profile_key = str(body.get("profile", "quick"))
        text = str(body.get("text", ""))

    if profile_key not in TRAIN_PROFILES:
        return None, JSONResponse({"error": f"Unknown profile: {profile_key!r}"}, status_code=400)

    profile = TRAIN_PROFILES[profile_key]
    block_size = int(profile["block_size"])
    text = text.replace("\r\n", "\n")
    min_needed = max(block_size * 12, 1000)
    if len(text) < min_needed:
        return None, JSONResponse(
            {
                "error": (
                    f"Corpus is too short ({len(text):,} chars). Provide at least "
                    f"{min_needed:,} characters so both train (90%) and val (10%) splits "
                    f"exceed block_size={block_size}."
                )
            },
            status_code=400,
        )

    return {
        "run_name": _safe_run_name(run_name_raw),
        "profile_key": profile_key,
        "profile": profile,
        "block_size": block_size,
        "text": text,
        "source_label": source_label,
    }, None


def _finalize_training_run(
    ckpt_path: Path,
    model,
    tokenizer,
    cfg: GPTConfig,
    profile_key: str,
    run_name: str,
    device: str,
    n_params: int,
    best_val: float,
    history: list[dict[str, float | int]],
    t0: float,
    emit,
) -> None:
    """Persist training history JSON, generate a sample preview, and emit the done event."""
    history_path = ckpt_path.with_name(f"{ckpt_path.stem}_history.json")
    history_path.write_text(
        json.dumps(
            {
                "model": "gpt",
                "preset": f"{profile_key} ({run_name})",
                "config": asdict(cfg),
                "params": n_params,
                "best_val_loss": best_val,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    sample_ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    sample_ids = model.generate(sample_ctx, max_new_tokens=180, temperature=0.8, top_k=40)[0].tolist()
    emit(
        {
            "type": "done",
            "checkpoint": ckpt_path.name,
            "params": n_params,
            "best_val_loss": round(best_val, 5),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "sample": tokenizer.decode(sample_ids),
        }
    )


def _eval_and_save_step(
    step: int,
    max_iters: int,
    model,
    tokenizer,
    train_data,
    val_data,
    ckpt_path: Path,
    profile: dict,
    profile_key: str,
    run_name: str,
    device: str,
    use_amp: bool,
    history: list[dict[str, float | int]],
    best_val: float,
    t0: float,
    emit,
) -> float:
    """Run validation loss check, checkpoint if improved, and emit a progress event."""
    losses = estimate_loss(
        model,
        train_data,
        val_data,
        batch_size=int(profile["batch_size"]),
        eval_iters=int(profile["eval_iters"]),
        device=device,
        use_amp=use_amp,
    )
    point = {
        "step": step,
        "train_loss": round(losses["train"], 5),
        "val_loss": round(losses["val"], 5),
    }
    history.append(point)
    saved = False
    if losses["val"] < best_val:
        best_val = losses["val"]
        save_checkpoint(
            ckpt_path,
            model=model,
            tokenizer=tokenizer,
            history=history,
            step=step,
            best_val_loss=best_val,
            preset=f"{profile_key} ({run_name})",
        )
        saved = True
    emit(
        {
            "type": "progress",
            "step": step,
            "max_iters": max_iters,
            "train_loss": point["train_loss"],
            "val_loss": point["val_loss"],
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "best_val_loss": round(best_val, 5),
            "saved": saved,
        }
    )
    return best_val


def _run_train_worker(
    parsed: dict,
    ckpt_path: Path,
    emit,
    on_finish,
) -> None:
    """Execute background GPT training loop and emit SSE progress events."""
    run_name = parsed["run_name"]
    profile_key = parsed["profile_key"]
    profile = parsed["profile"]
    block_size = parsed["block_size"]
    text = parsed["text"]

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        use_amp = bool(device == "cuda" and torch.cuda.is_bf16_supported())
        torch.manual_seed(1337)
        if device == "cuda":
            torch.cuda.manual_seed_all(1337)

        tokenizer = CharTokenizer.from_text(text)
        train_data, val_data = split_data(encode_to_tensor(text, tokenizer), train_ratio=0.9)
        cfg = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=block_size,
            n_embd=int(profile["n_embd"]),
            n_head=int(profile["n_head"]),
            n_layer=int(profile["n_layer"]),
            dropout=float(profile["dropout"]),
        )
        model = GPTLanguageModel(cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(profile["lr"]))
        n_params = model.count_parameters()
        max_iters = int(profile["max_iters"])
        eval_interval = int(profile["eval_interval"])
        batch_size = int(profile["batch_size"])

        emit(
            {
                "type": "start",
                "run_name": run_name,
                "checkpoint": ckpt_path.name,
                "source": parsed["source_label"],
                "chars": len(text),
                "vocab_size": tokenizer.vocab_size,
                "params": n_params,
                "device": device,
                "amp": use_amp,
                "max_iters": max_iters,
                "config": asdict(cfg),
            }
        )

        history: list[dict[str, float | int]] = []
        best_val = math.inf
        t0 = time.perf_counter()

        for step in range(max_iters + 1):
            if TRAIN_CANCEL_EVENT.is_set():
                emit({"type": "cancelled", "step": step, "checkpoint": ckpt_path.name if best_val < math.inf else None})
                break

            if step % eval_interval == 0 or step == max_iters:
                best_val = _eval_and_save_step(
                    step, max_iters, model, tokenizer, train_data, val_data, ckpt_path,
                    profile, profile_key, run_name, device, use_amp, history, best_val, t0, emit,
                )
                if step == max_iters:
                    break

            xb, yb = get_batch(train_data, block_size, batch_size, device)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(xb, yb)
            else:
                _, loss = model(xb, yb)
            loss.backward()
            optimizer.step()

        if not TRAIN_CANCEL_EVENT.is_set():
            _finalize_training_run(
                ckpt_path, model, tokenizer, cfg, profile_key, run_name,
                device, n_params, best_val, history, t0, emit,
            )
    except Exception as exc:
        emit({"type": "error", "message": str(exc)})
    finally:
        TRAIN_LOCK.release()
        on_finish()


async def api_train_stream(request: Request):
    """Train a brand-new mini-GPT checkpoint on pasted text or an uploaded .txt/.pdf file."""
    parsed, err = await _parse_train_request(request)
    if err is not None:
        return err
    assert parsed is not None

    ckpt_path = CHECKPOINTS_DIR / f"{parsed['run_name']}.pt"

    if not TRAIN_LOCK.acquire(blocking=False):
        return JSONResponse({"error": "A training job is already running."}, status_code=409)

    TRAIN_CANCEL_EVENT.clear()

    async def event_stream():
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def emit(payload: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, _sse_event(payload))

        def on_finish() -> None:
            loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(
            target=_run_train_worker,
            args=(parsed, ckpt_path, emit, on_finish),
            daemon=True,
        ).start()

        try:
            while True:
                if await request.is_disconnected():
                    TRAIN_CANCEL_EVENT.set()
                    break
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            pass

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/models", api_models, methods=["GET"]),
    Route("/api/history", api_history, methods=["GET"]),
    Route("/api/dataset", api_dataset, methods=["GET"]),
    Route("/api/anomaly/report", api_anomaly_report, methods=["GET"]),
    Route("/api/anomaly/scan", api_anomaly_scan, methods=["POST"]),
    Route("/api/anomaly/batch", api_anomaly_batch, methods=["POST"]),
    Route("/api/next_tokens", api_next_tokens, methods=["POST"]),
    Route("/api/generate/stream", api_generate_stream, methods=["POST"]),
    Route("/api/attention", api_attention, methods=["POST"]),
    Route("/api/causal_test", api_causal_test, methods=["POST"]),
    Route("/api/train/stream", api_train_stream, methods=["POST"]),
    Route("/api/train/stop", api_train_stop, methods=["POST"]),
    Mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)


def main() -> None:
    print("Starting SentinelGPT — AI Server Log Anomaly Studio at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    main()
