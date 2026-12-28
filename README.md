# SentinelGPT — AI Server Log Anomaly & Intrusion Detector

An end-to-end **unsupervised server log anomaly & intrusion detector** built on a from-scratch PyTorch decoder-only Transformer (`GPTLanguageModel`). Trained strictly on normal JSON HTTP/API/auth logs using RTX 3050 `bf16` AMP, it scores live log lines via negative log-likelihood (perplexity), localized top-k surprise spikes, and end-of-line boundary surprise—with a **Bigram perplexity baseline** and **leak-free threshold calibration** for honest evaluation.

*(The original Tiny Shakespeare checkpoint `checkpoints/gpt.pt` remains supported as a secondary selectable model in the dropdown.)*

## Screenshots

### Anomaly Scanner — Live SQL Injection Detection & Character Surprise Heatmap
![SentinelGPT Anomaly Scanner](docs/anomaly-scanner.png)

### Eval & Benchmarks — ROC Curve, Confusion Matrix & KPIs (Leak-Free `val_normal` P99)
![SentinelGPT Eval Overview](docs/eval-overview.png)

### Score Distribution & Per-Category Detection Rates (GPT vs Bigram)
![SentinelGPT Score Distribution and Category Breakdown](docs/eval-breakdown.png)

### Architecture Pipeline & Dataset Inspector
![SentinelGPT Architecture and Dataset Inspector](docs/architecture.png)

## Evaluation Results (Leak-Free, `val_normal` P99 Threshold)

Trained on **8,000 normal-only logs** (`1.86M` params, `block_size=288`, `bf16` AMP, 110.7s on RTX 3050 Laptop GPU 4 GB), calibrated strictly on **1,200 normal-only val logs**, and evaluated on **1,260 held-out test logs** (560 normal + 70 tricky normal edge cases + 630 anomalies across 7 categories).

| Model / Scorer | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR | Threshold | Oracle F1 (ref) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT Localized Hybrid** *(Mean + Top-8 + EOS z-score)* | **1.0000** | **1.0000** | **98.4%** | **100.0%** | **0.9921** | **1.59%** | `1.844` | `1.0000` |
| GPT Mean NLL *(Perplexity)* | 0.9976 | 0.9977 | 99.2% | 97.0% | 0.9807 | 0.79% | `0.275` | 0.9839 |
| GPT P95 Char Surprise | 0.9682 | 0.9802 | 98.7% | 94.4% | 0.9651 | 1.27% | `2.342` | 0.9706 |
| Bigram Baseline *(Mean NLL)* | 0.9576 | 0.9737 | 98.3% | 92.4% | 0.9525 | 1.59% | `1.992` | 0.9547 |

- **Training Loss:** GPT `val = 0.2373` vs Bigram `val = 1.8408`
- **Median Perplexity Separation:** GPT `Normal 1.25 vs Anomaly 8.36` (6.7×) vs Bigram `Normal 6.38 vs Anomaly 12.23` (1.9×)
- **Confusion Matrix (GPT Hybrid @ `val_p99`):** `620 TN` / `10 FP` / `0 FN` / `630 TP`
- **Per-Category Detection:** `100.0%` recall on all 7 anomaly types (`sql_injection`, `xss`, `path_traversal`, `crash_exception`, `malformed_json`, `brute_force`, `latency_status_anomaly`); `normal` FPR `0.9%` (5/560); `normal_edge` FPR `7.1%` (5/70)

> **Honest note:** Near-ceiling scores reflect the clean synthetic log generator. On messy production traffic with free-form user input, new deploys, and dynamic timestamps/UUIDs, normalize dynamic fields before scoring and retrain periodically on scrubbed production logs.

## Architecture & Leakage-Free Design

| Component | Purpose |
| :--- | :--- |
| `log_dataset.py` | Generates `data/logs/{train_normal.txt, val_normal.txt, test_labeled.jsonl}` with zero attack leakage in train/val and uniform timestamps across splits |
| `gpt.py` | From-scratch PyTorch `GPTLanguageModel` (`--val-data`, `--include-unk`, `--domain anomaly`, `bf16` AMP, `weights_only=True` checkpoints) |
| `bigram.py` | Baseline Bigram model trained on the exact same normal logs and vocabulary (with `<UNK>` support) |
| `anomaly.py` | Perplexity + per-character surprise scoring, 50%-overlap sliding window for long payloads, anomalous substring extraction, ROC-AUC/PR-AUC/F1 metrics |
| `evaluate.py` | Calibrates deployed thresholds strictly on `val_normal.txt` (P95/P98/P99/P99.5/Mean+3σ), evaluates on held-out `test_labeled.jsonl`, outputs `checkpoints/logs_eval.json` |
| `server.py` + `web/` | Starlette + Uvicorn dashboard with **Anomaly Scanner**, **Batch Scan**, **Eval & Benchmarks**, **Attention Lab**, **Log / Token Playground**, and **Train Studio** |
| `demo_app_integration.py` | Live middleware integration demo sending real normal & attack HTTP requests to `POST /api/anomaly/scan` (~13–16 ms per log) |
| `tests/` | 22 unit & API tests covering dataset leakage invariants, `<UNK>` OOV flagging, sliding-window scoring, ROC-AUC math, causal masking, and HTTP/SSE endpoints |

## Quick Start

```powershell
# 0. Install dependencies (install CUDA PyTorch wheel first if using an NVIDIA GPU)
pip install -r requirements.txt

# 1. Generate leak-free dataset
python log_dataset.py

# 2. Train Bigram baseline on normal logs
python bigram.py --data data/logs/train_normal.txt --val-data data/logs/val_normal.txt --include-unk --save checkpoints/logs_bigram.pt --save-history checkpoints/logs_bigram_history.json --skip-sample

# 3. Train GPTLanguageModel on normal logs (RTX 3050 bf16 AMP)
python gpt.py --data data/logs/train_normal.txt --val-data data/logs/val_normal.txt --include-unk --domain anomaly --preset tiny --block-size 288 --n-embd 192 --n-head 4 --n-layer 4 --dropout 0.1 --batch-size 24 --lr 8e-4 --max-iters 1800 --eval-interval 300 --eval-iters 50 --amp --save checkpoints/logs_gpt.pt --skip-sample

# 4. Calibrate thresholds on val_normal & evaluate on held-out test set
python evaluate.py

# 5. Launch the web studio
python server.py
# Open http://127.0.0.1:8000

# 6. Run live web-app middleware demo (in a second terminal while server.py is running)
python demo_app_integration.py

# 7. Run all 22 unit & API tests
python -m unittest discover -s tests -v
```

## Integrating With Any Web App

- **In-app middleware (Python/Node/etc.):** Send each JSON request log asynchronously to `POST http://127.0.0.1:8000/api/anomaly/scan` and alert on `verdict == "ANOMALOUS"`.
- **Log shipper (no app code changes):** Watch your log file (e.g., Fluent Bit, Filebeat, Vector) and POST batches of up to 100 lines to `POST http://127.0.0.1:8000/api/anomaly/batch`.
- **Production tip:** Mask dynamic fields like timestamps and UUIDs before training/scoring to avoid month-rollover drift (caught live in `demo_app_integration.py` when `2026-12` logs hit a `2026-11`-trained model!).
