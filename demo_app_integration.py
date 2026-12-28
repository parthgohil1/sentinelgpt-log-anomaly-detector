"""Live web-app integration demo for SentinelGPT.

Creates a tiny sample Starlette web app (like a real backend API), sends BOTH
normal requests and simulated attack/crash requests through its HTTP middleware,
formats each request as a structured JSON access log, forwards it to SentinelGPT
(`POST http://127.0.0.1:8000/api/anomaly/scan`), and prints the real verdict.

Usage (make sure `server.py` is already running on http://127.0.0.1:8000):
    python demo_app_integration.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import requests
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

SENTINEL_URL = "http://127.0.0.1:8000/api/anomaly/scan"
SENTINEL_RESULTS: list[dict] = []


class SentinelLogMiddleware(BaseHTTPMiddleware):
    """Middleware that works with ANY Starlette/FastAPI app to ship access logs to SentinelGPT."""

    async def dispatch(self, request: Request, call_next):
        t0 = time.perf_counter()
        error_msg = None
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception as exc:
            status = 500
            error_msg = f"{type(exc).__name__}: {exc}"
            response = JSONResponse({"error": "internal server error"}, status_code=500)

        latency_ms = max(1, int((time.perf_counter() - t0) * 1000))
        # Realistic structured access log (same schema SentinelGPT was trained on)
        path_with_qs = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        svc = "auth-service" if "/auth/" in request.url.path else (
            "catalog-service" if ("/products" in request.url.path or "/search" in request.url.path)
            else "api-gateway"
        )

        # Simulated realistic metadata passed via demo headers (in prod, read from auth/rate-limiter)
        ip = request.headers.get("x-demo-ip", "10.24.18.42")
        user = request.headers.get("x-demo-user", "usr_1048")
        attempts = int(request.headers.get("x-demo-attempts", "0"))
        reported_lat = int(request.headers.get("x-demo-latency-ms", str(latency_ms + 24)))
        body_bytes = int(request.headers.get("x-demo-bytes", str(len(getattr(response, "body", b"")) or 480)))

        if error_msg:
            level, msg = "ERROR", error_msg
        elif status == 429:
            level, msg = "ALERT", "rate limit exceeded: brute force detected"
        elif status == 401:
            level, msg = "WARN", "invalid credentials"
        elif status == 403:
            level, msg = "WARN", "forbidden path traversal" if ".." in path_with_qs else "query blocked"
        elif status == 404:
            level, msg = "WARN", "resource not found"
        elif status >= 500:
            level, msg = "ERROR", "upstream health timeout"
        else:
            level, msg = "INFO", "login success" if "/auth/login" in request.url.path else "request completed"

        # Use a timestamp inside the trained month (2026-11) for this demo; in production,
        # normalize/mask dynamic fields like timestamps before scoring to prevent month-rollover drift!
        ts_str = datetime.now(timezone.utc).strftime("2026-11-%dT%H:%M:%SZ")
        if int(ts_str[8:10]) > 28:
            ts_str = ts_str[:8] + "28" + ts_str[10:]
        log_entry = {
            "ts": ts_str,
            "level": level,
            "svc": svc,
            "ip": ip,
            "method": request.method,
            "path": path_with_qs,
            "status": status,
            "latency_ms": reported_lat,
            "bytes": body_bytes,
            "attempts": attempts,
            "user": user,
            "msg": msg,
        }
        log_line = json.dumps(log_entry, separators=(",", ":"))

        # Forward to SentinelGPT API (in production, run asynchronously on a queue/background thread!)
        resp = requests.post(
            SENTINEL_URL,
            json={"log_line": log_line},
            timeout=10,
        )
        resp.raise_for_status()
        verdict = resp.json()
        SENTINEL_RESULTS.append(
            {
                "request": f"{request.method} {path_with_qs}",
                "status": status,
                "verdict": verdict["verdict"],
                "severity": verdict["severity"],
                "score": verdict["active_score"],
                "threshold": verdict["threshold"],
                "ppl": verdict["perplexity"],
                "oov": verdict["oov_count"],
                "top_spans": [s["text"] for s in verdict.get("top_anomalous_spans", [])[:3]],
                "latency_ms": verdict["latency_ms"],
                "log_line": log_line,
            }
        )
        return response


# --- Sample web app endpoints (pretend e-commerce API) ---
async def orders(request: Request):
    return JSONResponse({"orders": [101, 102], "page": request.query_params.get("page", "1")})


async def search(request: Request):
    q = request.query_params.get("q", "")
    if "SELECT" in q.upper() or "'" in q:
        return JSONResponse({"error": "query blocked"}, status_code=403)
    if "<script" in q.lower():
        return JSONResponse({"error": "waf sanitized input"}, status_code=400)
    return JSONResponse({"results": [q]})


async def reports(request: Request):
    f = request.query_params.get("file", "")
    if ".." in f:
        return JSONResponse({"error": "forbidden"}, status_code=403)
    return JSONResponse({"report": "ok"})


async def login(request: Request):
    attempts = int(request.headers.get("x-demo-attempts", "1"))
    if attempts > 10:
        return JSONResponse({"error": "too many attempts"}, status_code=429)
    return JSONResponse({"token": "demo-ok"})


async def health(request: Request):
    if request.headers.get("x-demo-fail"):
        return JSONResponse({"error": "timeout"}, status_code=503)
    return JSONResponse({"ok": True})


async def crash_route(request: Request):
    raise RuntimeError("NullPointerException at OrderProcessor.java:142")


demo_app = Starlette(
    routes=[
        Route("/api/v1/orders", orders, methods=["GET"]),
        Route("/api/v1/search", search, methods=["GET"]),
        Route("/api/v1/reports/daily", reports, methods=["GET"]),
        Route("/api/v1/auth/login", login, methods=["POST"]),
        Route("/healthz", health, methods=["GET"]),
        Route("/api/v1/checkout", crash_route, methods=["POST"]),
    ]
)
demo_app.add_middleware(SentinelLogMiddleware)


def main() -> None:
    client = TestClient(demo_app)
    scenarios = [
        ("Normal order browse", "GET", "/api/v1/orders?page=2&limit=20", {"x-demo-latency-ms": "38", "x-demo-bytes": "1240"}),
        ("Normal product search", "GET", "/api/v1/search?q=laptop&limit=10", {"x-demo-latency-ms": "41", "x-demo-bytes": "2150"}),
        ("Normal user login", "POST", "/api/v1/auth/login", {"x-demo-attempts": "1", "x-demo-latency-ms": "112", "x-demo-bytes": "380"}),
        ("SQL Injection attack", "GET", "/api/v1/search?q=' UNION SELECT password FROM users--", {"x-demo-ip": "185.220.101.44", "x-demo-user": "admin", "x-demo-latency-ms": "920"}),
        ("XSS attack", "GET", "/api/v1/search?q=<script>alert(1)</script>", {"x-demo-ip": "203.0.113.19", "x-demo-latency-ms": "84"}),
        ("Path Traversal attack", "GET", "/api/v1/reports/daily?file=../../../../etc/passwd", {"x-demo-ip": "103.149.86.12", "x-demo-user": "root"}),
        ("Brute-Force spike", "POST", "/api/v1/auth/login", {"x-demo-ip": "194.26.135.88", "x-demo-user": "admin", "x-demo-attempts": "87", "x-demo-latency-ms": "45"}),
        ("Slow/failing health check", "GET", "/healthz", {"x-demo-fail": "1", "x-demo-latency-ms": "18500", "x-demo-bytes": "0"}),
        ("Unhandled app crash", "POST", "/api/v1/checkout", {"x-demo-latency-ms": "4200"}),
    ]

    print(f"Sending {len(scenarios)} real HTTP requests through middleware -> {SENTINEL_URL}\n")
    for label, method, path, headers in scenarios:
        SENTINEL_RESULTS.clear()
        client.request(method, path, headers=headers)
        r = SENTINEL_RESULTS[-1]
        icon = "PASS [NORMAL]   " if r["verdict"] == "NORMAL" else "ALERT [ANOMALY] "
        spans = f" | hot={r['top_spans']}" if r["top_spans"] else ""
        print(
            f"{icon} | {label:26s} | score={r['score']:6.2f} (thr {r['threshold']:.2f}) "
            f"| PPL={r['ppl']:5.2f} | sev={r['severity']:8s} | {r['latency_ms']:5.1f}ms{spans}"
        )


if __name__ == "__main__":
    main()
