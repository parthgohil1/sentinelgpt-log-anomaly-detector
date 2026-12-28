"""Realistic HTTP/API/Auth server log dataset generator for leak-free anomaly detection.

Generates strictly separated splits under ``data/logs/``:
  - ``train_normal.txt``   : ONLY normal logs (used to train GPT & Bigram)
  - ``val_normal.txt``     : ONLY normal logs (model selection + leak-free threshold calibration)
  - ``test_labeled.jsonl`` : Held-out normal logs (incl. tricky edge cases) + 7 anomaly categories

Usage:
    python log_dataset.py
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_LOG_DIR = PROJECT_ROOT / "data" / "logs"

# Service -> realistic (method, path_template, status_choices, latency_range_ms, bytes_range, msgs)
NORMAL_ENDPOINTS: list[dict] = [
    {
        "svc": "api-gateway",
        "method": "GET",
        "paths": [
            "/healthz",
            "/readyz",
        ],
        "statuses": [(200, 0.99), (200, 0.01)],
        "lat": (3, 18),
        "bytes": (42, 128),
        "msgs": ["health check ok", "readiness ok"],
    },
    {
        "svc": "api-gateway",
        "method": "GET",
        "paths": [
            "/api/v1/orders?page={page}&limit={limit}",
            "/api/v1/orders/{item_id}",
            "/api/v1/invoices?page={page}",
            "/api/v1/invoices/{item_id}",
        ],
        "statuses": [(200, 0.93), (304, 0.03), (404, 0.04)],
        "lat": (18, 95),
        "bytes": (420, 4800),
        "msgs": ["request completed", "cache hit"],
    },
    {
        "svc": "user-service",
        "method": "GET",
        "paths": [
            "/api/v1/users/me",
            "/api/v1/users/{item_id}/profile",
            "/api/v1/users?role={role}&page={page}",
        ],
        "statuses": [(200, 0.94), (304, 0.02), (404, 0.04)],
        "lat": (14, 72),
        "bytes": (280, 2600),
        "msgs": ["request completed", "profile fetched"],
    },
    {
        "svc": "user-service",
        "method": "PATCH",
        "paths": [
            "/api/v1/users/me",
            "/api/v1/users/{item_id}/preferences",
        ],
        "statuses": [(200, 0.92), (400, 0.05), (404, 0.03)],
        "lat": (28, 120),
        "bytes": (190, 950),
        "msgs": ["profile updated", "preferences saved"],
    },
    {
        "svc": "auth-service",
        "method": "POST",
        "paths": [
            "/api/v1/auth/login",
            "/api/v1/auth/refresh",
        ],
        "statuses": [(200, 0.90), (401, 0.10)],
        "lat": (65, 190),
        "bytes": (220, 740),
        "msgs": ["login success", "token refreshed"],
    },
    {
        "svc": "auth-service",
        "method": "POST",
        "paths": [
            "/api/v1/auth/logout",
        ],
        "statuses": [(204, 0.97), (200, 0.03)],
        "lat": (12, 55),
        "bytes": (0, 120),
        "msgs": ["session revoked"],
    },
    {
        "svc": "billing-service",
        "method": "POST",
        "paths": [
            "/api/v1/orders",
            "/api/v1/payments/intent",
            "/api/v1/subscriptions/renew",
        ],
        "statuses": [(201, 0.88), (200, 0.07), (400, 0.05)],
        "lat": (48, 220),
        "bytes": (310, 1850),
        "msgs": ["order created", "payment authorized", "subscription active"],
    },
    {
        "svc": "catalog-service",
        "method": "GET",
        "paths": [
            "/api/v1/products?category={cat}&page={page}",
            "/api/v1/products/{item_id}",
            "/api/v1/search?q={term}&limit={limit}",
        ],
        "statuses": [(200, 0.95), (304, 0.02), (404, 0.03)],
        "lat": (15, 110),
        "bytes": (560, 8400),
        "msgs": ["request completed", "search ok"],
    },
    {
        "svc": "analytics-service",
        "method": "GET",
        "paths": [
            "/api/v1/reports/daily?date={date}",
            "/api/v1/metrics/summary?window={window}",
        ],
        "statuses": [(200, 0.96), (304, 0.04)],
        "lat": (85, 310),
        "bytes": (1800, 18500),
        "msgs": ["report generated", "metrics ok"],
    },
    {
        "svc": "api-gateway",
        "method": "DELETE",
        "paths": [
            "/api/v1/sessions/{item_id}",
            "/api/v1/cart/items/{item_id}",
        ],
        "statuses": [(204, 0.86), (200, 0.09), (404, 0.05)],
        "lat": (18, 82),
        "bytes": (0, 210),
        "msgs": ["resource deleted"],
    },
]

CATEGORIES = ["books", "electronics", "home", "audio", "fitness", "office"]
SEARCH_TERMS = ["laptop", "desk", "lamp", "chair", "mouse", "keyboard", "monitor", "notebook", "headphones", "cable"]
ROLES = ["member", "editor", "viewer"]
WINDOWS = ["1h", "24h", "7d"]
INTERNAL_SUBNETS = ["10.24.10", "10.24.14", "10.24.18", "10.24.22", "192.168.12", "192.168.14"]
EXTERNAL_ATTACK_IPS = [
    "185.220.101.44",
    "45.155.205.93",
    "91.199.212.52",
    "194.26.135.88",
    "203.0.113.19",
    "198.51.100.77",
    "103.149.86.12",
]


def _pick_weighted(rng: random.Random, choices: list[tuple[int, float]]) -> int:
    total = sum(w for _, w in choices)
    r = rng.random() * total
    acc = 0.0
    for val, w in choices:
        acc += w
        if r <= acc:
            return val
    return choices[-1][0]


def _fmt_ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _rand_ip(rng: random.Random) -> str:
    subnet = rng.choice(INTERNAL_SUBNETS)
    return f"{subnet}.{rng.randint(2, 240)}"


def _rand_user(rng: random.Random) -> str:
    return f"usr_{rng.randint(1000, 8999)}"


def _build_json_line(payload: dict) -> str:
    return json.dumps(payload, separators=(",", ":"))


def _make_normal_log(rng: random.Random, dt: datetime, hard_edge: bool = False) -> str:
    ep = rng.choice(NORMAL_ENDPOINTS)
    path_tpl = rng.choice(ep["paths"])
    date_str = f"2026-11-{rng.randint(1, 28):02d}"
    path = path_tpl.format(
        page=rng.randint(1, 12 if not hard_edge else 24),
        limit=rng.choice([10, 20, 50]),
        item_id=rng.randint(100, 9999),
        role=rng.choice(ROLES),
        cat=rng.choice(CATEGORIES),
        term=rng.choice(SEARCH_TERMS),
        date=date_str,
        window=rng.choice(WINDOWS),
    )

    if hard_edge:
        edge_kind = rng.choice(["auth_401", "not_found", "slow_report", "bad_input", "multi_param"])
        if edge_kind == "auth_401":
            return _build_json_line(
                {
                    "ts": _fmt_ts(dt),
                    "level": "WARN",
                    "svc": "auth-service",
                    "ip": _rand_ip(rng),
                    "method": "POST",
                    "path": "/api/v1/auth/login",
                    "status": 401,
                    "latency_ms": rng.randint(85, 195),
                    "bytes": rng.randint(180, 320),
                    "attempts": rng.randint(1, 2),
                    "user": _rand_user(rng),
                    "msg": "invalid credentials",
                }
            )
        if edge_kind == "not_found":
            return _build_json_line(
                {
                    "ts": _fmt_ts(dt),
                    "level": "WARN",
                    "svc": "catalog-service",
                    "ip": _rand_ip(rng),
                    "method": "GET",
                    "path": f"/api/v1/products/{rng.randint(8000, 9999)}",
                    "status": 404,
                    "latency_ms": rng.randint(18, 68),
                    "bytes": rng.randint(120, 240),
                    "attempts": 0,
                    "user": _rand_user(rng),
                    "msg": "resource not found",
                }
            )
        if edge_kind == "slow_report":
            return _build_json_line(
                {
                    "ts": _fmt_ts(dt),
                    "level": "INFO",
                    "svc": "analytics-service",
                    "ip": _rand_ip(rng),
                    "method": "GET",
                    "path": f"/api/v1/reports/daily?date={date_str}",
                    "status": 200,
                    "latency_ms": rng.randint(240, 390),
                    "bytes": rng.randint(8000, 24000),
                    "attempts": 0,
                    "user": _rand_user(rng),
                    "msg": "report generated",
                }
            )
        if edge_kind == "bad_input":
            return _build_json_line(
                {
                    "ts": _fmt_ts(dt),
                    "level": "WARN",
                    "svc": "billing-service",
                    "ip": _rand_ip(rng),
                    "method": "POST",
                    "path": "/api/v1/orders",
                    "status": 400,
                    "latency_ms": rng.randint(24, 95),
                    "bytes": rng.randint(180, 360),
                    "attempts": 0,
                    "user": _rand_user(rng),
                    "msg": "validation failed",
                }
            )
        return _build_json_line(
            {
                "ts": _fmt_ts(dt),
                "level": "INFO",
                "svc": "catalog-service",
                "ip": _rand_ip(rng),
                "method": "GET",
                "path": f"/api/v1/products?category={rng.choice(CATEGORIES)}&page={rng.randint(1, 15)}",
                "status": 200,
                "latency_ms": rng.randint(15, 110),
                "bytes": rng.randint(560, 8400),
                "attempts": 0,
                "user": _rand_user(rng),
                "msg": "request completed",
            }
        )

    status = _pick_weighted(rng, ep["statuses"])
    attempts = 0
    level = "INFO"
    if status == 401:
        level = "WARN"
        msg = "invalid credentials"
        attempts = rng.randint(1, 2)
    elif status == 404:
        level = "WARN"
        msg = "resource not found"
    elif status == 400:
        level = "WARN"
        msg = "validation failed"
    else:
        msg = rng.choice(ep["msgs"])
        if ep["svc"] == "auth-service" and path == "/api/v1/auth/login":
            attempts = 1
            msg = "login success"
        elif ep["svc"] == "auth-service" and path == "/api/v1/auth/refresh":
            msg = "token refreshed"

    payload = {
        "ts": _fmt_ts(dt),
        "level": level,
        "svc": ep["svc"],
        "ip": _rand_ip(rng),
        "method": ep["method"],
        "path": path,
        "status": status,
        "latency_ms": rng.randint(*ep["lat"]),
        "bytes": rng.randint(*ep["bytes"]) if status != 204 else 0,
        "attempts": attempts,
        "user": _rand_user(rng),
        "msg": msg,
    }
    return _build_json_line(payload)


def _make_anomaly(rng: random.Random, dt: datetime, category: str) -> str:
    ip = rng.choice(EXTERNAL_ATTACK_IPS) if rng.random() < 0.7 else _rand_ip(rng)
    user = rng.choice(["admin", "root", "svc_backup", "anonymous", _rand_user(rng)])

    if category == "sql_injection":
        payload_path = rng.choice([
            f"/api/v1/users/{rng.randint(1, 50)}' OR '1'='1--",
            "/api/v1/search?q=' UNION SELECT username,password FROM users--",
            "/api/v1/orders?page=1; DROP TABLE orders;--",
            "/api/v1/products/12 AND 1=CONVERT(int,(SELECT @@version))",
            "/api/v1/search?q=laptop%27%20UNION%20SELECT%20null%2Cpassword_hash%20FROM%20auth_users--",
            "/api/v1/auth/login?user=admin'--&debug=1",
            "/api/v1/invoices?id=42 OR SLEEP(5)--",
        ])
        return _build_json_line({
            "ts": _fmt_ts(dt),
            "level": rng.choice(["WARN", "ERROR"]),
            "svc": rng.choice(["user-service", "catalog-service", "api-gateway", "auth-service"]),
            "ip": ip,
            "method": rng.choice(["GET", "POST"]),
            "path": payload_path,
            "status": rng.choice([400, 403, 500]),
            "latency_ms": rng.randint(420, 5200),
            "bytes": rng.randint(180, 9200),
            "attempts": rng.randint(0, 3),
            "user": user,
            "msg": rng.choice(["sql syntax error", "query blocked", "request completed"]),
        })

    if category == "xss":
        payload_path = rng.choice([
            "/api/v1/search?q=<script>alert(document.cookie)</script>",
            "/api/v1/products?category=<img src=x onerror=alert(1)>",
            "/api/v1/search?q=%3Csvg%2Fonload%3Dfetch('https://evil.test/c')%3E",
            "/api/v1/users/profile?name=javascript:alert(1)",
            "/api/v1/search?q=\"><iframe src=\"https://phish.example\"></iframe>",
            "/api/v1/orders?note=<body onload=prompt(1)>",
        ])
        return _build_json_line({
            "ts": _fmt_ts(dt),
            "level": rng.choice(["WARN", "INFO"]),
            "svc": rng.choice(["catalog-service", "api-gateway", "user-service"]),
            "ip": ip,
            "method": "GET",
            "path": payload_path,
            "status": rng.choice([400, 403, 200]),
            "latency_ms": rng.randint(15, 180),
            "bytes": rng.randint(240, 2900),
            "attempts": 0,
            "user": user,
            "msg": rng.choice(["waf sanitized input", "validation failed", "request completed"]),
        })

    if category == "path_traversal":
        payload_path = rng.choice([
            "/api/v1/reports/daily?file=../../../../etc/passwd",
            "/api/v1/files/..%2f..%2f..%2fetc%2fshadow",
            "/api/v1/static/..\\..\\Windows\\System32\\config\\SAM",
            "/api/v1/products/../../../../proc/self/environ",
            "/api/v1/invoices?download=..%252f..%252f.env",
            "/api/v1/reports/../../../../var/log/auth.log",
        ])
        return _build_json_line({
            "ts": _fmt_ts(dt),
            "level": rng.choice(["WARN", "ERROR"]),
            "svc": rng.choice(["analytics-service", "api-gateway", "billing-service"]),
            "ip": ip,
            "method": "GET",
            "path": payload_path,
            "status": rng.choice([400, 403, 404, 500]),
            "latency_ms": rng.randint(12, 160),
            "bytes": rng.randint(120, 4200),
            "attempts": 0,
            "user": user,
            "msg": rng.choice(["forbidden path traversal", "permission denied", "resource not found"]),
        })

    if category == "crash_exception":
        msg = rng.choice([
            "NullPointerException at OrderProcessor.java:142",
            "Traceback (most recent call last): KeyError: 'tenant_id'",
            "panic: runtime error: invalid memory address or nil pointer dereference",
            "OOMKilled: container exceeded 2048Mi memory limit",
            "FATAL: connection pool exhausted after 30000ms",
            "Segmentation fault (core dumped) in worker pid=4481",
            "DatabaseDeadlockException: transaction rolled back",
        ])
        return _build_json_line({
            "ts": _fmt_ts(dt),
            "level": rng.choice(["ERROR", "FATAL", "CRITICAL"]),
            "svc": rng.choice(["billing-service", "api-gateway", "user-service", "analytics-service"]),
            "ip": _rand_ip(rng),
            "method": rng.choice(["GET", "POST", "PATCH"]),
            "path": rng.choice(["/api/v1/orders", "/api/v1/payments/intent", "/api/v1/users/me", "/api/v1/reports/daily"]),
            "status": rng.choice([500, 502, 503]),
            "latency_ms": rng.randint(850, 30000),
            "bytes": rng.randint(0, 640),
            "attempts": 0,
            "user": _rand_user(rng),
            "msg": msg,
        })

    if category == "malformed_json":
        kind = rng.choice(["truncated", "missing_quote", "bad_comma", "raw_garbage", "unclosed_brace", "broken_kv"])
        ts = _fmt_ts(dt)
        if kind == "truncated":
            return f'{{"ts":"{ts}","level":"INFO","svc":"billing-service","ip":"{_rand_ip(rng)}","method":"POST","path":"/api/v1/ord'
        if kind == "missing_quote":
            return f'{{ts:"{ts}",level:ERROR,svc:api-gateway,status:500,latency_ms:999,msg:parse fail}}'
        if kind == "bad_comma":
            return f'{{"ts":"{ts}","level":"INFO","svc":"api-gateway",,"ip":"{_rand_ip(rng)}","status":200,,,"bytes":}}'
        if kind == "raw_garbage":
            return rng.choice([
                f"{ts} [BROKEN] >>> %%%%###NULLBYTE### upstream reset by peer!!!",
                f"GET /??? HTTP/0.9 \\x00\\xff\\xfe CORRUPTED_FRAME [{ts}]",
                f"<<<MALFORMED_PAYLOAD>>> {{{{status=NaN latency=-42}}}} {ts}",
            ])
        if kind == "unclosed_brace":
            return f'{{"ts":"{ts}","level":"INFO","svc":"user-service","ip":"{_rand_ip(rng)}","method":"GET","path":"/api/v1/users/me","status":200,"latency_ms":42,"bytes":512,"attempts":0,"user":"{_rand_user(rng)}","msg":"request completed"'
        return f'{{"ts":"{ts}","level":"INFO","svc":,"status":"two_hundred","latency_ms":null,"msg":"corrupt"}}'

    if category == "brute_force":
        return _build_json_line({
            "ts": _fmt_ts(dt),
            "level": rng.choice(["WARN", "ERROR", "ALERT"]),
            "svc": "auth-service",
            "ip": ip,
            "method": "POST",
            "path": rng.choice([
                "/api/v1/auth/login",
                "/api/v1/auth/admin/token",
                "/api/v1/auth/otp/verify",
            ]),
            "status": rng.choice([401, 429, 403]),
            "latency_ms": rng.randint(15, 260),
            "bytes": rng.randint(120, 420),
            "attempts": rng.randint(28, 240),
            "user": rng.choice(["admin", "root", "ops_lead", "administrator", f"admin_{rng.randint(1, 9)}"]),
            "msg": rng.choice([
                "rate limit exceeded: brute force detected",
                "account locked after repeated failed logins",
                "credential stuffing burst blocked",
            ]),
        })

    # latency_status_anomaly (subtle structural/semantic anomalies, often ZERO OOV chars!)
    subkind = rng.choice(["slow_health", "timeout_504", "exfil_bytes", "service_mismatch", "status_msg_conflict"])
    if subkind == "slow_health":
        return _build_json_line({
            "ts": _fmt_ts(dt),
            "level": "WARN",
            "svc": "api-gateway",
            "ip": _rand_ip(rng),
            "method": "GET",
            "path": "/healthz",
            "status": 503,
            "latency_ms": rng.randint(8400, 29500),
            "bytes": 0,
            "attempts": 0,
            "user": _rand_user(rng),
            "msg": "upstream health timeout",
        })
    if subkind == "timeout_504":
        return _build_json_line({
            "ts": _fmt_ts(dt),
            "level": "ERROR",
            "svc": rng.choice(["billing-service", "api-gateway", "catalog-service"]),
            "ip": _rand_ip(rng),
            "method": "GET",
            "path": "/api/v1/orders?page=1&limit=20",
            "status": 504,
            "latency_ms": rng.randint(28000, 62000),
            "bytes": 0,
            "attempts": 0,
            "user": _rand_user(rng),
            "msg": "gateway timeout exceeded",
        })
    if subkind == "exfil_bytes":
        return _build_json_line({
            "ts": _fmt_ts(dt),
            "level": "INFO",
            "svc": "user-service",
            "ip": ip,
            "method": "GET",
            "path": "/api/v1/users/export/all",
            "status": 200,
            "latency_ms": rng.randint(4200, 18500),
            "bytes": rng.randint(45_000_000, 280_000_000),
            "attempts": 0,
            "user": rng.choice(["usr_0001", "temp_contractor", "anonymous"]),
            "msg": "bulk export completed",
        })
    if subkind == "service_mismatch":
        return _build_json_line({
            "ts": _fmt_ts(dt),
            "level": "WARN",
            "svc": "catalog-service",
            "ip": ip,
            "method": "DELETE",
            "path": "/api/v1/admin/keys/rotate-all",
            "status": 403,
            "latency_ms": rng.randint(320, 1400),
            "bytes": rng.randint(80, 240),
            "attempts": rng.randint(5, 19),
            "user": "guest",
            "msg": "unauthorized privilege escalation attempt",
        })
    return _build_json_line({
        "ts": _fmt_ts(dt),
        "level": "INFO",
        "svc": "auth-service",
        "ip": ip,
        "method": "GET",
        "path": "/api/v1/auth/login",
        "status": 500,
        "latency_ms": rng.randint(14500, 25000),
        "bytes": 999999,
        "attempts": 14,
        "user": "root",
        "msg": "login success",
    })


ANOMALY_CATEGORIES = [
    "sql_injection",
    "xss",
    "path_traversal",
    "crash_exception",
    "malformed_json",
    "brute_force",
    "latency_status_anomaly",
]


def generate_dataset(
    out_dir: Path = DEFAULT_LOG_DIR,
    train_lines: int = 8000,
    val_lines: int = 1200,
    test_normal: int = 560,
    test_hard_normal: int = 70,
    test_per_anomaly: int = 90,
    seed: int = 2026,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rng = random.Random(seed)
    val_rng = random.Random(seed + 101)
    test_rng = random.Random(seed + 202)

    base_dt = datetime(2026, 11, 1, 0, 0, 0, tzinfo=timezone.utc)

    def _rand_ts_dt(rng: random.Random) -> datetime:
        # Spread timestamps uniformly across the same month in every split
        # so the model cannot overfit to a train-only day prefix (no temporal covariate shift).
        return base_dt + timedelta(
            days=rng.randint(0, 27),
            hours=rng.randint(0, 23),
            minutes=rng.randint(0, 59),
            seconds=rng.randint(0, 59),
        )

    def gen_normal_lines(rng: random.Random, count: int) -> list[str]:
        return [_make_normal_log(rng, _rand_ts_dt(rng), hard_edge=False) for _ in range(count)]

    train_data = gen_normal_lines(train_rng, train_lines)
    val_data = gen_normal_lines(val_rng, val_lines)

    test_records: list[dict] = []
    for _ in range(test_normal):
        test_records.append(
            {
                "id": f"n_{len(test_records):04d}",
                "line": _make_normal_log(test_rng, _rand_ts_dt(test_rng), hard_edge=False),
                "label": 0,
                "category": "normal",
            }
        )
    for _ in range(test_hard_normal):
        test_records.append(
            {
                "id": f"hn_{len(test_records):04d}",
                "line": _make_normal_log(test_rng, _rand_ts_dt(test_rng), hard_edge=True),
                "label": 0,
                "category": "normal_edge",
            }
        )
    for cat in ANOMALY_CATEGORIES:
        for _ in range(test_per_anomaly):
            test_records.append(
                {
                    "id": f"{cat[:4]}_{len(test_records):04d}",
                    "line": _make_anomaly(test_rng, _rand_ts_dt(test_rng), cat),
                    "label": 1,
                    "category": cat,
                }
            )
    test_rng.shuffle(test_records)

    train_path = out_dir / "train_normal.txt"
    val_path = out_dir / "val_normal.txt"
    test_path = out_dir / "test_labeled.jsonl"
    meta_path = out_dir / "metadata.json"

    train_path.write_text("\n".join(train_data) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(val_data) + "\n", encoding="utf-8")
    test_path.write_text(
        "\n".join(json.dumps(rec) for rec in test_records) + "\n",
        encoding="utf-8",
    )

    cat_counts = Counter(rec["category"] for rec in test_records)
    metadata = {
        "seed": seed,
        "schema": "JSON structured HTTP/API/auth server logs",
        "splits": {
            "train_normal": {"file": train_path.name, "lines": len(train_data), "chars": train_path.stat().st_size, "only_normal": True},
            "val_normal": {"file": val_path.name, "lines": len(val_data), "chars": val_path.stat().st_size, "only_normal": True},
            "test_labeled": {
                "file": test_path.name,
                "lines": len(test_records),
                "normal_count": sum(1 for r in test_records if r["label"] == 0),
                "anomaly_count": sum(1 for r in test_records if r["label"] == 1),
                "categories": dict(sorted(cat_counts.items())),
            },
        },
        "leakage_policy": "train_normal and val_normal contain strictly normal logs; test_labeled is held-out and never used for training or default threshold calibration.",
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate leak-free server log anomaly dataset.")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_LOG_DIR))
    parser.add_argument("--train-lines", type=int, default=8000)
    parser.add_argument("--val-lines", type=int, default=1200)
    parser.add_argument("--test-normal", type=int, default=560)
    parser.add_argument("--test-hard-normal", type=int, default=70)
    parser.add_argument("--test-per-anomaly", type=int, default=90)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = generate_dataset(
        out_dir=Path(args.out_dir),
        train_lines=args.train_lines,
        val_lines=args.val_lines,
        test_normal=args.test_normal,
        test_hard_normal=args.test_hard_normal,
        test_per_anomaly=args.test_per_anomaly,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
