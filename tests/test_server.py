"""API tests for SentinelGPT (Log Anomaly Detector + secondary mini-GPT endpoints)."""

from __future__ import annotations

import json
import unittest

from starlette.testclient import TestClient

from server import app


class TestServerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_index_and_static(self) -> None:
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("SentinelGPT", r.text)
        self.assertIn("Anomaly Scanner", r.text)

        css = self.client.get("/static/styles.css")
        self.assertEqual(css.status_code, 200)
        js = self.client.get("/static/app.js")
        self.assertEqual(js.status_code, 200)

    def test_models_history_dataset(self) -> None:
        models = self.client.get("/api/models")
        self.assertEqual(models.status_code, 200)
        data = models.json()
        self.assertIn("models", data)
        self.assertGreaterEqual(len(data["models"]), 2)
        # Log anomaly detector must be first / primary showcase
        self.assertEqual(data["models"][0]["name"], "logs_gpt.pt")
        self.assertEqual(data["models"][0]["domain"], "anomaly")

        # Secondary Shakespeare checkpoint stays intact with exact parameter count
        gpt_entry = next((m for m in data["models"] if m["name"] == "gpt.pt"), None)
        self.assertIsNotNone(gpt_entry)
        self.assertEqual(gpt_entry["params"], 3_222_593)

        hist = self.client.get("/api/history")
        self.assertEqual(hist.status_code, 200)
        self.assertGreaterEqual(len(hist.json()["runs"]), 1)

        ds = self.client.get("/api/dataset")
        self.assertEqual(ds.status_code, 200)
        self.assertTrue(ds.json()["exists"])
        self.assertEqual(ds.json()["source"], "logs")

    def test_anomaly_report_scan_and_batch(self) -> None:
        rep = self.client.get("/api/anomaly/report")
        self.assertEqual(rep.status_code, 200)
        rd = rep.json()
        self.assertTrue(rd["exists"])
        self.assertIn("gpt_hybrid", rd["scorers"])
        self.assertIn("bigram_mean_nll", rd["scorers"])
        self.assertGreater(rd["scorers"]["gpt_hybrid"]["roc_auc"], 0.90)

        normal_ex = next(e for e in rd["demo_examples"] if e["category"] == "normal")
        sqli_ex = next(e for e in rd["demo_examples"] if e["category"] == "sql_injection")

        r_norm = self.client.post(
            "/api/anomaly/scan",
            json={"log_line": normal_ex["line"], "checkpoint": "logs_gpt.pt", "device": "cpu"},
        )
        self.assertEqual(r_norm.status_code, 200)
        dn = r_norm.json()
        self.assertEqual(dn["verdict"], "NORMAL")
        self.assertEqual(len(dn["per_char"]), len(normal_ex["line"]))
        self.assertIsNotNone(dn["bigram"])

        r_sqli = self.client.post(
            "/api/anomaly/scan",
            json={"log_line": sqli_ex["line"], "checkpoint": "logs_gpt.pt", "device": "cpu"},
        )
        self.assertEqual(r_sqli.status_code, 200)
        da = r_sqli.json()
        self.assertEqual(da["verdict"], "ANOMALOUS")
        self.assertGreater(da["active_score"], dn["active_score"])
        self.assertGreaterEqual(len(da["top_anomalous_spans"]), 1)

        r_batch = self.client.post(
            "/api/anomaly/batch",
            json={"logs": f"{normal_ex['line']}\n{sqli_ex['line']}", "checkpoint": "logs_gpt.pt", "device": "cpu"},
        )
        self.assertEqual(r_batch.status_code, 200)
        bd = r_batch.json()
        self.assertEqual(bd["summary"]["total"], 2)
        self.assertEqual(bd["summary"]["anomalous_count"], 1)
        # Sorted descending by anomaly score
        self.assertEqual(bd["results"][0]["verdict"], "ANOMALOUS")

    def test_anomaly_scan_validation(self) -> None:
        r = self.client.post("/api/anomaly/scan", json={"log_line": "   "})
        self.assertEqual(r.status_code, 400)

    def test_attention_endpoint(self) -> None:
        r = self.client.post(
            "/api/attention",
            json={"checkpoint": "gpt.pt", "text": "ROMEO:", "layer": 0, "head": "mean"},
        )
        self.assertEqual(r.status_code, 200)
        payload = r.json()
        n = len(payload["tokens"])
        self.assertEqual(n, 6)
        self.assertEqual(len(payload["matrix"]), n)
        for q in range(n):
            for k in range(q + 1, n):
                self.assertEqual(payload["matrix"][q][k], 0.0)

    def test_generate_stream_endpoint(self) -> None:
        with self.client.stream(
            "POST",
            "/api/generate/stream",
            json={
                "checkpoint": "gpt.pt",
                "prompt": "ROMEO:",
                "max_new_tokens": 12,
                "temperature": 0.0,
                "seed": 1,
                "device": "cpu",
            },
        ) as resp:
            self.assertEqual(resp.status_code, 200)
            events = []
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        types = [e["type"] for e in events]
        self.assertIn("start", types)
        self.assertIn("done", types)
        self.assertEqual(types.count("token"), 12)

    def test_next_tokens_endpoint(self) -> None:
        r = self.client.post(
            "/api/next_tokens",
            json={"checkpoint": "gpt.pt", "prompt": "ROMEO:", "temperature": 0.8, "top_k": 5, "display_n": 12, "device": "cpu"},
        )
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(len(d["candidates"]), 12)
        kept = [c for c in d["candidates"] if c["kept"]]
        self.assertEqual(len(kept), 5)
        self.assertAlmostEqual(sum(c["prob"] for c in kept), 1.0, places=3)
        self.assertGreaterEqual(d["entropy_bits"], 0.0)

    def test_attention_all_heads_and_causal_test(self) -> None:
        r = self.client.post(
            "/api/attention",
            json={
                "checkpoint": "logs_gpt.pt",
                "text": '{"method":"GET","path":"/healthz"}',
                "layer": 0,
                "head": "mean",
                "include_all_heads": True,
                "device": "cpu",
            },
        )
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(len(d["all_heads"]), d["n_head"])

        ct = self.client.post(
            "/api/causal_test",
            json={"checkpoint": "logs_gpt.pt", "text": '{"svc":"api-gateway","status":200}', "mutate_pos": 10, "device": "cpu"},
        )
        self.assertEqual(ct.status_code, 200)
        cd = ct.json()
        self.assertTrue(cd["passed"])
        self.assertLess(cd["past_max_diff"], 1e-5)
        self.assertGreater(cd["future_max_diff"], 0.0)

    def test_train_validation_error_on_short_text(self) -> None:
        r = self.client.post(
            "/api/train/stream",
            json={"run_name": "too_short", "profile": "quick", "text": "hello world"},
        )
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
