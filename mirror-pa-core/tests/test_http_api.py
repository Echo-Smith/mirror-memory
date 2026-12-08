"""End-to-end tests for Headless HTTP /v1 REST API, Bearer Auth, Optional Studio Mount, and Secret Redaction."""
from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from agent_memory.http_api import create_http_server


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None, token: str = "") -> tuple[int, dict]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestHTTPAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="agent_mem_http_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_headless_api_auth_and_full_lifecycle(self) -> None:
        secret = "test-secret-token-999"
        server, hub = create_http_server(
            self.tmp / "headless",
            host="127.0.0.1",
            port=0,
            default_profile="general",
            api_key=secret,
            enable_studio=False,
        )
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            # 1) Root returns headless JSON (not HTML), /v1/health requires no auth
            code, root_data = _http_json(f"{base}/")
            self.assertEqual(code, 200)
            self.assertEqual(root_data["mode"], "headless-api")

            code, health = _http_json(f"{base}/v1/health")
            self.assertEqual(code, 200)
            self.assertTrue(health["ok"])
            self.assertFalse(health["studio_enabled"])

            # 2) Bearer auth rejects missing/wrong token
            code, _ = _http_json(f"{base}/v1/namespaces")
            self.assertEqual(code, 401)
            code, _ = _http_json(f"{base}/v1/namespaces", token="wrong-key")
            self.assertEqual(code, 401)

            # 3) Create namespace with coding profile
            code, ns_res = _http_json(
                f"{base}/v1/namespaces",
                method="POST",
                payload={"namespace": "repo_alpha", "profile": "coding"},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertEqual(ns_res["space"]["profile"], "coding")

            # 4) Observe normal + privacy_mode
            code, priv_res = _http_json(
                f"{base}/v1/memory/observe",
                method="POST",
                payload={"namespace": "repo_alpha", "text": "临时密文不要入库", "privacy_mode": True},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertFalse(priv_res["stored"])

            code, obs_res = _http_json(
                f"{base}/v1/memory/observe",
                method="POST",
                payload={
                    "namespace": "repo_alpha",
                    "text": "这个项目使用 Python 3.12 和 SQLite WAL，禁止修改 schema_v1.sql。",
                    "metadata": {"env": "prod"},
                },
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertTrue(obs_res["stored"])
            cid = obs_res["chunk_id"]

            # 5) Consolidate & Recall & Items
            code, cons_res = _http_json(
                f"{base}/v1/memory/consolidate",
                method="POST",
                payload={"namespace": "repo_alpha"},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertGreaterEqual(cons_res["consolidation"]["batches_processed"], 1)

            code, rec_res = _http_json(
                f"{base}/v1/memory/recall",
                method="POST",
                payload={"namespace": "repo_alpha", "query": "schema_v1.sql 可以改吗？"},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertIn("schema_v1.sql", rec_res["recall"]["rendered_context"])

            code, items_res = _http_json(
                f"{base}/v1/memory/items",
                method="POST",
                payload={"namespace": "repo_alpha", "metadata_filter": {"env": "prod"}},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(items_res["items"]), 1)

            # 6) Notes list / write / read
            code, note_w = _http_json(
                f"{base}/v1/memory/notes",
                method="POST",
                payload={"namespace": "repo_alpha", "action": "write", "track": "architecture", "content": "# Custom Arch\n- Zero deps\n"},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertEqual(note_w["saved"], "architecture.md")

            code, note_r = _http_json(
                f"{base}/v1/memory/notes",
                method="POST",
                payload={"namespace": "repo_alpha", "action": "read", "track": "architecture"},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertIn("Zero deps", note_r["note"]["content"])

            # 7) Export & Import into second namespace
            code, exp_res = _http_json(
                f"{base}/v1/memory/export",
                method="POST",
                payload={"namespace": "repo_alpha"},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertIn("schema_v1.sql", exp_res["jsonl"])

            code, imp_res = _http_json(
                f"{base}/v1/memory/import",
                method="POST",
                payload={"namespace": "repo_clone", "profile": "coding", "jsonl": exp_res["jsonl"]},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertGreaterEqual(imp_res["episodes_imported"], 1)

            # 8) Chat endpoint (offline fallback works without API key)
            code, chat_res = _http_json(
                f"{base}/v1/memory/chat",
                method="POST",
                payload={"namespace": "repo_alpha", "message": "你好，回顾一下我们的工程约束"},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertTrue(chat_res["assistant"]["content"])

            # 9) Providers update redacts secret API keys!
            code, prov_res = _http_json(
                f"{base}/v1/providers",
                method="POST",
                payload={
                    "llm": {"mode": "offline", "api_key": "sk-super-secret-llm-1234"},
                    "embedding": {"enabled": False, "api_key": "sk-super-secret-emb-5678"},
                },
                token=secret,
            )
            self.assertEqual(code, 200)
            dumped = json.dumps(prov_res)
            self.assertNotIn("sk-super-secret-llm-1234", dumped)
            self.assertNotIn("sk-super-secret-emb-5678", dumped)
            self.assertTrue(prov_res["llm"]["config"]["has_api_key"])
            self.assertTrue(prov_res["embedding"]["config"]["has_api_key"])

            # 10) Forget & Delete namespace
            code, fgt_res = _http_json(
                f"{base}/v1/memory/forget",
                method="POST",
                payload={"namespace": "repo_alpha", "chunk_id": cid},
                token=secret,
            )
            self.assertEqual(code, 200)
            self.assertEqual(fgt_res["deleted_episode"], cid)

            code, del_res = _http_json(f"{base}/v1/namespaces/repo_clone", method="DELETE", token=secret)
            self.assertEqual(code, 200)
            self.assertTrue(del_res["deleted"])
        finally:
            server.shutdown()
            server.server_close()
            hub.close()

    def test_optional_studio_mount_serves_html(self) -> None:
        server, hub = create_http_server(
            self.tmp / "studio",
            host="127.0.0.1",
            port=0,
            enable_studio=True,
        )
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with urlopen(f"{base}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                ctype = resp.headers.get("Content-Type", "")
                html = resp.read().decode("utf-8")
                self.assertIn("text/html", ctype)
                self.assertIn("agent-memory-core · 通用记忆组件调试台", html)
        finally:
            server.shutdown()
            server.server_close()
            hub.close()


if __name__ == "__main__":
    unittest.main()
