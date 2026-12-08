"""Subprocess integration tests for Universal Multi-Namespace MCP stdio server and CLI."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_memory.cli import render_mcp_config

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PKG_ROOT / "src"


class TestMCPAndCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="agent_mem_mcp_"))
        self.env = os.environ.copy()
        self.env["PYTHONPATH"] = str(SRC_DIR)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _rpc(self, proc: subprocess.Popen[str], payload: dict) -> dict:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        self.assertTrue(line, "MCP server returned EOF unexpectedly")
        return json.loads(line)

    def test_mcp_stdio_multi_namespace_and_resources(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-m", "agent_memory.mcp_server", "--data-dir", str(self.tmp / "mcp_data")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=self.env,
        )
        try:
            # 1) Initialize + notification + ping
            init_resp = self._rpc(proc, {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            })
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "agent-memory-core")

            assert proc.stdin is not None
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            proc.stdin.flush()

            ping_resp = self._rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "ping"})
            self.assertEqual(ping_resp["result"], {})

            # 2) tools/list exposes all 8 universal tools
            tools_resp = self._rpc(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
            tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
            self.assertEqual(
                tool_names,
                {
                    "memory_recall", "memory_observe", "memory_consolidate", "memory_forget",
                    "memory_list", "memory_note", "memory_namespaces", "memory_status",
                },
            )

            # 3) Observe & consolidate in two isolated namespaces with different profiles
            obs_def = self._rpc(proc, {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_observe",
                    "arguments": {"namespace": "default", "profile": "general", "text": "我喜欢喝冷萃咖啡。"},
                },
            })
            self.assertFalse(obs_def["result"]["isError"])

            obs_proj = self._rpc(proc, {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "memory_observe",
                    "arguments": {
                        "namespace": "proj_x",
                        "profile": "coding",
                        "text": "这个代码库使用 pytest 跑单测，禁止修改 legacy_db 目录。",
                    },
                },
            })
            proj_data = json.loads(obs_proj["result"]["content"][0]["text"])
            self.assertTrue(proj_data["stored"])
            proj_cid = proj_data["chunk_id"]

            self._rpc(proc, {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "memory_consolidate", "arguments": {"namespace": "default"}},
            })
            self._rpc(proc, {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "memory_consolidate", "arguments": {"namespace": "proj_x"}},
            })

            # 4) Verify isolation via memory_recall
            rec_proj = self._rpc(proc, {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {"namespace": "proj_x", "query": "修改 legacy_db 和咖啡有什么要注意的？"},
                },
            })
            rec_proj_json = json.loads(rec_proj["result"]["content"][0]["text"])
            self.assertIn("legacy_db", rec_proj_json["rendered_context"])
            self.assertNotIn("冷萃咖啡", rec_proj_json["rendered_context"])

            # 5) Dynamic resources/list & resources/read for proj_x/architecture.md
            res_list = self._rpc(proc, {"jsonrpc": "2.0", "id": 9, "method": "resources/list"})
            uris = {r["uri"] for r in res_list["result"]["resources"]}
            self.assertIn("memory://default/facts.md", uris)
            self.assertIn("memory://proj_x/architecture.md", uris)
            self.assertIn("memory://proj_x/constraints.md", uris)

            res_read = self._rpc(proc, {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "resources/read",
                "params": {"uri": "memory://proj_x/constraints.md"},
            })
            self.assertIn("legacy_db", res_read["result"]["contents"][0]["text"])

            # 6) memory_namespaces + memory_forget + memory_status
            ns_list = self._rpc(proc, {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "memory_namespaces", "arguments": {"action": "list"}},
            })
            ns_json = json.loads(ns_list["result"]["content"][0]["text"])
            self.assertGreaterEqual(len(ns_json["namespaces"]), 2)

            fgt = self._rpc(proc, {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "memory_forget", "arguments": {"namespace": "proj_x", "chunk_id": proj_cid}},
            })
            self.assertFalse(fgt["result"]["isError"])

            st = self._rpc(proc, {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "memory_status", "arguments": {"namespace": "default"}},
            })
            st_json = json.loads(st["result"]["content"][0]["text"])
            self.assertEqual(st_json["space"]["namespace"], "default")
        finally:
            if proc.stdin:
                proc.stdin.close()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait(timeout=5)

    def test_cli_configs_and_export_import_roundtrip(self) -> None:
        ddir = self.tmp / "cli_data"

        # render_mcp_config formats
        std_cfg = json.loads(render_mcp_config(ddir, "standard", profile="coding"))
        self.assertIn("agent-memory", std_cfg["mcpServers"])
        oc_cfg = json.loads(render_mcp_config(ddir, "opencode", profile="general"))
        self.assertEqual(oc_cfg["mcp"]["agent-memory"]["type"], "local")
        ld_cfg = render_mcp_config(ddir, "launchd")
        self.assertIn("sleep-worker", ld_cfg)

        def run_cli(*args: str) -> str:
            res = subprocess.run(
                [sys.executable, "-m", "agent_memory.cli", "--data-dir", str(ddir), *args],
                capture_output=True,
                text=True,
                env=self.env,
                check=True,
            )
            return res.stdout

        run_cli("-n", "work", "-p", "coding", "observe", "这个服务使用 SQLite WAL 模式，永远不要在事务里做网络请求。")
        sw_out = json.loads(run_cli("sleep-worker", "--once", "--all"))
        self.assertIn("work", sw_out)
        self.assertGreaterEqual(sw_out["work"]["batches_processed"], 1)

        rec_out = run_cli("-n", "work", "recall", "SQLite 事务要注意什么？")
        self.assertIn("SQLite WAL", rec_out)

        dump_path = self.tmp / "work_backup.jsonl"
        run_cli("-n", "work", "export", str(dump_path))
        self.assertTrue(dump_path.is_file())

        imp_out = json.loads(run_cli("-n", "work_restored", "-p", "coding", "import", str(dump_path)))
        self.assertGreaterEqual(imp_out["episodes_imported"], 1)


if __name__ == "__main__":
    unittest.main()
