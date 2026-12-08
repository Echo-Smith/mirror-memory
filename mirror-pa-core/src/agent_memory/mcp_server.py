"""Universal Multi-Namespace & Multi-Profile MCP Server (JSON-RPC 2.0 over stdio).

Zero third-party dependencies. Compatible with Antigravity, OpenCode, Claude Code, Cursor, etc.

Run:
    PYTHONPATH=src python3.12 -m agent_memory.mcp_server --data-dir ./memory_data
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from .component import MemoryHub, serialize_recall
from .temporal import ensure_tz, format_relative_time

TZ_CN = timezone(timedelta(hours=8))

SERVER_INSTRUCTIONS = """agent-memory-core Universal MCP Server (Multi-Namespace, Pluggable Profiles, Temporal-First, Five-Check Gate).

Usage guidelines:
1. Pass `namespace` (e.g., "default", "user_alice", "project_backend") and optional `profile` ("general" | "companion" | "coding") to isolate memories cleanly across users/projects.
2. Call `memory_recall` before answering when historical context, preferences, architectural decisions, or hard constraints may matter.
3. Strictly obey `rendered_context` sections:
   - `可自然提及的记忆`: use naturally; respect fuzzy dates; for `[存在矛盾·请温和核实]` items, transparently ask to clarify.
   - `静默锚定区`: NEVER explicitly mention, quote, or probe; use silently to respect guardrails/boundaries and calibrate tone.
   - `原始对话片段`: verify exact dates (`[YYYY-MM-DD]`) and assistant history (`[助手历史回复]`).
4. Call `memory_observe` to save important user or assistant turns (`privacy_mode=true` skips all disk writes).
"""

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "memory_recall",
        "description": "Recall gated memories from a namespace using hybrid FTS5 + dense float32 vectors + adaptive QE.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "namespace": {"type": "string", "default": "default"},
                "profile": {"type": "string", "enum": ["general", "companion", "coding"]},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
                "metadata_filter": {"type": "object"},
                "now_iso": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_observe",
        "description": "Record a lossless event/message into a namespace with optional metadata and privacy_mode guard.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "namespace": {"type": "string", "default": "default"},
                "profile": {"type": "string", "enum": ["general", "companion", "coding"]},
                "role": {"type": "string", "enum": ["user", "assistant"], "default": "user"},
                "session_id": {"type": "string", "default": "mcp_default"},
                "metadata": {"type": "object"},
                "privacy_mode": {"type": "boolean", "default": False},
                "now_iso": {"type": "string"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "memory_consolidate",
        "description": "Run offline sleep consolidation for a namespace (conflicts, affect arcs, sunset, adaptive decay, Markdown sync).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string", "default": "default"},
                "profile": {"type": "string", "enum": ["general", "companion", "coding"]},
                "now_iso": {"type": "string"},
            },
        },
    },
    {
        "name": "memory_forget",
        "description": "Atomically delete an episode (cascade) or memory item in a namespace with an irreversible SHA-256 tombstone.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string", "default": "default"},
                "chunk_id": {"type": "string"},
                "item_id": {"type": "string"},
            },
        },
    },
    {
        "name": "memory_list",
        "description": "List structured memory items in a namespace filtered by track, status, or metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string", "default": "default"},
                "track": {"type": "string"},
                "status": {"type": "string", "enum": ["active", "superseded", "corrected", "disputed", "archived"]},
                "metadata_filter": {"type": "object"},
                "limit": {"type": "integer", "default": 30, "minimum": 1, "maximum": 200},
            },
        },
    },
    {
        "name": "memory_note",
        "description": "Read or write one of the profile-driven human-readable Markdown notes in a namespace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string", "default": "default"},
                "profile": {"type": "string", "enum": ["general", "companion", "coding"]},
                "action": {"type": "string", "enum": ["read", "write", "list"], "default": "read"},
                "track": {"type": "string"},
                "content": {"type": "string"},
            },
        },
    },
    {
        "name": "memory_namespaces",
        "description": "List, create/switch profile of, or delete isolated memory namespaces.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "ensure", "delete"], "default": "list"},
                "namespace": {"type": "string"},
                "profile": {"type": "string", "enum": ["general", "companion", "coding"]},
            },
        },
    },
    {
        "name": "memory_status",
        "description": "Inspect namespace and provider health (counts, DB size, embedding coverage, available profiles).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string", "default": "default"},
            },
        },
    },
]


class UniversalMCPServer:
    """Multi-namespace MCP JSON-RPC 2.0 dispatcher backed by MemoryHub."""

    def __init__(self, data_dir: str | Path, *, default_profile: str = "general"):
        self.hub = MemoryHub(data_dir, default_profile=default_profile)

    def close(self) -> None:
        self.hub.close()

    @staticmethod
    def _now(now_iso: Optional[str] = None) -> datetime:
        if now_iso:
            return ensure_tz(datetime.fromisoformat(now_iso))
        return datetime.now(TZ_CN)

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "memory_namespaces":
            action = str(args.get("action") or "list")
            if action == "list":
                return {"namespaces": self.hub.list_namespaces()}
            if action == "ensure":
                sp = self.hub.space(str(args.get("namespace") or "default"), profile=args.get("profile"))
                return {"space": sp.status(), "namespaces": self.hub.list_namespaces()}
            if action == "delete":
                ns = str(args.get("namespace") or "")
                return {"deleted": self.hub.delete_namespace(ns), "namespace": ns}
            raise ValueError(f"Unknown action: {action}")

        ns = str(args.get("namespace") or "default")
        prof = args.get("profile")
        sp = self.hub.space(ns, profile=prof)

        if name == "memory_recall":
            q = str(args.get("query") or "").strip()
            if not q:
                raise ValueError("query is required")
            pkt = sp.recall(
                q,
                now=self._now(args.get("now_iso")),
                top_k=int(args["top_k"]) if args.get("top_k") else None,
                metadata_filter=args.get("metadata_filter") if isinstance(args.get("metadata_filter"), dict) else None,
            )
            return serialize_recall(pkt)

        if name == "memory_observe":
            ep = sp.observe(
                str(args.get("text") or ""),
                role=str(args.get("role") or "user"),
                session_id=str(args.get("session_id") or "mcp_default"),
                now=self._now(args.get("now_iso")),
                metadata=args.get("metadata") if isinstance(args.get("metadata"), dict) else None,
                privacy_mode=bool(args.get("privacy_mode", False)),
            )
            if ep is None:
                return {"stored": False, "ephemeral": True, "namespace": sp.namespace}
            return {
                "stored": True,
                "namespace": sp.namespace,
                "chunk_id": ep.chunk_id,
                "role": ep.role,
                "affect_tone": ep.affect_tone,
                "started_at": ep.started_at.isoformat(),
            }

        if name == "memory_consolidate":
            return sp.consolidate(now=self._now(args.get("now_iso")))

        if name == "memory_forget":
            return sp.forget(chunk_id=args.get("chunk_id"), item_id=args.get("item_id"), now=self._now())

        if name == "memory_list":
            now = self._now()
            track = args.get("track")
            status = args.get("status")
            limit = int(args.get("limit") or 30)
            items = sp.store.list_items(
                tracks=(str(track),) if track else None,
                statuses=(str(status),) if status else None,
                metadata_filter=args.get("metadata_filter") if isinstance(args.get("metadata_filter"), dict) else None,
            )[:limit]
            return {
                "namespace": sp.namespace,
                "profile": sp.profile.name,
                "count": len(items),
                "items": [
                    {
                        "item_id": it.item_id,
                        "track": it.track,
                        "category": it.category,
                        "subject": it.subject,
                        "status": it.status,
                        "content": it.content,
                        "heat_score": round(it.heat_score, 3),
                        "relative_time": format_relative_time(it, now),
                        "evidence_chunks": it.evidence_chunks,
                        "metadata": it.metadata,
                    }
                    for it in items
                ],
            }

        if name == "memory_note":
            action = str(args.get("action") or "read")
            if action == "list":
                return {"namespace": sp.namespace, "notes": sp.read_all_notes()}
            track = str(args.get("track") or "")
            if action == "write":
                return sp.write_note(track, str(args.get("content") or ""))
            return sp.read_note(track)

        if name == "memory_status":
            return {
                "space": sp.status(),
                "namespaces": self.hub.list_namespaces(),
                "providers": self.hub.providers_status(),
            }

        raise ValueError(f"Unknown tool: {name}")

    def _list_resources(self) -> list[dict]:
        out: list[dict] = []
        for ns_info in self.hub.list_namespaces():
            sp = self.hub.space(ns_info["namespace"])
            for spec in sp.profile.tracks:
                out.append({
                    "uri": f"memory://{sp.namespace}/{spec.filename}",
                    "name": f"{sp.namespace}/{spec.filename}",
                    "description": f"[{sp.namespace} · {sp.profile.name}] {spec.title}",
                    "mimeType": "text/markdown",
                })
        return out

    def _read_resource(self, uri: str) -> str:
        if not uri.startswith("memory://"):
            raise ValueError(f"Invalid URI: {uri}")
        rest = uri[len("memory://") :]
        if "/" not in rest:
            raise ValueError(f"Invalid URI format (expected memory://<namespace>/<file>): {uri}")
        ns, fname = rest.split("/", 1)
        sp = self.hub.space(ns)
        for spec in sp.profile.tracks:
            if spec.filename == fname:
                return sp.read_note(spec.key)["content"]
        raise ValueError(f"Unknown note '{fname}' in namespace '{ns}' (profile={sp.profile.name})")

    def handle_request(self, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
        req_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params") or {}
        if req_id is None:
            return None

        try:
            if method == "initialize":
                proto = str(params.get("protocolVersion") or "2024-11-05")
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": proto,
                        "capabilities": {
                            "tools": {"listChanged": False},
                            "resources": {"subscribe": False, "listChanged": False},
                        },
                        "serverInfo": {"name": "agent-memory-core", "version": "0.1.0"},
                        "instructions": SERVER_INSTRUCTIONS,
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}
            if method == "tools/call":
                try:
                    data = self.call_tool(str(params.get("name") or ""), params.get("arguments") or {})
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
                            "isError": False,
                        },
                    }
                except Exception as err:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps({"error": str(err)}, ensure_ascii=False)}],
                            "isError": True,
                        },
                    }
            if method == "resources/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": self._list_resources()}}
            if method == "resources/read":
                uri = str(params.get("uri") or "")
                try:
                    text = self._read_resource(uri)
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": text}]},
                    }
                except Exception as err:
                    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(err)}}
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": f"Internal error: {exc}"}}


def serve_stdio(data_dir: str | Path, *, default_profile: str = "general") -> None:
    server = UniversalMCPServer(data_dir, default_profile=default_profile)
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n")
                sys.stdout.flush()
                continue
            resp = server.handle_request(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        server.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="agent-memory-core Universal MCP Server (stdio)")
    parser.add_argument("--data-dir", default=os.environ.get("MEMORY_DATA_DIR") or str(Path(__file__).resolve().parents[2] / "memory_data"))
    parser.add_argument("--profile", default="general", choices=("general", "companion", "coding"))
    args = parser.parse_args()
    serve_stdio(args.data_dir, default_profile=args.profile)


if __name__ == "__main__":
    main()
