"""Headless HTTP /v1 REST API Sidecar (plus optional visual Studio debugger mount).

Zero third-party dependencies. Runs headless by default for any language/framework (TS/JS/Go/Rust/Python).
Pass `--with-studio` to also serve the optional visual debugger UI at `/`.

Run:
    PYTHONPATH=src python3.12 -m agent_memory.http_api --data-dir ./memory_data --port 8790
    PYTHONPATH=src python3.12 -m agent_memory.http_api --data-dir ./memory_data --port 8790 --with-studio
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

from .component import MemoryHub, serialize_recall
from .temporal import ensure_tz, format_relative_time

TZ_CN = timezone(timedelta(hours=8))


def _parse_now(now_iso: Optional[str]) -> datetime:
    if now_iso:
        return ensure_tz(datetime.fromisoformat(now_iso))
    return datetime.now(TZ_CN)


def make_api_handler(
    hub: MemoryHub,
    *,
    api_key: str = "",
    enable_studio: bool = False,
):
    studio_html = Path(__file__).parent / "static" / "studio.html"
    # Ephemeral per-namespace debug chat logs kept in memory for optional Studio UI
    debug_chats: dict[str, list[dict]] = {}

    class MemoryAPIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

        def _send_json(self, data: Any, status: int = 200) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8")) if raw.strip() else {}

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "").strip()
            if auth == f"Bearer {api_key}":
                return True
            self._send_json({"ok": False, "error": "Unauthorized: invalid or missing Bearer token"}, status=401)
            return False

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                if enable_studio and studio_html.is_file():
                    body = studio_html.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._send_json({
                    "service": "agent-memory-core",
                    "version": "0.1.0",
                    "mode": "headless-api",
                    "hint": "Use /v1/memory/* endpoints or start with --with-studio for optional visual debugger UI.",
                })
                return

            if path == "/v1/health":
                self._send_json({"ok": True, "service": "agent-memory-core", "version": "0.1.0", "studio_enabled": enable_studio})
                return

            if not self._check_auth():
                return

            if path == "/v1/namespaces":
                self._send_json({"ok": True, "namespaces": hub.list_namespaces()})
                return

            if path == "/v1/providers":
                self._send_json({"ok": True, **hub.providers_status()})
                return

            self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)

        def do_DELETE(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._check_auth():
                return
            if path.startswith("/v1/namespaces/"):
                ns = unquote(path[len("/v1/namespaces/") :]).strip("/")
                deleted = hub.delete_namespace(ns)
                debug_chats.pop(ns, None)
                self._send_json({"ok": True, "deleted": deleted, "namespace": ns, "namespaces": hub.list_namespaces()})
                return
            self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._check_auth():
                return
            try:
                p = self._read_json()

                if path == "/v1/namespaces":
                    ns = str(p.get("namespace") or "default")
                    prof = p.get("profile")
                    sp = hub.space(ns, profile=prof)
                    self._send_json({"ok": True, "space": sp.status(), "namespaces": hub.list_namespaces()})
                    return

                if path == "/v1/providers":
                    st = hub.update_providers(llm_payload=p.get("llm"), embedding_payload=p.get("embedding"))
                    self._send_json({"ok": True, **st})
                    return

                if path == "/v1/providers/test":
                    target = str(p.get("target") or "both")
                    out: dict[str, Any] = {"ok": True}
                    if target in ("llm", "both"):
                        out["llm"] = hub.llm_client.test_connection()
                    if target in ("embedding", "both"):
                        out["embedding"] = hub.embedding_client.test_connection()
                    self._send_json(out)
                    return

                ns = str(p.get("namespace") or "default")
                prof = p.get("profile")
                sp = hub.space(ns, profile=prof)

                if path == "/v1/memory/observe":
                    ep = sp.observe(
                        str(p.get("text") or ""),
                        role=str(p.get("role") or "user"),
                        session_id=str(p.get("session_id") or "api_default"),
                        now=_parse_now(p.get("now_iso")),
                        metadata=p.get("metadata") if isinstance(p.get("metadata"), dict) else None,
                        privacy_mode=bool(p.get("privacy_mode", False)),
                    )
                    if ep is None:
                        self._send_json({"ok": True, "stored": False, "ephemeral": True, "namespace": sp.namespace})
                    else:
                        self._send_json({
                            "ok": True,
                            "stored": True,
                            "namespace": sp.namespace,
                            "chunk_id": ep.chunk_id,
                            "role": ep.role,
                            "affect_tone": ep.affect_tone,
                            "started_at": ep.started_at.isoformat(),
                            "metadata": ep.metadata,
                        })
                    return

                if path == "/v1/memory/recall":
                    q = str(p.get("query") or "").strip()
                    if not q:
                        raise ValueError("query is required")
                    pkt = sp.recall(
                        q,
                        now=_parse_now(p.get("now_iso")),
                        top_k=int(p["top_k"]) if p.get("top_k") else None,
                        metadata_filter=p.get("metadata_filter") if isinstance(p.get("metadata_filter"), dict) else None,
                    )
                    self._send_json({"ok": True, "recall": serialize_recall(pkt)})
                    return

                if path == "/v1/memory/consolidate":
                    res = sp.consolidate(now=_parse_now(p.get("now_iso")))
                    self._send_json({"ok": True, "consolidation": res, "status": sp.status()})
                    return

                if path == "/v1/memory/forget":
                    res = sp.forget(chunk_id=p.get("chunk_id"), item_id=p.get("item_id"), now=_parse_now(p.get("now_iso")))
                    self._send_json({"ok": True, **res, "status": sp.status()})
                    return

                if path == "/v1/memory/items":
                    now = _parse_now(p.get("now_iso"))
                    track = p.get("track")
                    status = p.get("status")
                    limit = int(p.get("limit") or 50)
                    items = sp.store.list_items(
                        tracks=(str(track),) if track else None,
                        statuses=(str(status),) if status else None,
                        metadata_filter=p.get("metadata_filter") if isinstance(p.get("metadata_filter"), dict) else None,
                    )[:limit]
                    self._send_json({
                        "ok": True,
                        "namespace": sp.namespace,
                        "profile": sp.profile.name,
                        "items": [
                            {
                                "item_id": it.item_id,
                                "track": it.track,
                                "category": it.category,
                                "subject": it.subject,
                                "status": it.status,
                                "content": it.content,
                                "heat_score": round(it.heat_score, 3),
                                "half_life_days": it.half_life_days,
                                "relative_time": format_relative_time(it, now),
                                "evidence_chunks": it.evidence_chunks,
                                "metadata": it.metadata,
                            }
                            for it in items
                        ],
                    })
                    return

                if path == "/v1/memory/notes":
                    action = str(p.get("action") or "list")
                    if action == "list":
                        self._send_json({"ok": True, "namespace": sp.namespace, "notes": sp.read_all_notes()})
                    elif action == "read":
                        self._send_json({"ok": True, "namespace": sp.namespace, "note": sp.read_note(str(p.get("track") or ""))})
                    elif action == "write":
                        res = sp.write_note(str(p.get("track") or ""), str(p.get("content") or ""))
                        self._send_json({"ok": True, "namespace": sp.namespace, **res})
                    else:
                        raise ValueError(f"Unknown notes action: {action}")
                    return

                if path == "/v1/memory/export":
                    self._send_json({"ok": True, "namespace": sp.namespace, "jsonl": sp.export_jsonl()})
                    return

                if path == "/v1/memory/import":
                    res = sp.import_jsonl(str(p.get("jsonl") or ""))
                    self._send_json({"ok": True, "namespace": sp.namespace, **res, "status": sp.status()})
                    return

                if path == "/v1/memory/reindex":
                    res = sp.reindex_embeddings()
                    self._send_json({"ok": True, "namespace": sp.namespace, "reindex": res})
                    return

                if path == "/v1/memory/status":
                    self._send_json({"ok": True, "status": sp.status(now=_parse_now(p.get("now_iso"))), "chat": debug_chats.get(sp.namespace, [])[-40:]})
                    return

                if path == "/v1/memory/chat":
                    msg = str(p.get("message") or "").strip()
                    if not msg:
                        raise ValueError("message is required")
                    now = _parse_now(p.get("now_iso"))
                    priv = bool(p.get("privacy_mode", False))
                    pkt = sp.recall(msg, now=now)
                    hist = debug_chats.setdefault(sp.namespace, [])
                    reply_res = hub.llm_client.reply_with_memory(msg, pkt, sp.profile, history=hist[-10:], now=now)
                    ep = sp.observe(msg, role="user", now=now, privacy_mode=priv)
                    if not priv and reply_res.get("text", "").strip():
                        sp.observe(reply_res["text"].strip(), role="assistant", now=now + timedelta(seconds=1))
                    user_rec = {"role": "user", "content": msg, "timestamp": now.isoformat(), "chunk_id": ep.chunk_id if ep else None, "ephemeral": priv}
                    bot_rec = {"role": "assistant", "content": reply_res["text"], "timestamp": now.isoformat(), "transport": reply_res.get("transport", "offline"), "ephemeral": priv}
                    if not priv:
                        hist.extend([user_rec, bot_rec])
                    self._send_json({
                        "ok": True,
                        "user": user_rec,
                        "assistant": bot_rec,
                        "recall": serialize_recall(pkt),
                        "status": sp.status(now=now),
                    })
                    return

                self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)

    return MemoryAPIHandler


def create_http_server(
    data_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8790,
    default_profile: str = "general",
    api_key: str = "",
    enable_studio: bool = False,
) -> tuple[ThreadingHTTPServer, MemoryHub]:
    hub = MemoryHub(data_dir, default_profile=default_profile)
    handler = make_api_handler(hub, api_key=api_key, enable_studio=enable_studio)
    server = ThreadingHTTPServer((host, port), handler)
    return server, hub


def main() -> None:
    parser = argparse.ArgumentParser(description="agent-memory-core Headless HTTP /v1 API Server")
    parser.add_argument("--data-dir", default=os.environ.get("MEMORY_DATA_DIR") or "./memory_data")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--profile", default="general", choices=("general", "companion", "coding"))
    parser.add_argument("--api-key", default=os.environ.get("MEMORY_API_KEY", ""), help="Optional Bearer token")
    parser.add_argument("--with-studio", action="store_true", help="Mount optional visual debugger Studio UI at /")
    args = parser.parse_args()

    server, hub = create_http_server(
        args.data_dir,
        host=args.host,
        port=args.port,
        default_profile=args.profile,
        api_key=args.api_key,
        enable_studio=args.with_studio,
    )
    print(f"agent-memory-core HTTP /v1 API running at http://{args.host}:{args.port}/")
    print(f"Data directory : {hub.root_dir}")
    print(f"Default profile: {args.profile} | Studio UI: {'enabled' if args.with_studio else 'disabled (headless)'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
        hub.close()


if __name__ == "__main__":
    main()
