"""Universal CLI for agent-memory-core.

Subcommands:
    serve-api    -- Run headless HTTP /v1 REST API server (pass --with-studio to enable visual debugger)
    studio       -- Shortcut to run HTTP /v1 API with optional visual debugger UI mounted at /
    mcp          -- Run standard multi-namespace MCP server over stdio
    sleep-worker -- Run offline consolidation across all namespaces (or one --namespace)
    namespaces   -- List namespaces
    status       -- Inspect namespace & provider health
    observe      -- Record a lossless message
    recall       -- Dry-run dual-channel recall + 5-check gate
    consolidate  -- Run sleep consolidation on one namespace
    export       -- Export portable JSONL dump (zero secret leakage)
    import       -- Import JSONL dump into a namespace
    mcp-config   -- Print ready-to-paste MCP config (standard / opencode / launchd)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .component import MemoryHub, serialize_recall
from .http_api import create_http_server
from .mcp_server import serve_stdio


def _default_data_dir() -> str:
    return os.environ.get("MEMORY_DATA_DIR") or str(Path(__file__).resolve().parents[2] / "memory_data")


def _src_dir() -> str:
    return str(Path(__file__).resolve().parents[1])


def render_mcp_config(data_dir: Path, client: str, profile: str = "general") -> str:
    py = sys.executable
    src = _src_dir()
    ddir = str(data_dir.resolve())

    if client == "opencode":
        return json.dumps({
            "mcp": {
                "agent-memory": {
                    "type": "local",
                    "command": [py, "-m", "agent_memory.mcp_server", "--data-dir", ddir, "--profile", profile],
                    "environment": {"PYTHONPATH": src},
                    "enabled": True,
                }
            }
        }, ensure_ascii=False, indent=2)

    if client == "launchd":
        return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>local.agent-memory-core.sleep-worker</string>
  <key>ProgramArguments</key>
  <array>
    <string>{py}</string>
    <string>-m</string>
    <string>agent_memory.cli</string>
    <string>--data-dir</string>
    <string>{ddir}</string>
    <string>sleep-worker</string>
    <string>--once</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PYTHONPATH</key>
    <string>{src}</string>
  </dict>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>3</integer>
    <key>Minute</key>
    <integer>15</integer>
  </dict>
  <key>StandardOutPath</key>
  <string>{Path.home()}/Library/Logs/agent_memory_sleep.log</string>
  <key>StandardErrorPath</key>
  <string>{Path.home()}/Library/Logs/agent_memory_sleep.log</string>
</dict>
</plist>"""

    return json.dumps({
        "mcpServers": {
            "agent-memory": {
                "command": py,
                "args": ["-m", "agent_memory.mcp_server", "--data-dir", ddir, "--profile", profile],
                "env": {"PYTHONPATH": src},
            }
        }
    }, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="agent-memory-core Universal CLI")
    parser.add_argument("--data-dir", default=_default_data_dir(), help="Root data directory for all namespaces")
    parser.add_argument("--namespace", "-n", default="default", help="Target namespace")
    parser.add_argument("--profile", "-p", default=None, choices=("general", "companion", "coding"), help="Profile preset")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_api = sub.add_parser("serve-api", help="Run headless HTTP /v1 REST API")
    p_api.add_argument("--host", default="127.0.0.1")
    p_api.add_argument("--port", type=int, default=8790)
    p_api.add_argument("--api-key", default=os.environ.get("MEMORY_API_KEY", ""))
    p_api.add_argument("--with-studio", action="store_true")

    p_st = sub.add_parser("studio", help="Run HTTP /v1 API with optional visual debugger UI")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8790)

    sub.add_parser("mcp", help="Run MCP stdio server")

    p_sw = sub.add_parser("sleep-worker", help="Run offline consolidation across namespaces")
    p_sw.add_argument("--once", action="store_true")
    p_sw.add_argument("--interval", type=float, default=60.0)
    p_sw.add_argument("--all", action="store_true", help="Consolidate every namespace in data-dir")

    sub.add_parser("namespaces", help="List namespaces")
    sub.add_parser("status", help="Show namespace & provider status")

    p_obs = sub.add_parser("observe", help="Observe a lossless turn")
    p_obs.add_argument("text")
    p_obs.add_argument("--role", choices=("user", "assistant"), default="user")
    p_obs.add_argument("--session-id", default="cli")

    p_rec = sub.add_parser("recall", help="Recall gated memories")
    p_rec.add_argument("query")
    p_rec.add_argument("--json", action="store_true", dest="as_json")

    sub.add_parser("consolidate", help="Consolidate target namespace")

    p_exp = sub.add_parser("export", help="Export namespace to portable JSONL")
    p_exp.add_argument("output", nargs="?", default="")

    p_imp = sub.add_parser("import", help="Import portable JSONL into namespace")
    p_imp.add_argument("input")

    p_cfg = sub.add_parser("mcp-config", help="Print MCP / launchd config")
    p_cfg.add_argument("--client", choices=("standard", "opencode", "launchd"), default="standard")

    args = parser.parse_args()
    ddir = Path(args.data_dir)

    if args.cmd == "mcp-config":
        print(render_mcp_config(ddir, args.client, profile=args.profile or "general"))
        return

    if args.cmd == "mcp":
        serve_stdio(ddir, default_profile=args.profile or "general")
        return

    if args.cmd in ("serve-api", "studio"):
        enable_studio = True if args.cmd == "studio" else bool(args.with_studio)
        api_key = getattr(args, "api_key", "")
        server, hub = create_http_server(
            ddir,
            host=args.host,
            port=args.port,
            default_profile=args.profile or "general",
            api_key=api_key,
            enable_studio=enable_studio,
        )
        print(f"agent-memory-core running at http://{args.host}:{args.port}/ (studio={'on' if enable_studio else 'off'})")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            hub.close()
        return

    hub = MemoryHub(ddir, default_profile=args.profile or "general")
    try:
        if args.cmd == "namespaces":
            print(json.dumps(hub.list_namespaces(), ensure_ascii=False, indent=2))
        elif args.cmd == "sleep-worker":
            while True:
                targets = [n["namespace"] for n in hub.list_namespaces()] if args.all else [args.namespace]
                out = {ns: hub.space(ns).consolidate() for ns in targets}
                print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
                if args.once:
                    break
                time.sleep(max(1.0, args.interval))
        else:
            sp = hub.space(args.namespace, profile=args.profile)
            if args.cmd == "status":
                print(json.dumps({"space": sp.status(), "providers": hub.providers_status()}, ensure_ascii=False, indent=2))
            elif args.cmd == "observe":
                ep = sp.observe(args.text, role=args.role, session_id=args.session_id)
                print(json.dumps({"chunk_id": ep.chunk_id, "role": ep.role, "affect_tone": ep.affect_tone} if ep else {}, ensure_ascii=False, indent=2))
            elif args.cmd == "recall":
                pkt = sp.recall(args.query)
                if args.as_json:
                    print(json.dumps(serialize_recall(pkt), ensure_ascii=False, indent=2))
                else:
                    print(pkt.rendered_context)
            elif args.cmd == "consolidate":
                print(json.dumps(sp.consolidate(), ensure_ascii=False, indent=2))
            elif args.cmd == "export":
                data = sp.export_jsonl()
                if args.output:
                    p = Path(args.output)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(data, encoding="utf-8")
                    print(f"Exported {len(data.splitlines())} records to {p.resolve()}")
                else:
                    print(data, end="")
            elif args.cmd == "import":
                payload = Path(args.input).read_text(encoding="utf-8")
                print(json.dumps(sp.import_jsonl(payload), ensure_ascii=False, indent=2))
    finally:
        hub.close()


if __name__ == "__main__":
    main()
