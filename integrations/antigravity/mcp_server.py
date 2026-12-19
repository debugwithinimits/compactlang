#!/usr/bin/env python3
"""CompactLM MCP App server for Antigravity (inline & side-pane savings dashboard)."""

from __future__ import annotations

import os
import sys

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer
from mcp.types import CallToolResult, TextContent

# Support both pip-installed compactlang and a local repo via COMPACTLANG_REPO or parent walk.
repo_override = os.environ.get("COMPACTLANG_REPO")
if repo_override and repo_override not in sys.path:
    sys.path.insert(0, repo_override)
else:
    cur = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        if os.path.isfile(os.path.join(cur, "dashboard.py")):
            if cur not in sys.path:
                sys.path.insert(0, cur)
            break
        cur = os.path.dirname(cur)

from dashboard import build_stats_payload

APP_URI = "ui://compactlang/dashboard.html"
HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_app.html")

PANE_META = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "CompactLM Savings"},
            {"type": "global", "title": "CompactLM Savings"},
        ]
    },
}
APP_ONLY_META = {"ui": {"visibility": ["app"]}}

mcp = MCPServer("compactlang-dashboard")


def _db_path() -> str:
    data_dir = os.environ.get("PLUGIN_DATA") or os.path.expanduser("~/.gemini/config/plugins/compactlang")
    os.makedirs(data_dir, exist_ok=True)
    return os.path.join(data_dir, "compactlang_agy.db")


def _load_payload() -> dict:
    return build_stats_payload(_db_path(), deployment_id="antigravity")


@mcp.resource(
    APP_URI,
    name="CompactLM Savings Dashboard",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def dashboard_html() -> str:
    with open(HTML_PATH, "r", encoding="utf-8") as f:
        return f.read()


@mcp.tool(
    name="show_savings_dashboard",
    title="Show CompactLM Token Savings Dashboard",
    meta=PANE_META,
)
def show_savings_dashboard() -> CallToolResult:
    """Display the CompactLM daily and monthly token-savings dashboard."""
    payload = _load_payload()
    s = payload["summary"]
    text = (
        f"CompactLM Savings — Today: {s['today_saved']} tokens ({s['today_calls']} calls) | "
        f"This Month: {s['month_saved']} tokens ({s['month_calls']} calls) | "
        f"All Time: {s['all_time_saved']} tokens ({s['all_time_calls']} calls)"
    )
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent=payload,
    )


@mcp.tool(
    name="get_compactlang_savings",
    title="Refresh CompactLM Savings",
    meta=APP_ONLY_META,
)
def get_compactlang_savings() -> CallToolResult:
    """App-only refresh endpoint for the CompactLM dashboard."""
    payload = _load_payload()
    return CallToolResult(
        content=[TextContent(type="text", text="ok")],
        structuredContent=payload,
    )


if __name__ == "__main__":
    mcp.run()
