"""OpenAI-compatible local proxy for CompactLM.

Point any OpenAI-compatible client (OpenAI SDK, Gemini OpenAI endpoint,
Ollama, LM Studio, Cursor, etc.) at http://127.0.0.1:4000/v1 to
automatically optimize prompts, trim conversation history, and log
daily/monthly token savings.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from compressor import trim_conversation
from plugin import PromptOptimizer


def optimize_chat_payload(
    body: dict[str, Any],
    optimizer: PromptOptimizer,
    max_messages: int = 20,
    max_tokens: int = 8000,
) -> tuple[dict[str, Any], int]:
    """Optimize system and user messages in an OpenAI chat-completions payload."""
    messages = list(body.get("messages") or [])
    if not messages:
        return body, 0

    messages = trim_conversation(messages, max_messages=max_messages, max_tokens=max_tokens)
    tokens_saved = 0

    # Optimize system prompt if present
    sys_idx = next((i for i, m in enumerate(messages) if m.get("role") == "system"), None)
    last_user_idx = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"),
        None,
    )

    user_text = ""
    if last_user_idx is not None and isinstance(messages[last_user_idx].get("content"), str):
        user_text = messages[last_user_idx]["content"]

    if sys_idx is not None and isinstance(messages[sys_idx].get("content"), str):
        res = optimizer.optimize_system_prompt(messages[sys_idx]["content"], user_text)
        if res.get("was_optimized"):
            messages[sys_idx] = {**messages[sys_idx], "content": res["optimized_prompt"]}
            tokens_saved += max(0, int(res.get("savings", {}).get("tokens_saved", 0)))
    elif last_user_idx is not None and user_text:
        res = optimizer.optimize_user_message(user_text, always_optimize=True)
        if res.get("was_optimized"):
            messages[last_user_idx] = {**messages[last_user_idx], "content": res["optimized_message"]}
            tokens_saved += max(0, int(res.get("savings", {}).get("tokens_saved", 0)))

    updated = {**body, "messages": messages}
    return updated, tokens_saved


def serve_proxy(
    target_url: str = "https://api.openai.com/v1",
    host: str = "127.0.0.1",
    port: int = 4000,
    db_path: str = "compactlang_state.db",
    deployment_id: str = "proxy",
    api_key: str | None = None,
) -> None:
    """Start the OpenAI-compatible CompactLM proxy server."""
    target_base = target_url.rstrip("/")
    optimizer = PromptOptimizer(db_path=db_path, deployment_id=deployment_id, provider="proxy")

    class ProxyHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "target": target_base})
            elif self.path == "/stats":
                self._send_json(200, optimizer.get_savings_report())
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            saved = 0
            if self.path.endswith("/chat/completions"):
                body, saved = optimize_chat_payload(body, optimizer)

            upstream_path = self.path
            if upstream_path.startswith("/v1") and target_base.endswith("/v1"):
                upstream_path = upstream_path[3:]
            url = f"{target_base}{upstream_path}"

            headers = {"Content-Type": "application/json"}
            auth = self.headers.get("Authorization") or (f"Bearer {api_key}" if api_key else None)
            if auth:
                headers["Authorization"] = auth

            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    resp_bytes = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                    self.send_header("X-CompactLM-Tokens-Saved", str(saved))
                    self.end_headers()
                    self.wfile.write(resp_bytes)
            except urllib.error.HTTPError as e:
                err_bytes = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(err_bytes)
            except Exception as e:
                self._send_json(502, {"error": f"Upstream error: {e}"})

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            payload = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), ProxyHandler)
    print(f"CompactLM proxy listening on http://{host}:{port}/v1 -> {target_base} (db: {db_path})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
