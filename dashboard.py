"""CompactLM local token-savings dashboard window (zero-dependency HTTP server)."""

from __future__ import annotations

import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

from state import StateStore

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CompactLM Token Savings</title>
<style>
  :root { color-scheme: dark light; --bg: #0f1117; --card: #181b23; --border: #2a2f3d; --text: #e6e9ef; --muted: #9aa3b2; --accent: #4ade80; --accent2: #60a5fa; }
  @media (prefers-color-scheme: light) {
    :root { --bg: #f6f8fa; --card: #ffffff; --border: #d8dee4; --text: #1f2328; --muted: #59636e; --accent: #16a34a; --accent2: #2563eb; }
  }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; padding: 18px; background: var(--bg); color: var(--text); max-width: 680px; margin-inline: auto; }
  h1 { font-size: 18px; margin: 0 0 4px; display: flex; justify-content: space-between; align-items: center; }
  .sub { font-size: 12px; color: var(--muted); margin-bottom: 14px; }
  .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }
  .val { font-size: 24px; font-weight: 700; color: var(--accent); margin: 4px 0 2px; }
  .meta { font-size: 11px; color: var(--muted); }
  h2 { font-size: 13px; margin: 14px 0 8px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  .bar-row { display: grid; grid-template-columns: 88px 1fr 70px; align-items: center; gap: 8px; margin: 6px 0; font-size: 12px; }
  .bar-wrap { background: var(--border); border-radius: 4px; height: 10px; overflow: hidden; }
  .bar-fill { background: var(--accent2); height: 100%; border-radius: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
  <h1><span>CompactLM Token Savings</span><span id="pct" style="font-size:12px;color:var(--accent)"></span></h1>
  <div class="sub" id="dbinfo">Live stats (refreshes every 3s)</div>
  <div class="grid">
    <div class="card"><div class="label">Today</div><div class="val" id="t-saved">0</div><div class="meta" id="t-calls">0 calls</div></div>
    <div class="card"><div class="label">This Month</div><div class="val" id="m-saved">0</div><div class="meta" id="m-calls">0 calls</div></div>
    <div class="card"><div class="label">All Time</div><div class="val" id="a-saved">0</div><div class="meta" id="a-calls">0 calls</div></div>
  </div>
  <div class="card" style="margin-bottom:14px">
    <h2 style="margin-top:0">Day by Day (Last 30 Days)</h2>
    <div id="daily"></div>
  </div>
  <div class="card">
    <h2 style="margin-top:0">Monthly Breakdown</h2>
    <table><thead><tr><th>Month</th><th class="num">Calls</th><th class="num">Original</th><th class="num">Optimized</th><th class="num">Saved</th></tr></thead><tbody id="monthly"></tbody></table>
  </div>
<script>
const fmt = n => Number(n || 0).toLocaleString();
async function refresh() {
  const res = await fetch('/api/stats');
  const data = await res.json();
  const s = data.summary;
  document.getElementById('t-saved').textContent = fmt(s.today_saved);
  document.getElementById('t-calls').textContent = `${fmt(s.today_calls)} calls`;
  document.getElementById('m-saved').textContent = fmt(s.month_saved);
  document.getElementById('m-calls').textContent = `${fmt(s.month_calls)} calls`;
  document.getElementById('a-saved').textContent = fmt(s.all_time_saved);
  document.getElementById('a-calls').textContent = `${fmt(s.all_time_calls)} calls`;
  document.getElementById('pct').textContent = s.avg_percent_saved ? `${s.avg_percent_saved}% avg saved` : '';

  const dailyEl = document.getElementById('daily');
  const maxDay = Math.max(1, ...data.daily.map(d => d.tokens_saved));
  dailyEl.innerHTML = data.daily.length ? data.daily.map(d => `
    <div class="bar-row">
      <span>${d.day}</span>
      <div class="bar-wrap"><div class="bar-fill" style="width:${Math.round(d.tokens_saved / maxDay * 100)}%"></div></div>
      <span class="num">${fmt(d.tokens_saved)} tok</span>
    </div>`).join('') : '<div class="meta">No calls recorded yet.</div>';

  const monthlyEl = document.getElementById('monthly');
  monthlyEl.innerHTML = data.monthly.length ? data.monthly.map(m => `
    <tr><td>${m.month}</td><td class="num">${fmt(m.calls)}</td><td class="num">${fmt(m.original_tokens)}</td><td class="num">${fmt(m.optimized_tokens)}</td><td class="num" style="color:var(--accent);font-weight:600">${fmt(m.tokens_saved)}</td></tr>`).join('')
    : '<tr><td colspan="5" class="meta">No monthly data yet.</td></tr>';
}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


def build_stats_payload(db_path: str, deployment_id: str | None = None) -> dict:
    """Read summary, daily, and monthly savings from SQLite."""
    state = StateStore(db_path)
    try:
        return {
            "summary": state.get_savings_summary(deployment_id),
            "daily": state.get_daily_savings(days=30, deployment_id=deployment_id),
            "monthly": state.get_monthly_savings(months=12, deployment_id=deployment_id),
        }
    finally:
        state.close()


def serve_dashboard(
    db_path: str | None = None,
    deployment_id: str | None = None,
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Start the local token-savings dashboard server."""
    resolved_db = db_path or os.path.expanduser("~/.gemini/config/plugins/compactlang/compactlang_agy.db")
    if not os.path.exists(resolved_db) and os.path.exists("compactlang_state.db"):
        resolved_db = "compactlang_state.db"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/stats":
                body = json.dumps(build_stats_payload(resolved_db, deployment_id)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode("utf-8"))

        def log_message(self, format: str, *args) -> None:
            return

    server = HTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"CompactLM dashboard running at {url} (db: {resolved_db}) — Ctrl+C to stop")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
