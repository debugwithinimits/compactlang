#!/usr/bin/env python3
"""
compactlang — Compact Intermediate Language for LLM Communication
A persistent, token-efficient layer that transpiles symbolic specs into optimized LLM prompts.

Usage:
    compactlang "@analyze:reviews | @sentiment:each | @format:json" --data reviews.txt
    compactlang "@code:review | @issues:extract | @format:markdown" --data script.py --model sonnet
    compactlang --interactive
    compactlang --stats
    compactlang --history
"""

from __future__ import annotations

import argparse
import json
import sys
import os
import time
from pathlib import Path
from typing import Any

# Add parent dir for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from parser import CompactParser
from transpiler import Transpiler
from state import StateStore
from engine import ExecutionEngine


# ─── LLM Integrations ──────────────────────────────────────────

def anthropic_callback(api_key: str):
    """Create an Anthropic API callback."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        def callback(prompt: str, system_prompt: str, user_data: str,
                     model: str | None, temperature: float,
                     max_tokens: int | None) -> tuple[str, dict]:
            msg = client.messages.create(
                model=f"anthropic/{model or 'claude-sonnet-5'}",
                max_tokens=max_tokens or 1024,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_data or prompt}],
            )
            return msg.content[0].text, {
                "input_tokens": msg.usage.input_tokens,
                "output_tokens": msg.usage.output_tokens,
            }
        return callback
    except ImportError:
        print("Error: anthropic package not installed. Run: pip install anthropic")
        sys.exit(1)


def openai_callback(api_key: str):
    """Create an OpenAI API callback."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

        def callback(prompt: str, system_prompt: str, user_data: str,
                     model: str | None, temperature: float,
                     max_tokens: int | None) -> tuple[str, dict]:
            response = client.chat.completions.create(
                model=model or "gpt-4o",
                max_tokens=max_tokens or 1024,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_data or prompt},
                ],
            )
            usage = response.usage
            return response.choices[0].message.content, {
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
            }
        return callback
    except ImportError:
        print("Error: openai package not installed. Run: pip install openai")
        sys.exit(1)


# ─── CLI Commands ──────────────────────────────────────────────

def cmd_execute(args: argparse.Namespace) -> None:
    """Execute a compact language spec."""
    # Read input data
    data = ""
    if args.data:
        data_path = Path(args.data)
        if data_path.exists():
            data = data_path.read_text()
        else:
            print(f"Error: data file not found: {args.data}")
            sys.exit(1)

    # Setup state store
    db_path = args.db or "compactlang_state.db"
    state = StateStore(db_path)

    # Register deployment if not exists
    deployment_id = args.deployment or "default"
    existing = state.get_deployment(deployment_id)
    if not existing:
        from state import Deployment
        dep = Deployment(
            id=deployment_id,
            name=args.deployment or "Default",
            default_model=args.model or "sonnet",
            monthly_token_budget=args.budget or 1_000_000,
        )
        state.register_deployment(dep)

    # Setup engine
    engine = ExecutionEngine(state)

    # Setup LLM callback
    llm_callback = None
    provider = args.provider or os.environ.get("COMPACTLANG_PROVIDER", "anthropic")
    api_key = os.environ.get("COMPACTLANG_API_KEY", "")

    if args.no_llm:
        llm_callback = None
    elif provider == "anthropic":
        key = args.api_key or api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if key:
            llm_callback = anthropic_callback(key)
        else:
            print("No API key found. Set ANTHROPIC_API_KEY or use --api-key.")
            print("Running in transpile-only mode (no LLM call).\n")
    elif provider == "openai":
        key = args.api_key or api_key or os.environ.get("OPENAI_API_KEY", "")
        if key:
            llm_callback = openai_callback(key)
        else:
            print("No API key found. Set OPENAI_API_KEY or use --api-key.")
            print("Running in transpile-only mode (no LLM call).\n")

    # Execute
    result = engine.execute(
        spec=args.spec,
        data=data,
        deployment_id=deployment_id,
        llm_callback=llm_callback,
        model=args.model,
    )

    # Output
    if args.json:
        # Remove raw prompt text for cleaner JSON output
        output = {
            "success": result.get("success"),
            "task_type": result.get("task_type"),
            "result": result.get("result"),
            "tokens": result.get("tokens"),
            "compression_ratio": result.get("compression_ratio"),
            "quality_score": result.get("quality_score"),
            "model": result.get("model"),
            "used_learned_profile": result.get("used_learned_profile"),
            "latency_ms": result.get("latency_ms"),
        }
        print(json.dumps(output, indent=2))
    else:
        print(f"\n{'='*60}")
        print(f"  Task:    {result.get('task_type', 'unknown')}")
        print(f"  Model:   {result.get('model', 'default')}")
        print(f"  Tokens:  {result.get('tokens', {}).get('total', 0)} ({result.get('tokens', {}).get('input', 0)} in / {result.get('tokens', {}).get('output', 0)} out)")
        print(f"  Compress:{result.get('compression_ratio', 0)}x")
        print(f"  Quality: {result.get('quality_score', 0):.2f}")
        print(f"  Learned: {'Yes' if result.get('used_learned_profile') else 'No'}")
        print(f"{'='*60}")

        if result.get("transpiled_prompt") and not llm_callback:
            print(f"\n--- Transpiled Prompt (no LLM) ---")
            print(result["transpiled_prompt"])

        if result.get("result"):
            print(f"\n--- Result ---")
            print(result["result"])

        if result.get("error"):
            print(f"\nError: {result['error']}")

    # Show learned status
    if result.get("success") and result.get("used_learned_profile"):
        print(f"\n  This task has been learned from previous executions.")

    state.close()


def cmd_stats(args: argparse.Namespace) -> None:
    """Show deployment stats."""
    db_path = args.db or "compactlang_state.db"
    state = StateStore(db_path)
    engine = ExecutionEngine(state)

    deployment_id = args.deployment or "default"
    savings_summary = state.get_savings_summary(deployment_id)
    daily_savings = state.get_daily_savings(days=30, deployment_id=deployment_id)
    monthly_savings = state.get_monthly_savings(months=12, deployment_id=deployment_id)

    if args.json:
        stats = engine.get_stats(deployment_id)
        profiles = engine.get_learned_tasks()
        output = {
            "deployment": deployment_id,
            "usage": stats,
            "savings": savings_summary,
            "daily_savings": daily_savings,
            "monthly_savings": monthly_savings,
            "learned_tasks": [
                {
                    "task_type": p.task_type,
                    "use_count": p.use_count,
                    "avg_quality": round(p.avg_quality, 2),
                    "avg_input_tokens": p.avg_input_tokens,
                    "avg_output_tokens": p.avg_output_tokens,
                    "avg_compression_ratio": round(p.avg_compression_ratio, 2),
                    "best_model": p.best_model or "not yet determined",
                    "success_rate": f"{p.success_count}/{p.use_count}",
                }
                for p in profiles
            ],
        }
        print(json.dumps(output, indent=2))
    else:
        stats = engine.get_stats(deployment_id)
        print(f"\n{'='*60}")
        print(f"  Deployment: {deployment_id}")
        print(f"{'='*60}")
        for k, v in stats.items():
            label = k.replace("_", " ").title()
            print(f"  {label}: {v}")

        print(f"\n{'='*60}")
        print(f"  Token Savings ({deployment_id})")
        print(f"{'='*60}")
        print(f"  Today:      {savings_summary['today_saved']:,} tokens ({savings_summary['today_calls']} calls)")
        print(f"  This Month: {savings_summary['month_saved']:,} tokens ({savings_summary['month_calls']} calls)")
        print(f"  All Time:   {savings_summary['all_time_saved']:,} tokens ({savings_summary['all_time_calls']} calls, {savings_summary['avg_percent_saved']}% avg)")

        if getattr(args, "daily", False) and daily_savings:
            print(f"\n  Day-by-Day (Last 30 Days):")
            for row in daily_savings:
                print(f"    {row['day']}: {row['tokens_saved']:,} saved ({row['calls']} calls)")

        if getattr(args, "monthly", False) and monthly_savings:
            print(f"\n  Monthly Breakdown:")
            for row in monthly_savings:
                print(f"    {row['month']}: {row['tokens_saved']:,} saved ({row['calls']} calls)")

        profiles = engine.get_learned_tasks()
        if profiles:
            print(f"\n{'='*60}")
            print(f"  Learned Task Profiles ({len(profiles)} tasks)")
            print(f"{'='*60}")
            for p in profiles:
                print(f"\n  Task: {p.task_type}")
                print(f"    Uses: {p.use_count} | Success: {p.success_count}/{p.use_count}")
                print(f"    Avg quality: {p.avg_quality:.2f}")
                print(f"    Avg tokens: {p.avg_input_tokens} in / {p.avg_output_tokens} out")
                print(f"    Avg compression: {p.avg_compression_ratio}x")
                print(f"    Best model: {p.best_model or 'not yet determined'}")

    print()
    state.close()


def cmd_dashboard(args: argparse.Namespace) -> None:
    """Launch the local token-savings dashboard window."""
    from dashboard import serve_dashboard
    serve_dashboard(
        db_path=args.db,
        deployment_id=args.deployment,
        port=args.port,
        open_browser=not args.no_browser,
    )


def cmd_proxy(args: argparse.Namespace) -> None:
    """Launch the OpenAI-compatible CompactLM proxy server."""
    from proxy import serve_proxy
    serve_proxy(
        target_url=args.target,
        host=args.host,
        port=args.port,
        db_path=args.db or "compactlang_state.db",
        deployment_id=args.deployment or "proxy",
        api_key=args.api_key,
    )


def cmd_install_plugin(args: argparse.Namespace) -> None:
    """Install the CompactLM Antigravity plugin into ~/.gemini/config/plugins/compactlang."""
    import shutil
    repo_dir = Path(__file__).resolve().parent
    src = repo_dir / "integrations" / "antigravity"
    if not src.is_dir():
        print(f"Error: Antigravity plugin bundle not found at {src}")
        sys.exit(1)

    dest = Path(args.dest).expanduser() if args.dest else Path.home() / ".gemini" / "config" / "plugins" / "compactlang"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)

    # Point hooks.json and mcp_config.json at the current Python interpreter (venv-safe).
    py = sys.executable
    hooks_path = dest / "hooks.json"
    if hooks_path.exists():
        hooks_data = json.loads(hooks_path.read_text(encoding="utf-8"))
        for cfg in hooks_data.values():
            for h in cfg.get("PreInvocation", []):
                h["command"] = f'"{py}" ./hooks/pre_invocation.py'
        hooks_path.write_text(json.dumps(hooks_data, indent=2) + "\n", encoding="utf-8")

    mcp_path = dest / "mcp_config.json"
    if mcp_path.exists():
        mcp_data = json.loads(mcp_path.read_text(encoding="utf-8"))
        srv = mcp_data.get("mcpServers", {}).get("compactlang-dashboard")
        if srv is not None:
            srv["command"] = py
            srv["args"] = [str(dest / "mcp_server.py")]
        mcp_path.write_text(json.dumps(mcp_data, indent=2) + "\n", encoding="utf-8")

    print(f"Installed CompactLM Antigravity plugin to: {dest}")
    print("Refresh or restart Antigravity to load the plugin, hook, and dashboard.")


def cmd_history(args: argparse.Namespace) -> None:
    """Show optimization history."""
    db_path = args.db or "compactlang_state.db"
    state = StateStore(db_path)

    deployment_id = args.deployment or "default"
    history = state.get_optimization_history(deployment_id, limit=args.limit)

    if not history:
        print("No optimization history found.")
        state.close()
        return

    if args.json:
        output = [
            {
                "task_type": h.task_type,
                "model": h.model_used,
                "input_tokens": h.input_tokens,
                "output_tokens": h.output_tokens,
                "compression_ratio": h.compression_ratio,
                "quality_score": round(h.quality_score, 2),
                "latency_ms": h.latency_ms,
                "success": h.success,
                "created_at": h.created_at,
            }
            for h in history
        ]
        print(json.dumps(output, indent=2))
    else:
        print(f"\n{'='*80}")
        print(f"  Optimization History — {deployment_id}")
        print(f"{'='*80}")
        for h in history:
            status = "OK" if h.success else "FAIL"
            print(f"\n  [{h.task_type}]  {status}")
            print(f"    Model: {h.model_used} | Tokens: {h.input_tokens}/{h.output_tokens} | "
                  f"Compress: {h.compression_ratio}x | Quality: {h.quality_score:.2f}")
            print(f"    {h.created_at}")
            if h.error_message:
                print(f"    Error: {h.error_message}")

    print()
    state.close()


def cmd_interactive(args: argparse.Namespace) -> None:
    """Start interactive REPL mode."""
    db_path = args.db or "compactlang_state.db"
    state = StateStore(db_path)
    engine = ExecutionEngine(state)

    deployment_id = args.deployment or "default"

    # Setup LLM
    llm_callback = None
    provider = os.environ.get("COMPACTLANG_PROVIDER", "anthropic")
    api_key = os.environ.get("COMPACTLANG_API_KEY", "")
    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", api_key)
        if key:
            llm_callback = anthropic_callback(key)
    elif provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", api_key)
        if key:
            llm_callback = openai_callback(key)

    print(f"\n{'='*60}")
    print(f"  Compact Language — Interactive Mode")
    print(f"  Type compact specs, enter data when prompted.")
    print(f"  Commands: :stats, :history, :profiles, :quit")
    print(f"{'='*60}\n")

    if not llm_callback:
        print("  No API key found. Running in transpile-only mode.")
        print("  Set ANTHROPIC_API_KEY for real LLM execution.\n")

    while True:
        try:
            spec = input("compactlang> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not spec:
            continue

        if spec.startswith(":"):
            cmd = spec.lower()
            if cmd in (":quit", ":exit", ":q"):
                break
            elif cmd == ":stats":
                stats = engine.get_stats(deployment_id)
                for k, v in stats.items():
                    print(f"  {k}: {v}")
                continue
            elif cmd == ":history":
                history = state.get_optimization_history(deployment_id, limit=10)
                for h in history:
                    print(f"  [{h.task_type}] tokens={h.input_tokens}/{h.output_tokens} "
                          f"quality={h.quality_score:.2f}")
                continue
            elif cmd == ":profiles":
                profiles = engine.get_learned_tasks()
                for p in profiles:
                    print(f"  {p.task_type}: {p.use_count} uses, "
                          f"avg quality {p.avg_quality:.2f}")
                continue
            else:
                print(f"  Unknown command: {cmd}")
                continue

        # Check if spec has data inline or needs file
        data = ""
        if args.data:
            data = Path(args.data).read_text() if Path(args.data).exists() else ""
        else:
            data_input = input("  data> ").strip()
            if data_input:
                data_file = Path(data_input)
                if data_file.exists():
                    data = data_file.read_text()
                else:
                    data = data_input

        result = engine.execute(
            spec=spec,
            data=data,
            deployment_id=deployment_id,
            llm_callback=llm_callback,
        )

        if result.get("success"):
            print(f"\n  Result: {result.get('result', '')[:300]}")
            print(f"  Tokens: {result.get('tokens', {}).get('total', 0)} | "
                  f"Compress: {result.get('compression_ratio', 0)}x | "
                  f"Quality: {result.get('quality_score', 0):.2f}")
        else:
            print(f"  Error: {result.get('error', 'Unknown error')}")
        print()

    state.close()
    print("\n  Bye!")


def cmd_transpile(args: argparse.Namespace) -> None:
    """Transpile a spec to an optimized prompt (no LLM)."""
    parser = CompactParser()
    transpiler = Transpiler()

    ast = parser.parse(args.spec)
    template = transpiler.transpile(ast)

    print(f"\n{'='*60}")
    print(f"  Compact Spec:")
    print(f"{'='*60}")
    print(f"  {args.spec.strip()}")

    print(f"\n{'='*60}")
    print(f"  Transpiled System Prompt ({template.estimated_input_tokens} est. tokens):")
    print(f"{'='*60}")
    print(template.system_prompt)

    print(f"\n{'='*60}")
    print(f"  Output Schema:")
    print(f"{'='*60}")
    print(template.output_schema or "(none)")

    print(f"\n{'='*60}")
    print(f"  Metadata:")
    print(f"{'='*60}")
    for k, v in template.metadata.items():
        print(f"  {k}: {v}")


# ─── Main ──────────────────────────────────────────────────────

def main():
    cli = argparse.ArgumentParser(
        prog="compactlang",
        description="Compact Intermediate Language — token-efficient LLM communication with persistent learning.",
    )
    cli.add_argument("--version", action="version", version="compactlang 0.1.0")
    cli.add_argument("--db", help="Path to state database (default: compactlang_state.db)")
    cli.add_argument("--deployment", "-d", help="Deployment ID (default: default)")
    cli.add_argument("--provider", "-p", choices=["anthropic", "openai"],
                     help="LLM provider (default: anthropic)")
    cli.add_argument("--api-key", "-k", help="API key (or set env var)")
    cli.add_argument("--model", "-m", help="Model name (default: sonnet)")
    cli.add_argument("--budget", type=int, help="Monthly token budget")
    cli.add_argument("--json", action="store_true", help="Output as JSON")

    subparsers = cli.add_subparsers(dest="command", help="Available commands")

    # execute
    exec_parser = subparsers.add_parser("exec", help="Execute a compact language spec")
    exec_parser.add_argument("spec", help="Compact language spec string")
    exec_parser.add_argument("--data", help="Path to input data file")
    exec_parser.add_argument("--no-llm", action="store_true", help="Transpile only, no LLM call")
    exec_parser.set_defaults(func=cmd_execute)

    # stats
    stats_parser = subparsers.add_parser("stats", help="Show deployment stats")
    stats_parser.add_argument("--daily", action="store_true", help="Show day-by-day savings")
    stats_parser.add_argument("--monthly", action="store_true", help="Show monthly savings")
    stats_parser.set_defaults(func=cmd_stats)

    # dashboard
    dash_parser = subparsers.add_parser("dashboard", help="Open local token-savings dashboard window")
    dash_parser.add_argument("--port", type=int, default=8765, help="Port to serve dashboard on (default: 8765)")
    dash_parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    dash_parser.set_defaults(func=cmd_dashboard)

    # proxy
    proxy_parser = subparsers.add_parser("proxy", help="Run OpenAI-compatible optimizing proxy")
    proxy_parser.add_argument("--target", default="https://api.openai.com/v1", help="Upstream OpenAI-compatible base URL")
    proxy_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    proxy_parser.add_argument("--port", type=int, default=4000, help="Listen port (default: 4000)")
    proxy_parser.set_defaults(func=cmd_proxy)

    # install-plugin
    inst_parser = subparsers.add_parser("install-plugin", help="Install Antigravity plugin into ~/.gemini/config/plugins/compactlang")
    inst_parser.add_argument("--dest", default="", help="Optional custom plugin destination directory")
    inst_parser.set_defaults(func=cmd_install_plugin)

    # history
    hist_parser = subparsers.add_parser("history", help="Show optimization history")
    hist_parser.add_argument("--limit", type=int, default=20, help="Max records to show")
    hist_parser.set_defaults(func=cmd_history)

    # interactive
    inter_parser = subparsers.add_parser("interactive", aliases=["i"],
                                          help="Interactive REPL mode")
    inter_parser.add_argument("--data", help="Default data file")
    inter_parser.set_defaults(func=cmd_interactive)

    # transpile
    transpile_parser = subparsers.add_parser("transpile", help="Transpile spec to prompt (no LLM)")
    transpile_parser.add_argument("spec", help="Compact language spec string")
    transpile_parser.set_defaults(func=cmd_transpile)

    # Default: if no command, show help
    if len(sys.argv) == 1:
        cli.print_help()
        sys.exit(0)

    args = cli.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        cli.print_help()


if __name__ == "__main__":
    main()
