"""
quickstart.py — Get started in 30 seconds.

    python3 quickstart.py                    # Interactive mode
    python3 quickstart.py --demo             # Run demo with mock responses
    python3 quickstart.py --benchmark        # Run real benchmark (needs API key)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def run_demo():
    """Run demo with mock responses — no API key needed."""
    from engine import ExecutionEngine
    from state import StateStore

    print("=" * 60)
    print("  CompactLM — Demo Mode (no API key needed)")
    print("=" * 60)

    engine = ExecutionEngine(StateStore(":memory:"))

    specs = [
        ("Sentiment Analysis", "@analyze:reviews | @sentiment:each | @themes:top(3) | @format:json",
         "Amazing product! Best purchase. Terrible quality. Broke after one week. It's okay, nothing special."),
        ("Code Review", "@code:review | @issues:extract | @recommend:actions | @format:markdown",
         "def calc(a, b):\n    if a == True:\n        return a + b\n    return 0"),
        ("Entity Extraction", "@extract:entities | @classify | @format:json",
         "Tim Cook announced at Apple HQ in Cupertino that the $2.5B partnership with Microsoft will run through 2026."),
    ]

    for name, spec, data in specs:
        print(f"\n  [{name}]")
        print(f"  Spec: {spec}")
        result = engine.execute(spec=spec, data=data)
        if result.get("success"):
            print(f"  Tokens: ~{result['estimated_input_tokens']} input")
            print(f"  Task: {result['task_type']}")
            print(f"  Prompt: {result['transpiled_prompt'][:80]}...")
            print(f"  Quality: {result['metadata'].get('quality_score', 'N/A')}")
        else:
            print(f"  Error: {result.get('error', result.get('note', 'unknown'))}")

    print(f"\n{'='*60}")
    print("  Try it with your own prompts:")
    print("  python3 quickstart.py")
    print(f"{'='*60}")


def run_benchmark(key: str, provider: str, model: str):
    """Run real benchmark against a live LLM."""
    from benchmark import BenchmarkRunner, BENCHMARK_TASKS

    if provider == "google":
        from benchmark import google_callback
        callback = google_callback(key)
    elif provider == "anthropic":
        from benchmark import anthropic_callback
        callback = anthropic_callback(key)
    else:
        print(f"Unknown provider: {provider}")
        sys.exit(1)

    runner = BenchmarkRunner(callback, model)
    summary = runner.run(BENCHMARK_TASKS)

    print(f"\n  Results saved. Provider: {provider} | Model: {model}")


def interactive_mode():
    """Interactive prompt optimizer."""
    from optimize import interactive_mode
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        key = input("Paste your API key: ").strip()
    if not key:
        print("No API key provided. Run with --demo instead.")
        sys.exit(1)

    model = "gemini-3.5-flash-lite"
    interactive_mode(key, model)


def main():
    parser = argparse.ArgumentParser(
        description="CompactLM — token-efficient LLM communication",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--demo", action="store_true", help="Run demo (no API key needed)")
    parser.add_argument("--benchmark", action="store_true", help="Run real benchmark")
    parser.add_argument("--provider", choices=["google", "anthropic"], default="google")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--key", help="API key (or set env var)")
    args = parser.parse_args()

    if args.benchmark:
        key = args.key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            print("Error: No API key. Set GOOGLE_API_KEY or use --key")
            sys.exit(1)
        run_benchmark(key, args.provider, args.model)
    elif args.demo:
        run_demo()
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
