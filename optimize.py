#!/usr/bin/env python3
"""
optimize.py — Drop-in token optimizer for YOUR prompts.

Paste any prompt you currently use, and it shows you:
  1. The compact language equivalent
  2. How many tokens it saves
  3. Send it to the LLM with the optimized version

Works with your Google API key.

Usage:
    python3 optimize.py
    python3 optimize.py --key YOUR_KEY --model gemini-3.5-flash-lite
    python3 optimize.py --prompt-file my_prompts.txt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from parser import CompactParser
from transpiler import Transpiler
from state import StateStore, Deployment


# ─── Prompt-to-Compact Converter ─────────────────────────────────

# Map natural language patterns to compact operations
# The converter detects what your prompt is asking for
# and translates it to the equivalent compact spec

PATTERN_MAP = [
    # (keywords_to_match, compact_spec_template)
    ({"sentiment", "positive", "negative", "opinion", "feelings"},
     "@analyze:reviews | @sentiment:each | @format:json"),
    ({"summarize", "summary", "sum up", "tldr", "brief"},
     "@analyze:document | @summarize:bullet | @format:markdown"),
    ({"extract", "entities", "named entities", "people", "organizations", "ner"},
     "@extract:entities | @format:json"),
    ({"classify", "category", "categorize", "type of"},
     "@classify | @format:json"),
    ({"code", "review", "bug", "improve", "refactor"},
     "@code:review | @recommend:actions | @format:markdown"),
    ({"translate", "language", "spanish", "french", "german"},
     "@translate | @format:markdown"),
    ({"compare", "difference", "versus", "vs", "similarities"},
     "@compare | @format:markdown"),
    ({"recommend", "suggestion", "suggest", "advice"},
     "@recommend:actions | @format:markdown"),
]


def detect_compact_spec(prompt: str) -> str | None:
    """Detect what the prompt is asking for and return a compact spec."""
    prompt_lower = prompt.lower()
    for keywords, spec in PATTERN_MAP:
        if any(kw in prompt_lower for kw in keywords):
            return spec
    return None


def extract_data_from_prompt(prompt: str) -> str:
    """Try to extract the actual data/content from a prompt.
    Looks for content after common patterns like 'Here is', 'Here are', etc."""
    lines = prompt.strip().split('\n')
    data_lines = []
    capture = False

    start_patterns = [
        'here is', 'here are', 'the following', 'content:',
        'text:', 'input:', 'data:', 'reviews:', 'code:',
    ]

    for line in lines:
        line_lower = line.lower().strip()
        if any(line_lower.startswith(p) for p in start_patterns):
            capture = True
            # If the pattern has content after it on the same line, capture that
            for p in start_patterns:
                if line_lower.startswith(p):
                    rest = line.strip()[len(p):].strip()
                    if rest and len(rest) > 5:
                        data_lines.append(rest)
            continue
        if capture:
            data_lines.append(line)

    return '\n'.join(data_lines).strip() if data_lines else ""


def optimize_prompt(prompt: str) -> dict:
    """Analyze a prompt and return the optimized version."""
    # Estimate input tokens (rough: 1 token ≈ 4 chars)
    original_tokens = len(prompt) / 4

    # Try to detect the compact spec
    compact_spec = detect_compact_spec(prompt)

    result = {
        "original_prompt": prompt,
        "original_tokens": int(original_tokens),
        "compact_spec": compact_spec,
        "optimized_prompt": None,
        "optimized_tokens": None,
        "savings_percent": None,
        "savings_tokens": None,
    }

    if compact_spec:
        parser = CompactParser()
        transpiler = Transpiler()
        ast = parser.parse(compact_spec)
        template = transpiler.transpile(ast)

        result["optimized_prompt"] = template.system_prompt
        result["optimized_tokens"] = template.estimated_input_tokens
        result["savings_tokens"] = int(original_tokens - template.estimated_input_tokens)
        result["savings_percent"] = round(
            (original_tokens - template.estimated_input_tokens) / original_tokens * 100, 1
        )

    return result


# ─── LLM Integration ─────────────────────────────────────────────

def google_callback(api_key: str):
    """Create Google Gemini callback using direct REST API."""
    def callback(system_prompt: str, user_data: str, model: str) -> tuple[str, dict]:
        import urllib.request, json

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model or 'gemini-3.5-flash-lite'}:generateContent?key={api_key}"
        body = {
            "contents": [{"parts": [{"text": system_prompt + "\n\n" + user_data}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 2048}
        }

        req = urllib.request.Request(url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        resp = urllib.request.urlopen(req)
        data = json.loads(resp.read())

        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        input_tokens = usage.get("promptTokenCount", len(system_prompt) // 4 + len(user_data) // 4)
        output_tokens = usage.get("candidatesTokenCount", len(text) // 4)

        return text, {"input_tokens": input_tokens, "output_tokens": output_tokens}
    return callback


# ─── Interactive Mode ────────────────────────────────────────────

def interactive_mode(key: str, model: str):
    """Interactive mode: paste prompts, see optimization, run with LLM."""
    print("=" * 70)
    print("  CompactLM Optimizer — Interactive Mode")
    print("  Paste your prompts and see token savings in real-time")
    print("  Type 'quit' to exit")
    print("=" * 70)

    callback = google_callback(key)
    state = StateStore("optimizer_history.db")

    while True:
        print("\n" + "─" * 70)
        prompt = input("Paste your prompt (or 'quit'): ").strip()

        if prompt.lower() in ('quit', 'exit', 'q'):
            break
        if not prompt:
            continue

        # Optimize
        result = optimize_prompt(prompt)

        if not result["compact_spec"]:
            print("  ⚠ Couldn't auto-detect task type for this prompt.")
            print("  But here's the token count:")
            print(f"     Original: ~{result['original_tokens']} tokens")
            continue

        print(f"\n  📊 Token Analysis:")
        print(f"     Original prompt:  ~{result['original_tokens']} tokens")
        print(f"     CompactLM spec:   ~{len(result['compact_spec'])} chars ({len(result['compact_spec'])//4} tokens)")
        print(f"     Optimized prompt: ~{result['optimized_tokens']} tokens")
        print(f"     Savings:          {result['savings_percent']}% ({result['savings_tokens']} tokens)")

        print(f"\n  🔧 Compact Spec:")
        print(f"     {result['compact_spec']}")

        print(f"\n  📝 Generated Prompt:")
        for line in result["optimized_prompt"].split('\n'):
            print(f"     {line}")

        # Ask if they want to run it
        data = extract_data_from_prompt(prompt)
        if data:
            print(f"\n  📄 Detected data ({len(data)//4} tokens):")
            print(f"     {data[:100]}{'...' if len(data) > 100 else ''}")

        run = input(f"\n  Run with {model}? (y/n): ").strip().lower()
        if run == 'y':
            print("  ⏳ Running...")
            t0 = time.time()
            try:
                response, usage = callback(
                    result["optimized_prompt"],
                    data or "Process this according to the instructions.",
                    model
                )
                latency = int((time.time() - t0) * 1000)
                total_tokens = usage["input_tokens"] + usage["output_tokens"]

                print(f"\n  ✅ Response ({usage['input_tokens']} in + {usage['output_tokens']} out = {total_tokens} total, {latency}ms):")
                print(f"\n{response}\n")

                # Record in state
                from engine import ExecutionEngine
                engine = ExecutionEngine(state)
                engine.execute(
                    spec=result["compact_spec"],
                    data=data or "",
                    deployment_id="personal",
                    llm_callback=lambda *a, **kw: (response, usage),
                    model=model,
                )
                print("  📊 Recorded in optimization history.")

            except Exception as e:
                print(f"  ❌ Error: {e}")


# ─── Batch Mode ──────────────────────────────────────────────────

def batch_mode(key: str, model: str, prompt_file: str):
    """Process a file of prompts, one per line."""
    path = Path(prompt_file)
    if not path.exists():
        print(f"Error: file not found: {prompt_file}")
        sys.exit(1)

    prompts = path.read_text().strip().split('\n\n')
    callback = google_callback(key)
    state = StateStore("optimizer_history.db")

    print(f"Processing {len(prompts)} prompts from {prompt_file}...\n")

    total_original = 0
    total_optimized = 0

    for i, prompt in enumerate(prompts):
        prompt = prompt.strip()
        if not prompt:
            continue

        result = optimize_prompt(prompt)

        if result["compact_spec"]:
            total_original += result["original_tokens"]
            total_optimized += result["optimized_tokens"]

            print(f"[{i+1}] {result['savings_percent']}% savings "
                  f"({result['original_tokens']} → {result['optimized_tokens']} tokens) "
                  f"| {result['compact_spec'][:60]}")

            # Run it
            data = extract_data_from_prompt(prompt)
            try:
                response, usage = callback(
                    result["optimized_prompt"],
                    data or "Process this according to the instructions.",
                    model
                )
                engine = ExecutionEngine(state)
                engine.execute(
                    spec=result["compact_spec"],
                    data=data or "",
                    deployment_id="batch",
                    llm_callback=lambda *a, **kw: (response, usage),
                    model=model,
                )
            except Exception as e:
                print(f"    Error: {e}")

    print(f"\n{'='*60}")
    print(f"  Total original:  {total_original:,} tokens")
    print(f"  Total optimized: {total_optimized:,} tokens")
    print(f"  Saved:           {total_original - total_optimized:,} tokens ({round((total_original - total_optimized)/max(total_original,1)*100, 1)}%)")


# ─── Main ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CompactLM Optimizer — maximize token savings on YOUR prompts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--key", help="API key (Google or Anthropic)")
    parser.add_argument("--model", default="gemini-3.5-flash-lite", help="Model to use")
    parser.add_argument("--prompt-file", help="File with prompts to optimize (batch mode)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode (default)")

    args = parser.parse_args()

    # Get API key
    key = args.key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        print("Error: No API key provided.")
        print("  Either:")
        print("  1. Set GOOGLE_API_KEY environment variable")
        print("  2. Pass --key YOUR_KEY")
        sys.exit(1)

    if args.prompt_file:
        batch_mode(key, args.model, args.prompt_file)
    else:
        interactive_mode(key, args.model)


if __name__ == "__main__":
    main()
