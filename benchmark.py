"""
benchmark.py — Real benchmark comparing CompactLM vs raw prompts.

Runs tasks against real LLM APIs, measures actual token counts,
and evaluates output quality.

Usage:
    export ANTHROPIC_API_KEY="sk-ant-..."
    python3 benchmark.py --provider anthropic --model claude-sonnet-5

    export GOOGLE_API_KEY="..."
    python3 benchmark.py --provider google --model gemini-2.5-pro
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
from state import StateStore


# ─── Benchmark Tasks ─────────────────────────────────────────────

BENCHMARK_TASKS = [
    {
        "id": "sentiment_1",
        "name": "Sentiment Analysis",
        "data": """
        "This product is amazing! Best purchase I've made all year. Fast shipping too."
        "Terrible quality. Broke after one week. Completely useless."
        "It's okay. Does what it says but nothing special. Average for the price."
        "Shipping was incredibly fast and the product works perfectly. Very happy!"
        "Worst customer service ever. They never responded to my emails."
        "Solid product. Well built and exactly as described. Would recommend."
        """,
        "compact_spec": "@analyze:reviews | @sentiment:each | @themes:top(3) | @format:json",
        "natural_prompt": """You are a helpful assistant that specializes in customer feedback analysis. I have a collection of customer reviews for one of our products, and I would really appreciate your help in analyzing them thoroughly.

Here are the reviews:
{data}

Could you please do the following:
1. First, go through each review and determine its overall sentiment — is it positive, negative, or neutral? I'd also like you to assign a confidence score to each sentiment classification so I know how sure you are.

2. Then, could you identify and list the top 3 most frequently mentioned themes or topics across all the reviews? This will help us understand what customers are talking about most.

3. Finally, I'd love it if you could provide a brief overall summary of customer sentiment and what the key takeaways are from these reviews.

Please format your entire response as structured JSON so I can parse it easily in our analytics pipeline. Thank you so much for your help!""",
        "ground_truth_checks": ["positive", "negative", "neutral", "positive", "negative"],
    },
    {
        "id": "summary_1",
        "name": "Document Summary",
        "data": """
        The quarterly revenue report shows total revenue of $2.4M, up 15% from last quarter.
        Product sales contributed $1.8M, services $400K, and licensing $200K.
        Customer acquisition cost decreased by 8% to $45 per customer.
        Churn rate improved from 3.2% to 2.7%.
        The engineering team grew by 12 members and shipped 3 major features.
        Support ticket resolution time improved from 4 hours to 2.5 hours.
        """,
        "compact_spec": "@analyze:document | @summarize:bullet | @score:quality | @format:markdown",
        "natural_prompt": """I have a quarterly business report and I'd really like you to help me understand the key numbers and what they mean for our business. Could you please go through this report and create a clear bullet-point summary of all the important findings?

I'd like you to highlight things like revenue numbers, growth rates, cost changes, and any notable improvements or concerns. Keep each bullet point concise but informative — I want to be able to scan it quickly.

Also, after the summary, I'd appreciate it if you could give me an overall quality score for this quarter from 1 to 10, and explain your reasoning. This will help me put the numbers in perspective.

Please format everything as clean Markdown. Here's the report:
{data}""",
        "ground_truth_checks": ["2.4M", "15%", "2.7%"],
    },
    {
        "id": "extract_1",
        "name": "Entity Extraction",
        "data": """
        On March 15th, Apple CEO Tim Cook announced a partnership with Microsoft
        at their headquarters in Cupertino, California. The deal worth $2.5B will
        run through December 2026. Sarah Johnson from Google will lead the
        technical integration team based in Seattle, Washington.
        """,
        "compact_spec": "@extract:entities | @classify | @format:json",
        "natural_prompt": """I have a news article here and I'd like you to carefully read through it and extract all the important entities mentioned. Could you please identify:

- All people mentioned (names, titles, roles)
- All organizations and companies
- All locations (cities, countries, addresses)
- All dates and time references
- Any monetary values or important numbers

After extracting the entities, I'd also like you to classify what type of news article this is — for example, is it business news, technology news, sports, politics, entertainment, or something else? Please provide your classification along with your confidence level.

Here's the article:
{data}

Please format everything as clean JSON with separate arrays for each entity type and a classification object at the end. Thanks so much!""",
        "ground_truth_checks": ["Apple", "Microsoft", "Tim Cook", "Cupertino"],
    },
    {
        "id": "classify_1",
        "name": "Text Classification",
        "data": """
        The new MacBook Pro with M4 Max chip delivers unprecedented performance
        for AI workloads, beating the previous generation by 40% in ML training
        benchmarks. The 16-inch display supports up to 1600 nits of brightness.
        """,
        "compact_spec": "@classify | @extract:data | @format:json",
        "natural_prompt": """I have a piece of text and I'd like you to help me classify it and extract some key information from it.

First, could you please classify this text into the most appropriate category? For example, it could be technology, business, sports, entertainment, science, health, politics, or something else. I'd like to know which category it belongs to and how confident you are in that classification.

Then, could you extract the key data points or structured information from the text? This might include product names, specifications, quantities, dates, or any other important facts that could be organized into a structured format.

Here's the text:
{data}

Please format your response as JSON with a classification section and an extracted data section. I really appreciate your help with this!""",
        "ground_truth_checks": ["technology", "MacBook", "M4"],
    },
    {
        "id": "code_review_1",
        "name": "Code Review",
        "data": """
def process_data(items):
    result = []
    for item in items:
        if item['active'] == True:
            result.append(item['name'])
    return result
        """,
        "compact_spec": "@code:review | @recommend:actions | @format:markdown",
        "natural_prompt": """I have a Python function here and I'd love to get your expert opinion on it. Could you please do a thorough code review?

I'd like you to:
1. Look for any bugs or potential errors in the code
2. Identify any performance issues or inefficiencies
3. Check if the code follows Python best practices and style guidelines
4. Point out anything that could be improved for readability or maintainability
5. Suggest specific improvements with code examples if applicable

Please be thorough but constructive — I want to learn from your feedback! Here's the code:
{data}

Please format your review as clean Markdown with clear sections for each type of feedback. Thank you!""",
        "ground_truth_checks": ["True", "append"],
    },
]


# ─── LLM Callbacks ───────────────────────────────────────────────

def anthropic_callback(api_key: str):
    """Create Anthropic callback."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        def callback(system_prompt: str, user_data: str, model: str) -> tuple[str, dict]:
            msg = client.messages.create(
                model=model or "claude-sonnet-5-20251001",
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": user_data}],
            )
            return (
                msg.content[0].text,
                {
                    "input_tokens": msg.usage.input_tokens,
                    "output_tokens": msg.usage.output_tokens,
                },
            )
        return callback
    except ImportError:
        print("⚠ anthropic package not installed. pip install anthropic")
        sys.exit(1)


def google_callback(api_key: str):
    """Create Google Gemini callback."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)

        def callback(system_prompt: str, user_data: str, model: str) -> tuple[str, dict]:
            effective_model = model or "gemini-2.5-pro"
            full_prompt = f"{system_prompt}\n\n{user_data}"
            result = genai.GenerativeModel(effective_model).generate_content(full_prompt)
            # Estimate tokens (Gemini free tier doesn't return usage)
            input_tokens = len(system_prompt) // 4 + len(user_data) // 4
            output_tokens = len(result.text) // 4
            return (
                result.text,
                {"input_tokens": input_tokens, "output_tokens": output_tokens},
            )
        return callback
    except ImportError:
        print("⚠ google-generativeai not installed. pip install google-generativeai")
        sys.exit(1)


def mock_callback():
    """Create a mock callback for testing without API."""
    def callback(system_prompt: str, user_data: str, model: str) -> tuple[str, dict]:
        input_tokens = len(system_prompt) // 4 + len(user_data) // 4
        output_tokens = 50
        response = '{"status": "mock response", "result": "This is a simulated response for testing."}'
        return response, {"input_tokens": input_tokens, "output_tokens": output_tokens}
    return callback


# ─── Benchmark Runner ────────────────────────────────────────────

class BenchmarkRunner:
    """Runs benchmarks comparing CompactLM vs raw prompts."""

    def __init__(self, callback, model: str):
        self.callback = callback
        self.model = model
        self.parser = CompactParser()
        self.transpiler = Transpiler()
        self.results: list[dict] = []

    def run(self, tasks: list[dict]) -> dict:
        """Run all benchmark tasks."""
        for task in tasks:
            print(f"\n{'─'*60}")
            print(f"  Task: {task['name']} ({task['id']})")
            print(f"{'─'*60}")

            # ── CompactLM approach ──
            ast = self.parser.parse(task["compact_spec"])
            template = self.transpiler.transpile(ast)
            compact_prompt = template.system_prompt

            print(f"  [CompactLM] Running with {self.model}...")
            t0 = time.time()
            compact_response, compact_usage = self.callback(
                compact_prompt, task["data"], self.model
            )
            compact_latency = int((time.time() - t0) * 1000)

            # ── Natural language approach ──
            natural_prompt = task["natural_prompt"]
            print(f"  [Natural]   Running with {self.model}...")
            t0 = time.time()
            natural_response, natural_usage = self.callback(
                natural_prompt, task["data"], self.model
            )
            natural_latency = int((time.time() - t0) * 1000)

            # ── Evaluate ──
            result = {
                "task_id": task["id"],
                "task_name": task["name"],
                "compact": {
                    "prompt_tokens": compact_usage["input_tokens"],
                    "output_tokens": compact_usage["output_tokens"],
                    "total_tokens": compact_usage["input_tokens"] + compact_usage["output_tokens"],
                    "latency_ms": compact_latency,
                    "response": compact_response[:200],
                },
                "natural": {
                    "prompt_tokens": natural_usage["input_tokens"],
                    "output_tokens": natural_usage["output_tokens"],
                    "total_tokens": natural_usage["input_tokens"] + natural_usage["output_tokens"],
                    "latency_ms": natural_latency,
                    "response": natural_response[:200],
                },
            }

            # Calculate savings
            c_total = result["compact"]["total_tokens"]
            n_total = result["natural"]["total_tokens"]
            result["savings"] = {
                "tokens_saved": n_total - c_total,
                "percent_saved": round((n_total - c_total) / max(n_total, 1) * 100, 1),
                "compression_ratio": round(n_total / max(c_total, 1), 2),
            }

            # Quality check
            result["quality"] = self._evaluate_quality(
                compact_response, task["ground_truth_checks"]
            )

            self.results.append(result)

            # Print results
            print(f"\n  CompactLM:  {result['compact']['prompt_tokens']} in + {result['compact']['output_tokens']} out = {c_total} total ({compact_latency}ms)")
            print(f"  Natural:    {result['natural']['prompt_tokens']} in + {result['natural']['output_tokens']} out = {n_total} total ({natural_latency}ms)")
            print(f"  Savings:    {result['savings']['percent_saved']}% ({result['savings']['compression_ratio']}x compression)")
            print(f"  Quality:    {result['quality']['score']:.0f}% (found {result['quality']['checks_passed']}/{result['quality']['checks_total']} ground truth items)")

        return self._summary()

    def _evaluate_quality(self, response: str, checks: list[str]) -> dict:
        """Check if response contains expected ground truth items."""
        response_lower = response.lower()
        passed = sum(1 for check in checks if check.lower() in response_lower)
        return {
            "score": passed / len(checks) * 100,
            "checks_passed": passed,
            "checks_total": len(checks),
        }

    def _summary(self) -> dict:
        """Print and return summary statistics."""
        print(f"\n{'='*60}")
        print("  BENCHMARK SUMMARY")
        print(f"{'='*60}")

        total_compact = sum(r["compact"]["total_tokens"] for r in self.results)
        total_natural = sum(r["natural"]["total_tokens"] for r in self.results)
        avg_savings = sum(r["savings"]["percent_saved"] for r in self.results) / len(self.results)
        avg_quality = sum(r["quality"]["score"] for r in self.results) / len(self.results)

        print(f"\n  Tasks run:      {len(self.results)}")
        print(f"  Total tokens (CompactLM):  {total_compact:,}")
        print(f"  Total tokens (Natural):    {total_natural:,}")
        print(f"  Total saved:               {total_natural - total_compact:,} tokens")
        print(f"  Avg savings:               {avg_savings:.1f}%")
        print(f"  Avg compression ratio:     {total_natural / max(total_compact, 1):.2f}x")
        print(f"  Avg quality score:         {avg_quality:.0f}%")

        return {
            "model": self.model,
            "tasks_run": len(self.results),
            "total_tokens_compact": total_compact,
            "total_tokens_natural": total_natural,
            "total_saved": total_natural - total_compact,
            "avg_savings_percent": round(avg_savings, 1),
            "compression_ratio": round(total_natural / max(total_compact, 1), 2),
            "avg_quality": round(avg_quality, 1),
            "results": self.results,
        }


def main():
    parser = argparse.ArgumentParser(description="CompactLM Benchmark")
    parser.add_argument("--provider", choices=["anthropic", "google", "mock"], default="mock")
    parser.add_argument("--model", help="Model name (e.g., claude-sonnet-5, gemini-2.5-pro)")
    parser.add_argument("--task", help="Run specific task ID only")
    parser.add_argument("--output", help="Save results to JSON file")
    parser.add_argument("--anthropic-key", help="Anthropic API key (or set env var)")
    parser.add_argument("--google-key", help="Google API key (or set env var)")
    args = parser.parse_args()

    # Setup callback
    callback = None
    model = args.model or "default"

    if args.provider == "anthropic":
        key = args.anthropic_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            print("Error: No Anthropic API key. Set ANTHROPIC_API_KEY or use --anthropic-key")
            sys.exit(1)
        callback = anthropic_callback(key)
        model = model or "claude-sonnet-5-20251001"

    elif args.provider == "google":
        key = args.google_key or os.environ.get("GOOGLE_API_KEY")
        if not key:
            print("Error: No Google API key. Set GOOGLE_API_KEY or use --google-key")
            sys.exit(1)
        callback = google_callback(key)
        model = model or "gemini-2.5-pro"

    else:
        print("  Using mock responses (no real API calls)")
        callback = mock_callback()
        model = "mock"

    # Filter tasks
    tasks = BENCHMARK_TASKS
    if args.task:
        tasks = [t for t in tasks if t["id"] == args.task]
        if not tasks:
            print(f"No task found with ID: {args.task}")
            sys.exit(1)

    # Run
    runner = BenchmarkRunner(callback, model)
    summary = runner.run(tasks)

    # Save output
    if args.output:
        with open(args.output, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"\n  Results saved to: {args.output}")

    print(f"\n  Provider: {args.provider} | Model: {model}")


if __name__ == "__main__":
    main()
