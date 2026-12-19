"""
demo.py — Interactive demo of the compact language system.
Shows parsing, transpilation, execution, and persistent learning.
"""

from __future__ import annotations

import time
from state import StateStore, Deployment
from engine import ExecutionEngine


def demo_llm_callback(prompt: str, system_prompt: str, user_data: str,
                      model: str | None, temperature: float,
                      max_tokens: int | None) -> tuple[str, dict]:
    """
    Mock LLM callback for demo purposes.
    Replace this with a real LLM call (Anthropic, OpenAI, etc.)
    """
    # Simulate token usage
    input_tokens = len(system_prompt) // 4 + len(user_data) // 4
    output_tokens = len("Simulated response") // 2

    response = (
        '{"sentiment": "positive", "confidence": 0.92, '
        '"themes": ["product quality", "shipping speed"], '
        '"summary": "Customers are generally satisfied with the product."}'
    )

    return response, {"input_tokens": input_tokens, "output_tokens": output_tokens}


def real_llm_callback(prompt: str, system_prompt: str, user_data: str,
                       model: str | None, temperature: float,
                       max_tokens: int | None) -> tuple[str, dict]:
    """
    Real LLM callback using Anthropic's API.
    Requires: pip install anthropic
    """
    try:
        import anthropic
        client = anthropic.Anthropic()

        message = client.messages.create(
            model=f"anthropic/{model or 'claude-sonnet-5'}",
            max_tokens=max_tokens or 1024,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_data or prompt}],
        )

        input_tokens = message.usage.input_tokens
        output_tokens = message.usage.output_tokens
        response = message.content[0].text

        return response, {"input_tokens": input_tokens, "output_tokens": output_tokens}

    except ImportError:
        print("  ⚠ anthropic package not installed. Install with: pip install anthropic")
        return demo_llm_callback(prompt, system_prompt, user_data, model, temperature, max_tokens)
    except Exception as e:
        print(f"  ⚠ LLM error: {e}")
        return "", {"input_tokens": 0, "output_tokens": 0}


def main():
    print("=" * 70)
    print("  Compact Language System — Demo")
    print("  A persistent, self-improving LLM optimization layer")
    print("=" * 70)

    # Initialize with a persistent database
    db_path = "compactlang_state.db"
    state = StateStore(db_path)
    engine = ExecutionEngine(state)

    # Register a demo deployment
    deployment = Deployment(
        id="demo_deployment",
        name="Demo Deployment",
        default_model="sonnet",
        monthly_token_budget=500_000,
    )
    state.register_deployment(deployment)

    print("\n📊 System Stats (before):")
    stats = engine.get_system_stats()
    for k, v in stats.items():
        print(f"   {k}: {v}")

    # ── Demo 1: Simple sentiment analysis ─────────────────────
    print("\n" + "─" * 70)
    print("DEMO 1: Sentiment Analysis (first run — no learned profile)")
    print("─" * 70)

    reviews = """
    "This product is amazing! Best purchase I've made all year."
    "Terrible quality. Broke after one week. Very disappointed."
    "It's okay. Does what it says but nothing special."
    "Shipping was fast and the product works well. Happy customer."
    "Worst experience ever. The support team was unhelpful."
    """

    spec1 = """
    @analyze:reviews
      | @sentiment:each
      | @themes:extract(top=3)
      | @score:satisfaction
      | @format:json
    """

    result1 = engine.execute(
        spec=spec1,
        data=reviews,
        deployment_id="demo_deployment",
        llm_callback=real_llm_callback,
    )

    print(f"  Task type: {result1['task_type']}")
    print(f"  Model: {result1.get('model', 'default')}")
    print(f"  Tokens: {result1['tokens']}")
    print(f"  Compression ratio: {result1['compression_ratio']}x")
    print(f"  Quality score: {result1['quality_score']}")
    print(f"  Used learned profile: {result1['used_learned_profile']}")
    print(f"  Result: {result1['result'][:200]}...")

    # ── Demo 2: Same task — now with learned profile ──────────
    print("\n" + "─" * 70)
    print("DEMO 2: Same task (run #2 — now with learned profile)")
    print("─" * 70)

    more_reviews = """
    "Absolutely love this! Exceeded all my expectations."
    "Mediocre at best. Expected more for the price."
    "Solid product. Reliable and well-built."
    """

    result2 = engine.execute(
        spec=spec1,
        data=more_reviews,
        deployment_id="demo_deployment",
        llm_callback=real_llm_callback,
    )

    print(f"  Task type: {result2['task_type']}")
    print(f"  Tokens: {result2['tokens']}")
    print(f"  Quality score: {result2['quality_score']}")
    print(f"  Used learned profile: {result2['used_learned_profile']}")

    # ── Demo 3: Different task ─────────────────────────────────
    print("\n" + "─" * 70)
    print("DEMO 3: Code Review (new task type)")
    print("─" * 70)

    code = """
def calculate_total(items):
    total = 0
    for item in items:
        total = total + item['price'] * item['quantity']
    return total
    """

    spec3 = """
    @code:review
      | @issues:extract
      | @recommend:actions
      | @format:markdown
    """

    result3 = engine.execute(
        spec=spec3,
        data=code,
        deployment_id="demo_deployment",
        llm_callback=real_llm_callback,
    )

    print(f"  Task type: {result3['task_type']}")
    print(f"  Tokens: {result3['tokens']}")
    print(f"  Quality score: {result3['quality_score']}")

    # ── Demo 4: Show learned profiles ──────────────────────────
    print("\n" + "─" * 70)
    print("DEMO 4: Learned Task Profiles")
    print("─" * 70)

    profiles = engine.get_learned_tasks()
    if profiles:
        for p in profiles:
            print(f"\n  📋 Task: {p.task_type}")
            print(f"     Uses: {p.use_count}")
            print(f"     Avg quality: {p.avg_quality:.2f}")
            print(f"     Avg input tokens: {p.avg_input_tokens}")
            print(f"     Avg output tokens: {p.avg_output_tokens}")
            print(f"     Avg compression: {p.avg_compression_ratio}x")
            print(f"     Best model: {p.best_model or 'not yet determined'}")
            print(f"     Success rate: {p.success_count}/{p.use_count}")
    else:
        print("  No profiles learned yet.")

    # ── Demo 5: Deployment stats ───────────────────────────────
    print("\n" + "─" * 70)
    print("DEMO 5: Deployment Usage Stats")
    print("─" * 70)

    stats = engine.get_stats("demo_deployment")
    for k, v in stats.items():
        print(f"   {k}: {v}")

    # ── Demo 6: Optimization history ──────────────────────────
    print("\n" + "─" * 70)
    print("DEMO 6: Recent Optimization History")
    print("─" * 70)

    history = engine.get_history("demo_deployment", limit=5)
    for h in history:
        print(f"\n  [{h.task_type}]")
        print(f"    Model: {h.model_used}")
        print(f"    Tokens: {h.input_tokens} in / {h.output_tokens} out")
        print(f"    Quality: {h.quality_score:.2f}")
        print(f"    Compression: {h.compression_ratio}x")
        print(f"    Latency: {h.latency_ms}ms")
        print(f"    Success: {h.success}")

    # ── Final system stats ─────────────────────────────────────
    print("\n" + "─" * 70)
    print("📊 System Stats (after):")
    print("─" * 70)
    stats = engine.get_system_stats()
    for k, v in stats.items():
        print(f"   {k}: {v}")

    print("\n" + "=" * 70)
    print("  ✅ Demo complete. The system has learned from these executions.")
    print("  📁 State saved to: compactlang_state.db")
    print("  🔁 Run this script again to see the learned profiles in action.")
    print("=" * 70)


if __name__ == "__main__":
    main()
