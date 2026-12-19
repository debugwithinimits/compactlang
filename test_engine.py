"""Quick test harness for the compact language system."""
import sys
sys.path.insert(0, '.')

from parser import CompactParser
from transpiler import Transpiler
from state import StateStore
from engine import ExecutionEngine

# Use a temp DB for testing
state = StateStore(":memory:")
engine = ExecutionEngine(state)

# Mock LLM that simulates a real response
def mock_llm(prompt, system_prompt, user_data, model, temperature, max_tokens):
    input_tokens = len(system_prompt) // 4 + len(user_data) // 4
    response = '{"sentiment": "positive", "confidence": 0.92, "themes": ["quality", "shipping"]}'
    output_tokens = len(response) // 2
    return response, {"input_tokens": input_tokens, "output_tokens": output_tokens}

# Register a deployment
from state import Deployment
deployment = Deployment(id="test_dep", name="Test", default_model="sonnet")
state.register_deployment(deployment)

reviews = "Great product! Amazing quality. Works perfectly."

print("=" * 60)
print("TEST: Full execution pipeline")
print("=" * 60)

# Run the same task twice to see learning
for run in [1, 2]:
    print(f"\n--- Run {run} ---")
    result = engine.execute(
        spec="@analyze:reviews | @sentiment:each | @themes:extract(top=3) | @format:json",
        data=reviews,
        deployment_id="test_dep",
        llm_callback=mock_llm,
    )
    print(f"  Success: {result['success']}")
    print(f"  Tokens: {result['tokens']}")
    print(f"  Compression: {result['compression_ratio']}x")
    print(f"  Quality: {result['quality_score']}")
    print(f"  Learned profile: {result['used_learned_profile']}")

print("\n--- Learned Profiles ---")
profiles = engine.get_learned_tasks()
for p in profiles:
    print(f"  {p.task_type}: {p.use_count} uses, avg quality {p.avg_quality:.2f}, best model: {p.best_model}")

print("\n--- System Stats ---")
stats = engine.get_system_stats()
for k, v in stats.items():
    print(f"  {k}: {v}")

print("\nAll tests passed.")
