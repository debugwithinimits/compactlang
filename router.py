"""Model Auto-Routing — picks the right model tier for task complexity and history."""

from __future__ import annotations

from state import TaskProfile

MODEL_TIERS: dict[str, dict[str, str]] = {
    "anthropic": {
        "fast": "claude-haiku",
        "medium": "claude-sonnet",
        "complex": "claude-opus",
    },
    "openai": {
        "fast": "gpt-4o-mini",
        "medium": "gpt-4o",
        "complex": "gpt-4o",
    },
    "google": {
        "fast": "gemini-2.5-flash",
        "medium": "gemini-2.5-flash",
        "complex": "gemini-2.5-pro",
    },
}

COMPLEX_OPS = {"code:review", "code:generate", "compare", "schema"}
FAST_OPS = {"classify", "sentiment:each", "summarize:1sentence", "extract:entities", "format:json"}


def select_model(
    spec: str,
    data: str = "",
    profile: TaskProfile | None = None,
    provider: str = "anthropic",
    explicit_model: str | None = None,
) -> tuple[str, str]:
    """
    Choose the optimal model for a spec and data payload.

    Returns (model_name, reason).
    """
    if explicit_model:
        return explicit_model, "explicit"

    if profile and profile.best_model and profile.avg_quality >= 0.85:
        return profile.best_model, "learned_profile"

    tiers = MODEL_TIERS.get(provider.lower(), MODEL_TIERS["openai"])
    spec_lower = spec.lower()
    pipe_count = spec.count("|") + 1

    if any(op in spec_lower for op in COMPLEX_OPS) or len(data) > 6000 or pipe_count >= 4:
        return tiers["complex"], "complexity:high"
    if pipe_count <= 2 and len(data) < 1500 and any(op in spec_lower for op in FAST_OPS):
        return tiers["fast"], "complexity:low"
    return tiers["medium"], "complexity:medium"
