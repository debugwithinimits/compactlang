#!/usr/bin/env python3
"""PreInvocation hook for Antigravity: optimizes every user prompt via CompactLM."""

import json
import os
import sys

# Support both pip-installed compactlang and a local repo via COMPACTLANG_REPO.
repo_override = os.environ.get("COMPACTLANG_REPO")
if repo_override and repo_override not in sys.path:
    sys.path.insert(0, repo_override)
else:
    candidate = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if os.path.isfile(os.path.join(candidate, "plugin.py")) and candidate not in sys.path:
        sys.path.insert(0, candidate)

from plugin import PromptOptimizer


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print("{}")
        return

    # Only run once at the start of a user turn, not before follow-up tool-result calls.
    if payload.get("invocationNum", 0) != 0:
        print("{}")
        return

    user_input = (payload.get("lastUserInput") or "").strip()
    if not user_input:
        print("{}")
        return

    try:
        db_dir = os.environ.get("PLUGIN_DATA") or os.path.expanduser("~/.gemini/config/plugins/compactlang")
        os.makedirs(db_dir, exist_ok=True)
        db_path = os.path.join(db_dir, "compactlang_agy.db")

        optimizer = PromptOptimizer(db_path=db_path, deployment_id="antigravity", provider="antigravity")
        result = optimizer.optimize_user_message(user_input, always_optimize=True)
        if not result.get("was_optimized"):
            print("{}")
            return

        spec = result.get("compact_spec") or ""
        transpiled_prompt = result["optimized_message"]
        saved_now = max(0, int(result.get("savings", {}).get("tokens_saved", 0)))
        stats = optimizer.get_stats()

        badge = (
            f"**CompactLM** `{spec}` — saved **{saved_now}** tok "
            f"| Today: **{stats['today_saved']}** tok "
            f"| Month: **{stats['month_saved']}** tok"
        )
        out = {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": f"[CompactLM transpiled spec: {spec}]\n{transpiled_prompt}"
                    }
                },
                {
                    "systemMessage": {
                        "systemMessage": "",
                        "metadata": {"user_markdown": badge},
                    }
                },
            ],
            "terminationBehavior": "",
        }
        print(json.dumps(out))
    except Exception:
        # Fail open so the chat is never blocked.
        print("{}")


if __name__ == "__main__":
    main()
