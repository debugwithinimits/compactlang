---
name: compactlang
description: Transpile compact specs (e.g. `@analyze:reviews | @sentiment:each | @format:json`) into token-efficient LLM prompts, optimize verbose prompts, and inspect CompactLM stats and history. Use when the user provides a CompactLM `@...` spec, asks to compress or optimize prompts with CompactLM, or wants to run or integrate `compactlang`.
---

# CompactLM (`compactlang`)

## CLI Usage

```bash
# Transpile a compact spec to an optimized system prompt (no API key needed)
compactlang transpile "@analyze:reviews | @sentiment:each | @format:json"

# Execute a compact spec against an LLM (requires ANTHROPIC_API_KEY or OPENAI_API_KEY)
compactlang exec "@summarize:1sentence | @format:json" --data "Your input text"

# Inspect deployment stats and optimization history
compactlang stats
compactlang history
```

## Python Integration

- **Transpile only:** `from parser import CompactParser; from transpiler import Transpiler`
- **Auto-optimize every prompt (Claude, OpenAI, LiteLLM, custom):** `from plugin import PromptOptimizer, CompactAnthropic, CompactOpenAI, optimize`
- **Full execution + SQLite learning:** `from engine import ExecutionEngine; from state import StateStore`
