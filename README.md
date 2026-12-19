# CompactLM

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25416587.svg)](https://doi.org/10.5281/zenodo.25416587)

A compact intermediate language that minimizes tokens and maximizes output quality across any LLM.

## What It Does

You write minimal specs like:
```
@analyze:reviews | @sentiment:each | @themes:top(3) | @format:json
```

CompactLM transpiles them into optimized prompts and automatically replaces your verbose system prompts — saving **45%+ tokens** with zero quality loss.

## Results (Real API Calls)

| Task | Tokens Saved | Compression | Quality |
|------|:-----------:|:-----------:|:-------:|
| Sentiment Analysis | 47.9% | 1.92x | 100% |
| Entity Extraction | 51.8% | 2.08x | 100% |
| Code Review | 55.3% | 2.24x | 100% |
| **Average** | **45.5%** | **1.88x** | **100%** |

## Installation

```bash
git clone https://github.com/debugwithinimits/compactlang.git
cd compactlang
pip install -e .
```

## Usage — 3 Ways

### 1. Quick Start (CLI)
```bash
# Demo mode — no API key needed
python3 quickstart.py --demo

# Interactive optimizer — paste your prompts
python3 quickstart.py

# Real benchmark
python3 quickstart.py --benchmark --key YOUR_KEY
```

### 2. As a Plugin (Drop-in)
```python
from compactlang import CompactAnthropic

# Replace one line in your code
client = CompactAnthropic(api_key="...")

# Everything else stays the same
msg = client.messages.create(
    model="claude-sonnet-5",
    system="You are a helpful assistant. Please analyze the following reviews...",
    messages=[{"role": "user", "content": your_data}]
)

# Check your savings
print(client.get_stats())
```

### 3. As a Decorator
```python
from compactlang import optimize

@optimize
def my_llm_call(system, user_data="", **kwargs):
    return your_api_call(system=system, messages=[...])

result = my_llm_call("Please analyze these reviews...", reviews)
```

## Supported LLMs

| Provider | Usage |
|:---------|:------|
| **Anthropic** | `from compactlang import CompactAnthropic` |
| **OpenAI** | `from compactlang import CompactOpenAI` |
| **Google Gemini** | Use `quickstart.py` or direct API |
| **LiteLLM** | `CompactLiteLLM().patch()` — all 100+ models |
| **Antigravity** | Run `pip install -e ".[mcp]"` then `compactlang install-plugin` and restart Antigravity |
| **Anything else** | `@optimize` decorator or `PromptOptimizer.optimize_user_message(...)` (optimizes `@...` specs, detected tasks, and short prompts) |

Any LLM that accepts system prompts works.

## CLI Commands

```bash
# Interactive optimizer
python3 optimize.py --key YOUR_KEY

# Benchmark against real LLM
python3 benchmark.py --provider google --key YOUR_KEY --model gemini-3.5-flash-lite

# Web demo
python3 -m http.server 8080
# Then open http://localhost:8080/demo.html
```

## How It Works

1. **Detect** — Analyzes your prompt, identifies the task type
2. **Transpile** — Converts it to minimal compact spec (`@analyze:reviews | @sentiment:each`)
3. **Optimize** — Generates a compressed system prompt (50-70% shorter)
4. **Execute** — Sends optimized prompt to the LLM, measures quality
5. **Learn** — Records results, improves detection over time

## Citation

If you use CompactLM in your research, please cite:

```bibtex
@misc{joon2026compactlm,
  author       = {Joon, Parteek},
  title        = {CompactLM: A Stateful Intermediate Language and Cost-Aware Compiler for Token-Efficient LLM Communication},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25416587},
  url          = {https://doi.org/10.5281/zenodo.25416587}
}
```

## License

MIT
