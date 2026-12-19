# CompactLM Research & Paper Protocol

This document outlines the experimental protocol, baselines, and reproducibility commands for turning **CompactLM** into a peer-reviewed paper (targeting **ACL / COLM / EMNLP 2027**).

## 1. Research Thesis

Natural-language LLM prompts mix *task specification* with conversational overhead. CompactLM formulates prompt construction as a **stateful intermediate language + compiler + cost-aware router**:

1. **Typed Intermediate Representation (`parser.py`)**: Parses piped `@op(args) | @schema { ... }` specs into an AST.
2. **Compact Compilation (`transpiler.py`)**: Compiles the AST into telegraphic, constraint-dense instructions (`compact=True`), avoiding verbose expansion overhead.
3. **Data & Context Compression (`compressor.py`)**: Applies extractive/LLMLingua data compression and sliding-window conversation trimming.
4. **Cost-Aware Model Routing (`router.py`)**: Routes queries across model tiers (`fast` / `medium` / `complex`) using task complexity and learned `TaskProfile` history (`state.py`).
5. **Objective Evaluation (`evaluator.py`)**: Replaces placeholder scores with JSON/schema compliance, token F1, and keyword/task accuracy.

## 2. Reproducible Offline Ablation (Exact `tiktoken` Counts)

```bash
python3 eval_suite.py --offline
```

Measured on the 5-task suite in `eval_suite.py` (`tiktoken`, `gpt-4o` encoding):

| Task | Raw Instr | Verbose DSL | Compact DSL | Instr Savings | Routed Tier |
|------|----------:|------------:|------------:|--------------:|-------------|
| `sentiment_reviews` | 72 | 98 | 39 | 45.8% | `complex` |
| `entity_extraction` | 48 | 40 | 20 | 58.3% | `fast` |
| `code_review` | 44 | 50 | 23 | 47.7% | `complex` |
| `document_summary` | 34 | 53 | 21 | 38.2% | `medium` |
| `schema_classification` | 43 | 55 | 24 | 44.2% | `complex` |
| **Average / Total** | **241** | **296** | **127** | **46.8%** | — |

## 3. Live Evaluation Protocol (For Paper Tables)

To generate live quality-vs-cost Pareto curves across frontier and open-weight models:

```bash
python3 eval_suite.py --provider openai --model gpt-4o-mini --api-key "$OPENAI_API_KEY" --out results_openai.json
python3 eval_suite.py --provider anthropic --model claude-sonnet-4-5 --api-key "$ANTHROPIC_API_KEY" --out results_anthropic.json
```

### Recommended Next Experiments for Submission
1. **Standard Public Benchmarks**: Evaluate on HumanEval/MBPP (Pass@1), GSM8K (exact match), CNN/DM (ROUGE-L / BERTScore), and BFCL/JSON-Schema benchmarks.
2. **External Baselines**: Compare against Raw Zero-Shot, **LLMLingua-2**, **DSPy**, and **RouteLLM**.
3. **Learning Curves**: Plot quality and cost per query from Run 1 to Run 50 as `TaskProfile.best_model` converges.
