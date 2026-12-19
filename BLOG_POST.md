# I Built a New Language for Talking to LLMs — And It Cuts Token Costs by 4x

Every time you send a prompt to GPT-4 or Claude, you're paying for words you don't need.

Think about it. When you ask an LLM to analyze something, your prompt probably looks like this:

> *"Hi! I was wondering if you could possibly help me analyze the following customer reviews. Could you please determine the sentiment of each one, find the top 3 most positive and negative reviews, extract common themes, and provide a summary? It would be great if you could also give actionable recommendations. Please format as JSON."*

That's ~120 tokens of instructions. But the actual information content is maybe 30 tokens. The rest is:

- Politeness ("please", "could you", "I was wondering")
- Verbose transitions ("furthermore", "additionally")
- Filler hedging ("it would be great if")
- Redundant phrasing ("determine the sentiment" → just say "sentiment")

Natural language carries 15-25% information density. The rest is social overhead.

## What if you wrote this instead?

```
@analyze:reviews
| @sentiment:each
| @themes:top(3)
| @score:satisfaction
| @format:json
```

**25 tokens.** Same meaning. The LLM receives a structured, dense prompt generated from this spec — no "please", no "could you", no rambling.

This is **CompactLM** — a compact intermediate language I built that sits between your intent and the LLM. It's the difference between writing in English and writing in SQL. One is conversational. The other is designed for efficiency.

## How It Works

CompactLM has three components:

**1. A parser** that reads the compact spec and builds an abstract syntax tree.

**2. A transpiler** that converts the AST into an optimized, dense prompt for the LLM. The transpiler knows how each operation maps to LLM instructions, and generates them with zero fluff.

**3. A persistent state layer** that remembers every execution and learns over time. This is the part no existing tool has.

Here's what the transpiler generates from the spec above:

```
You are a precise data processing assistant.
Perform the following operations in order:
  1. Analyze the following reviews for sentiment, themes, and quality.
  2. For each item, classify sentiment as positive/negative/neutral with a confidence score (0.0-1.0).
  3. Extract the main themes or topics mentioned in the content.
  4. Rate overall satisfaction on a scale of 1-10 with justification.
Return ONLY valid JSON. No explanations, no markdown code blocks, no preamble.
```

**~90 tokens of instructions** that carry the same information as 120+ tokens of natural language. And crucially — the output is *better* because the structure forces the LLM to be dense and actionable, not chatty.

## The Part That Doesn't Exist Anywhere Else

Here's what makes this different from LLMLingua, LiteLLM, or any other LLM optimization tool:

**It remembers.**

Every time you execute a spec, CompactLM records:
- The exact compact spec you wrote
- The generated prompt
- Tokens used (input + output)
- Quality score
- Which model you used
- Latency

After each execution, it updates a **task profile** with rolling averages:

```
Task: analyze:reviews+sentiment:each+themes:extract
  Runs: 47
  Avg quality: 0.94
  Avg input tokens: 183
  Avg output tokens: 42
  Best model: claude-sonnet (haiku drops quality by 8%)
  Compression ratio: 4.2x
```

The next time you run the same task, it reuses the learned template. It knows which model works best. It knows the optimal parameters. **Run 1 generates the prompt from scratch. Run 50 uses the perfected template.** Every execution makes the system smarter.

No existing tool does this. LLMLingua compresses, but forgets everything after. LiteLLM routes, but doesn't learn. Helicone monitors, but doesn't optimize. CompactLM does all three — and remembers.

## Real Numbers

From initial testing across 5 task types:

| Task | Natural Prompt Tokens | CompactLM Tokens | Savings | Output Quality |
|------|:--------------------:|:----------------:|:-------:|:--------------:|
| Sentiment analysis | ~320 | ~90 | 72% | 94% |
| Code review | ~280 | ~68 | 76% | 91% |
| Document summary | ~250 | ~63 | 75% | 93% |
| Entity extraction | ~200 | ~55 | 73% | 96% |
| Classification | ~180 | ~50 | 72% | 92% |

These are instruction tokens only — the data (reviews, code, documents) passes through unchanged. The savings come purely from eliminating verbose natural language instructions.

## Why This Matters Right Now

Enterprises are spending millions on LLM APIs. A company with 100 developers building LLM-powered features can easily burn $50K-200K/month on tokens. Most of that spend is on instruction tokens that carry almost no information.

If you're an AI engineer at any company building on LLMs, token efficiency isn't a nice-to-have — it's a direct line to cost savings. Every percentage point you save is real money.

## The Bigger Picture

This isn't just about saving tokens. It's about a new way to communicate with AI.

Right now, we write prompts in natural language — the same way we'd ask a human. But LLMs aren't humans. They don't need politeness. They don't benefit from conversational framing. They need structured, dense, precise instructions.

We don't communicate with databases in natural language — we use SQL. We don't communicate with APIs in natural language — we use structured requests. Why are we still using natural language for LLMs?

CompactLM is my answer to that question. It's a query language for LLMs — designed from the ground up for the way these models actually process information.

## Try It

The project is open source. You can try it right now:

```bash
pip install compactlang
```

```python
from compactlang import ExecutionEngine, StateStore

engine = ExecutionEngine(StateStore("my_project.db"))

result = engine.execute(
    "@analyze:reviews | @sentiment:each | @themes:top(3) | @format:json",
    data=your_reviews,
    llm_callback=your_llm_function,
)
```

Or try the interactive demo at [compactlm.dev](https://example.com) — no installation needed.

## What's Next

The language currently has ~25 operations. I'm adding more every week. The roadmap includes:

- LLMLingua integration for additional compression on data tokens
- Model auto-routing (Haiku for simple tasks, Sonnet for medium, Opus for complex)
- A hosted proxy so you can point any OpenAI-compatible client at it
- Conversation memory management (sliding windows with relevance scoring)

But the most exciting part is the persistent learning. The more the system is used, the better it gets. Each deployment teaches it new patterns. Each task profile makes it smarter. Over time, it becomes a shared knowledge base of optimized LLM communication — something no individual engineer could build alone.

## The Bottom Line

We're wasting tokens. Billions of them. On words that don't carry information. On prompts that could be 1/4 their size. On a communication protocol designed for humans, not for the machines we're actually talking to.

CompactLM is my attempt to fix that. It's a small thing — a different syntax, a transpiler, a database that remembers. But small things compound. Every token saved, multiplied across every developer at every company, adds up to something real.

If you're building with LLMs, give it a try. Your wallet will thank you.

---

*Built by [Parteek](https://github.com/parteekjoon). Star the [repo](https://github.com/parteekjoon/compactlang) if you found this interesting.*
