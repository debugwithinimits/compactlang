"""Reproducible benchmark & ablation suite for CompactLM research evaluation.

Compares:
  1. raw_verbose          — standard natural-language prompt
  2. compactlang_dsl      — CompactLM transpiled prompt
  3. compactlang_compress — CompactLM DSL + data-token compression
  4. compactlang_routed   — CompactLM DSL + data compression + model auto-routing

Run offline (exact tiktoken token & routing analysis, no API key needed):
    python3 eval_suite.py --offline

Run live against an LLM provider:
    python3 eval_suite.py --provider openai --model gpt-4o-mini --api-key $OPENAI_API_KEY
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from compressor import compress_data
from evaluator import evaluate_response
from parser import CompactParser
from router import select_model
from tokenizer import count_tokens
from transpiler import Transpiler


@dataclass
class EvalTask:
    name: str
    raw_prompt: str
    compact_spec: str
    data: str
    expected_format: str
    expected_keywords: list[str]
    schema: dict[str, str] | None = None


BENCHMARK_TASKS: list[EvalTask] = [
    EvalTask(
        name="sentiment_reviews",
        raw_prompt=(
            "Hi! Could you please carefully read and analyze the following customer reviews? "
            "I would like you to determine the sentiment for each item (positive, negative, or neutral) "
            "along with a confidence score between 0.0 and 1.0, extract the top 3 main themes, and "
            "return your response strictly as valid JSON with no extra explanation or markdown."
        ),
        compact_spec="@analyze:reviews | @sentiment:each | @themes:extract(top=3) | @format:json",
        data=(
            "1. Amazing battery life and crisp display, arrived two days early! "
            "2. Screen scratched out of the box and customer support took 4 days to reply. "
            "3. Works as expected for the price, nothing extraordinary."
        ),
        expected_format="json",
        expected_keywords=["positive", "negative"],
    ),
    EvalTask(
        name="entity_extraction",
        raw_prompt=(
            "Please act as a named entity recognition assistant. I need you to extract all named entities "
            "including people, organizations, locations, dates, and products from the provided text. "
            "Format the final output strictly as valid JSON without any preamble or commentary."
        ),
        compact_spec="@extract:entities | @format:json",
        data=(
            "On December 19, 2026, Satya Nadella announced in Seattle that Microsoft and OpenAI "
            "expanded their Azure AI partnership for enterprise deployments in Tokyo."
        ),
        expected_format="json",
        expected_keywords=["Microsoft", "Seattle"],
    ),
    EvalTask(
        name="code_review",
        raw_prompt=(
            "I was wondering if you could review the following Python function for potential bugs, "
            "security or performance issues, and best practices. Please also provide 3 to 5 specific, "
            "actionable recommendations and format your response as clean Markdown."
        ),
        compact_spec="@code:review | @recommend:actions | @format:markdown",
        data=(
            "def find_user(users, target):\n"
            "    for i in range(len(users)):\n"
            "        if users[i]['email'] == target:\n"
            "            return users[i]\n"
            "    return None\n"
        ),
        expected_format="markdown",
        expected_keywords=["recommend", "dict"],
    ),
    EvalTask(
        name="document_summary",
        raw_prompt=(
            "Could you please analyze the following document for its key topics and structure, and then "
            "summarize the main findings as concise bullet points (maximum 5 bullets) formatted in Markdown?"
        ),
        compact_spec="@analyze:document | @summarize:bullet | @format:markdown",
        data=(
            "Q4 engineering report: API p99 latency dropped from 420ms to 185ms after enabling connection pooling "
            "and query caching. Error rate remained below 0.08% across 14M daily requests. "
            "Next quarter focus: multi-region failover and automated canary rollbacks."
        ),
        expected_format="markdown",
        expected_keywords=["latency", "185ms"],
    ),
    EvalTask(
        name="schema_classification",
        raw_prompt=(
            "Please classify the following support ticket into the appropriate category and output "
            "a valid JSON object matching the fields category (str), priority (str), and confidence (f64). "
            "Do not include any explanations or markdown code fences."
        ),
        compact_spec="@classify | @schema:ticket { category:str priority:str confidence:f64 } | @format:json",
        data="Urgent: Production payment webhook returning HTTP 502 for all EU customers since 09:15 UTC.",
        expected_format="json",
        expected_keywords=["category", "priority"],
        schema={"category": "str", "priority": "str", "confidence": "f64"},
    ),
    EvalTask(
        name="satisfaction_scoring",
        raw_prompt=(
            "Please read the following user feedback carefully, rate overall satisfaction on a scale "
            "from 1 to 10 with a brief justification, and return ONLY valid JSON with no markdown fences."
        ),
        compact_spec="@score:satisfaction | @format:json",
        data="Onboarding was fast and intuitive, though exporting PDF reports took two tries.",
        expected_format="json",
        expected_keywords=["satisfaction", "score"],
    ),
    EvalTask(
        name="product_comparison",
        raw_prompt=(
            "Could you please compare the two cloud deployment options below, highlighting the key "
            "differences and similarities, and format your answer as clean Markdown with headings and bullets?"
        ),
        compact_spec="@compare | @format:markdown",
        data="Option A: Managed Kubernetes ($240/mo, auto-scaling, multi-AZ). Option B: Serverless Containers ($45/mo base, scale-to-zero, cold starts ~400ms).",
        expected_format="markdown",
        expected_keywords=["Kubernetes", "Serverless"],
    ),
    EvalTask(
        name="code_generation",
        raw_prompt=(
            "Please write a clean, well-commented Python function that validates whether a string is a "
            "valid email address and format the response in Markdown."
        ),
        compact_spec="@code:generate | @format:markdown",
        data="Function name: is_valid_email(email: str) -> bool",
        expected_format="markdown",
        expected_keywords=["def is_valid_email", "bool"],
    ),
    EvalTask(
        name="code_explanation",
        raw_prompt=(
            "Could you please explain what the following Python snippet does step by step, and format "
            "your explanation clearly using Markdown headings and bullet points?"
        ),
        compact_spec="@code:explain | @format:markdown",
        data="def chunks(xs, n):\n    for i in range(0, len(xs), n):\n        yield xs[i:i+n]",
        expected_format="markdown",
        expected_keywords=["yield", "chunks"],
    ),
    EvalTask(
        name="theme_extraction",
        raw_prompt=(
            "Please analyze the following customer interview notes, extract the top 3 most frequently "
            "mentioned themes, and return ONLY valid JSON with no preamble or extra text."
        ),
        compact_spec="@themes:extract(top=3) | @format:json",
        data="Users love the keyboard shortcuts and dark mode, but repeatedly asked for offline sync and faster CSV exports.",
        expected_format="json",
        expected_keywords=["offline", "shortcuts"],
    ),
]


def load_tasks_from_jsonl(path: str) -> list[EvalTask]:
    """Load custom evaluation tasks (e.g. GSM8K/HumanEval/CNN-DM exports) from JSONL."""
    tasks: list[EvalTask] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            tasks.append(
                EvalTask(
                    name=row.get("name", f"task_{idx}"),
                    raw_prompt=row["raw_prompt"],
                    compact_spec=row["compact_spec"],
                    data=row.get("data", ""),
                    expected_format=row.get("expected_format", "text"),
                    expected_keywords=row.get("expected_keywords", []),
                    schema=row.get("schema"),
                )
            )
    return tasks


def run_offline_ablation(provider: str = "anthropic", tasks: list[EvalTask] | None = None) -> dict[str, Any]:
    """Run deterministic token-accounting & routing ablation across benchmark tasks."""
    parser = CompactParser()
    transpiler = Transpiler()
    rows: list[dict[str, Any]] = []
    eval_tasks = tasks or BENCHMARK_TASKS

    for task in eval_tasks:
        raw_instr_tokens = count_tokens(task.raw_prompt)
        data_tokens = count_tokens(task.data)

        ast = parser.parse(task.compact_spec)
        tmpl_verbose = transpiler.transpile(ast, compact=False)
        tmpl_compact = transpiler.transpile(ast, compact=True)
        dsl_verbose_tokens = count_tokens(tmpl_verbose.system_prompt)
        dsl_compact_tokens = count_tokens(tmpl_compact.system_prompt)
        spec_tokens = count_tokens(task.compact_spec)

        compressed_data, _ = compress_data(task.data, max_chars=200, keep_ratio=0.65)
        comp_data_tokens = count_tokens(compressed_data)
        routed_model, route_reason = select_model(task.compact_spec, task.data, provider=provider)

        rows.append({
            "task": task.name,
            "raw_instr_tokens": raw_instr_tokens,
            "dsl_verbose_tokens": dsl_verbose_tokens,
            "dsl_compact_tokens": dsl_compact_tokens,
            "spec_tokens": spec_tokens,
            "compact_instr_savings_pct": round((1 - dsl_compact_tokens / max(raw_instr_tokens, 1)) * 100, 1),
            "data_tokens": data_tokens,
            "compressed_data_tokens": comp_data_tokens,
            "total_raw_tokens": raw_instr_tokens + data_tokens,
            "total_compact_tokens": dsl_compact_tokens + comp_data_tokens,
            "routed_model": routed_model,
            "route_reason": route_reason,
        })

    avg_instr_saved = round(sum(r["compact_instr_savings_pct"] for r in rows) / len(rows), 1)
    total_raw = sum(r["total_raw_tokens"] for r in rows)
    total_compact = sum(r["total_compact_tokens"] for r in rows)
    overall_saved = round((1 - total_compact / max(total_raw, 1)) * 100, 1)

    return {
        "mode": "offline",
        "provider": provider,
        "tokenizer": "tiktoken",
        "tasks": rows,
        "summary": {
            "num_tasks": len(rows),
            "avg_instruction_savings_pct": avg_instr_saved,
            "total_raw_tokens": total_raw,
            "total_compact_tokens": total_compact,
            "overall_token_savings_pct": overall_saved,
        },
    }


def _make_live_caller(provider: str, api_key: str, model: str | None):
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        def call(system_prompt: str, user_text: str, chosen_model: str, json_mode: bool = False) -> tuple[str, dict]:
            t0 = time.time()
            kwargs: dict[str, Any] = {
                "model": chosen_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
                "temperature": 0.2,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            ms = int((time.time() - t0) * 1000)
            return resp.choices[0].message.content or "", {
                "input_tokens": getattr(resp.usage, "prompt_tokens", 0),
                "output_tokens": getattr(resp.usage, "completion_tokens", 0),
                "latency_ms": ms,
            }
        return call
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        def call(system_prompt: str, user_text: str, chosen_model: str, json_mode: bool = False) -> tuple[str, dict]:
            t0 = time.time()
            msg = client.messages.create(
                model=chosen_model,
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": user_text}],
            )
            ms = int((time.time() - t0) * 1000)
            return msg.content[0].text, {
                "input_tokens": msg.usage.input_tokens,
                "output_tokens": msg.usage.output_tokens,
                "latency_ms": ms,
            }
        return call
    if provider == "google":
        def call(system_prompt: str, user_text: str, chosen_model: str, json_mode: bool = False) -> tuple[str, dict]:
            t0 = time.time()
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{chosen_model}:generateContent?key={api_key}"
            )
            gen_cfg: dict[str, Any] = {"temperature": 0.2}
            if json_mode:
                gen_cfg["responseMimeType"] = "application/json"
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                "generationConfig": gen_cfg,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 429 and attempt < 3:
                        time.sleep(15 * (attempt + 1))
                        continue
                    raise
            ms = int((time.time() - t0) * 1000)
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            usage = data.get("usageMetadata", {})
            return text, {
                "input_tokens": usage.get("promptTokenCount", 0),
                "output_tokens": usage.get("candidatesTokenCount", 0),
                "latency_ms": ms,
            }
        return call
    if provider == "ollama":
        def call(system_prompt: str, user_text: str, chosen_model: str, json_mode: bool = False) -> tuple[str, dict]:
            t0 = time.time()
            payload: dict[str, Any] = {
                "model": chosen_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
                "stream": False,
                "think": False,
                "options": {"temperature": 0.2, "num_predict": 1024},
            }
            if json_mode:
                payload["format"] = "json"
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ms = int((time.time() - t0) * 1000)
            text = data.get("message", {}).get("content", "")
            return text, {
                "input_tokens": data.get("prompt_eval_count", 0),
                "output_tokens": data.get("eval_count", 0),
                "latency_ms": ms,
            }
        return call
    raise ValueError(f"Unsupported provider for live eval: {provider}")


def run_live_eval(
    provider: str,
    api_key: str = "",
    model: str | None = None,
    limit: int = 0,
    tasks_list: list[EvalTask] | None = None,
) -> dict[str, Any]:
    """Run live comparison (raw_verbose vs extractive_baseline vs compactlang)."""
    caller = _make_live_caller(provider, api_key, model)
    parser = CompactParser()
    transpiler = Transpiler()
    results: list[dict[str, Any]] = []

    default_models = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-sonnet",
        "google": "gemini-flash-lite-latest",
        "ollama": "qwen3:4b",
    }
    src_tasks = tasks_list or BENCHMARK_TASKS
    tasks = src_tasks[:limit] if limit > 0 else src_tasks
    for task in tasks:
        default_model = model or default_models.get(provider, "qwen3:4b")
        raw_out, raw_usage = caller(task.raw_prompt, task.data, default_model)
        raw_eval = evaluate_response(raw_out, task.expected_format, task.schema, expected_keywords=task.expected_keywords)

        ext_prompt, _ = compress_data(task.raw_prompt, max_chars=max(60, len(task.raw_prompt) // 2), keep_ratio=0.55)
        ext_out, ext_usage = caller(ext_prompt, task.data, default_model)
        ext_eval = evaluate_response(ext_out, task.expected_format, task.schema, expected_keywords=task.expected_keywords)

        tmpl = transpiler.transpile(parser.parse(task.compact_spec), compact=True)
        routed_model = model or select_model(task.compact_spec, task.data, provider=provider, explicit_model=model)[0]
        if provider == "ollama" and not model:
            routed_model = default_model
        use_json = tmpl.metadata.get("output_format") == "json"
        cmp_out, cmp_usage = caller(tmpl.system_prompt, task.data, routed_model, json_mode=use_json)
        cmp_eval = evaluate_response(cmp_out, task.expected_format, task.schema, expected_keywords=task.expected_keywords)

        results.append({
            "task": task.name,
            "raw": {**raw_usage, **raw_eval, "model": default_model},
            "extractive_baseline": {**ext_usage, **ext_eval, "model": default_model},
            "compactlang": {**cmp_usage, **cmp_eval, "model": routed_model},
        })

    return {"mode": "live", "provider": provider, "results": results}


def main() -> None:
    ap = argparse.ArgumentParser(description="CompactLM reproducible research benchmark suite")
    ap.add_argument("--offline", action="store_true", help="Run offline tiktoken + routing ablation")
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai", "google", "ollama"])
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=0, help="Limit number of benchmark tasks")
    ap.add_argument("--dataset", default="", help="Optional path to custom JSONL dataset")
    ap.add_argument("--out", default="", help="Optional path to write JSON results")
    args = ap.parse_args()

    loaded = load_tasks_from_jsonl(args.dataset) if args.dataset else BENCHMARK_TASKS
    if args.limit > 0:
        loaded = loaded[:args.limit]

    if args.offline or (args.provider != "ollama" and not args.api_key):
        report = run_offline_ablation(provider=args.provider, tasks=loaded)
    else:
        report = run_live_eval(provider=args.provider, api_key=args.api_key, model=args.model, limit=args.limit, tasks_list=loaded)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
