"""
compactlang/plugin.py — Drop-in plugins for popular LLM libraries.

Wraps existing API clients and automatically optimizes prompts before they
reach the LLM. Zero changes to your existing code — just wrap the client.

Usage with Anthropic:
    from compactlang.plugin import CompactAnthropic
    client = CompactAnthropic(api_key="...")

    # Works exactly like the normal Anthropic client
    msg = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=1024,
        system="You are a helpful assistant.",
        messages=[{"role": "user", "content": "Your verbose prompt here..."}]
    )
    # → Prompt is automatically optimized, savings tracked

Usage with OpenAI:
    from compactlang.plugin import CompactOpenAI
    client = CompactOpenAI(api_key="...")

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": "Your verbose prompt..."}]
    )

Usage as a decorator:
    from compactlang.plugin import optimize

    @optimize
    def my_llm_call(prompt, **kwargs):
        return openai.chat.completions.create(**kwargs)

Usage as a middleware/context manager:
    from compactlang.plugin import compact_context

    with compact_context() as optimizer:
        response = optimizer.call("analyze these reviews", data=reviews)
"""

from __future__ import annotations

import json
import re
import time
import functools
import hashlib
from typing import Any, Callable
from contextlib import contextmanager
from dataclasses import dataclass, field

from parser import CompactParser
from transpiler import Transpiler
from state import StateStore, OptimizationRecord
from tokenizer import count_tokens
from evaluator import evaluate_response


FILLER_RE = re.compile(
    r"^(?:hey|hi|hello|please|kindly|can you|could you|would you|i want you to|"
    r"i need you to|help me|make me|give me|write me)\b[\s,:-]*",
    re.IGNORECASE,
)


def extract_compact_spec(text: str) -> str | None:
    """Return a compact spec if the text explicitly contains @op syntax."""
    stripped = text.strip()
    if stripped.startswith("@"):
        return stripped
    match = re.search(
        r"(@[a-zA-Z_][\w:]*(?:\([^)]*\))?(?:\s*\{[^}]*\})?(?:\s*\|\s*@[a-zA-Z_][\w:]*(?:\([^)]*\))?(?:\s*\{[^}]*\})?)*)",
        stripped,
    )
    if match and ("|" in match.group(1) or ":" in match.group(1)):
        return match.group(1).strip()
    return None


def compact_fallback(text: str) -> tuple[str, str]:
    """Compress any general or short prompt into a dense compact directive."""
    cleaned = " ".join(text.strip().split())
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = FILLER_RE.sub("", cleaned).strip()
    core = cleaned or text.strip()
    spec = f"@exec({core[:80]})"
    prompt = f"Task: {core}. Be concise, direct, and omit filler."
    return spec, prompt


# ─── Core Optimization Engine ────────────────────────────────────

class PromptOptimizer:
    """
    The core optimization engine used by all plugins.

    Analyzes prompts, detects task types, transpiles to compact specs,
    and records everything for learning.
    """

    def __init__(self, db_path: str = ":memory:", deployment_id: str = "default", provider: str = ""):
        self.parser = CompactParser()
        self.transpiler = Transpiler()
        self.state = StateStore(db_path)
        self.deployment_id = deployment_id
        self.provider = provider
        self._stats = {"optimizations": 0, "tokens_saved": 0, "calls_optimized": 0}

    def optimize_system_prompt(self, system_prompt: str, user_message: str = "") -> dict:
        """
        Optimize a system prompt if possible.

        Returns dict with:
            - optimized_prompt: the compressed system prompt (or original if no match)
            - was_optimized: whether optimization was applied
            - original_tokens: estimated original token count
            - optimized_tokens: estimated optimized token count
            - savings: dict with tokens_saved, percent_saved
            - compact_spec: the detected compact spec (if any)
        """
        original_tokens = count_tokens(system_prompt) + count_tokens(user_message)

        # Try explicit @... spec first, then task-type detection
        detected_spec = extract_compact_spec(system_prompt) or extract_compact_spec(user_message)
        if not detected_spec:
            detected_spec = self._detect_task(system_prompt, user_message)

        if not detected_spec:
            return {
                "optimized_prompt": system_prompt,
                "was_optimized": False,
                "original_tokens": int(original_tokens),
                "optimized_tokens": int(original_tokens),
                "savings": {"tokens_saved": 0, "percent_saved": 0},
                "compact_spec": None,
            }

        # Transpile to optimized prompt
        ast = self.parser.parse(detected_spec)
        template = self.transpiler.transpile(ast)

        optimized_tokens = template.estimated_input_tokens
        tokens_saved = int(original_tokens - optimized_tokens)
        percent_saved = round(tokens_saved / max(original_tokens, 1) * 100, 1)

        self._stats["optimizations"] += 1
        if tokens_saved > 0:
            self._stats["tokens_saved"] += tokens_saved
            self._stats["calls_optimized"] += 1
        self.state.record_savings(
            self.deployment_id,
            detected_spec,
            int(original_tokens),
            int(optimized_tokens),
            provider=self.provider,
        )

        return {
            "optimized_prompt": template.system_prompt,
            "was_optimized": True,
            "original_tokens": int(original_tokens),
            "optimized_tokens": optimized_tokens,
            "savings": {"tokens_saved": tokens_saved, "percent_saved": percent_saved},
            "compact_spec": detected_spec,
        }

    def _build_user_result(self, original_tokens: float, spec: str, prompt: str, optimized_tokens: int) -> dict:
        tokens_saved = int(original_tokens - optimized_tokens)
        self._stats["optimizations"] += 1
        if tokens_saved > 0:
            self._stats["tokens_saved"] += tokens_saved
            self._stats["calls_optimized"] += 1
        self.state.record_savings(
            self.deployment_id,
            spec,
            int(original_tokens),
            int(optimized_tokens),
            provider=self.provider,
        )
        return {
            "optimized_message": prompt,
            "was_optimized": True,
            "original_tokens": int(original_tokens),
            "optimized_tokens": optimized_tokens,
            "savings": {
                "tokens_saved": tokens_saved,
                "percent_saved": round(tokens_saved / max(original_tokens, 1) * 100, 1),
            },
            "compact_spec": spec,
        }

    def optimize_user_message(self, message: str, always_optimize: bool = True) -> dict:
        """Optimize any user message (explicit @spec, detected task, or compact fallback)."""
        stripped = message.strip()
        if not stripped:
            return {
                "optimized_message": message,
                "was_optimized": False,
                "original_tokens": 0,
                "optimized_tokens": 0,
                "savings": {"tokens_saved": 0, "percent_saved": 0},
                "compact_spec": None,
            }

        original_tokens = count_tokens(stripped)

        # 1. Explicit @... compact spec
        detected_spec = extract_compact_spec(stripped)
        if detected_spec:
            ast = self.parser.parse(detected_spec)
            if ast.children:
                template = self.transpiler.transpile(ast)
                return self._build_user_result(
                    original_tokens, detected_spec, template.system_prompt, template.estimated_input_tokens
                )

        # 2. Task-pattern detection
        detected_spec = self._detect_task("", stripped)
        if detected_spec:
            ast = self.parser.parse(detected_spec)
            template = self.transpiler.transpile(ast)
            return self._build_user_result(
                original_tokens, detected_spec, template.system_prompt, template.estimated_input_tokens
            )

        # 3. Universal fallback for every other prompt (small or general)
        if not always_optimize:
            return {
                "optimized_message": message,
                "was_optimized": False,
                "original_tokens": int(original_tokens),
                "optimized_tokens": int(original_tokens),
                "savings": {"tokens_saved": 0, "percent_saved": 0},
                "compact_spec": None,
            }

        fallback_spec, fallback_prompt = compact_fallback(stripped)
        return self._build_user_result(
            original_tokens, fallback_spec, fallback_prompt, count_tokens(fallback_prompt)
        )

    def record_call(
        self,
        task_type: str,
        result: dict,
        response_text: str | None = None,
        expected_format: str | None = None,
    ) -> None:
        """Record an optimization call in the state store with real quality evaluation."""
        quality = 0.0
        if response_text is not None:
            eval_res = evaluate_response(response_text, expected_format=expected_format)
            quality = eval_res["quality_score"]

        record = OptimizationRecord(
            deployment_id=self.deployment_id,
            task_type=task_type,
            compact_spec=result.get("compact_spec") or "",
            generated_prompt=result.get("optimized_prompt", ""),
            input_tokens=result.get("original_tokens", 0),
            output_tokens=count_tokens(response_text) if response_text else 0,
            quality_score=quality,
            compression_ratio=result.get("savings", {}).get("percent_saved", 0) / 100 + 1,
            model_used="",
            latency_ms=0,
            success=result.get("was_optimized", False),
        )
        self.state.record_task_execution(task_type, record)

    def get_stats(self) -> dict:
        """Get optimization statistics including persisted daily/monthly totals."""
        summary = self.state.get_savings_summary(self.deployment_id)
        return {
            **self._stats,
            **summary,
            "learned_profiles": len(self.state.get_all_task_profiles()),
        }

    def get_savings_report(self, days: int = 30, months: int = 12) -> dict:
        """Get full summary, day-by-day, and monthly savings report."""
        return {
            "summary": self.state.get_savings_summary(self.deployment_id),
            "daily": self.state.get_daily_savings(days=days, deployment_id=self.deployment_id),
            "monthly": self.state.get_monthly_savings(months=months, deployment_id=self.deployment_id),
        }

    # ── Task Detection ────────────────────────────────────────────

    def _detect_task(self, system_prompt: str, user_message: str) -> str | None:
        """Detect what task the prompt is asking for and return a compact spec."""
        combined = (system_prompt + " " + user_message).lower()

        # Scoring: find the best matching pattern
        best_score = 0
        best_spec = None

        task_patterns = [
            # (keywords, spec, score_weight)
            ({"sentiment", "positive", "negative", "opinion", "feelings", "happy", "disappointed"},
             "@analyze:reviews | @sentiment:each | @format:json", 3),
            ({"summarize", "summary", "sum up", "tldr", "brief", "key points", "main findings"},
             "@analyze:document | @summarize:bullet | @format:markdown", 3),
            ({"extract", "entities", "named entities", "people", "organizations", "locations", "ner", "identify all"},
             "@extract:entities | @format:json", 3),
            ({"classify", "category", "categorize", "type of", "what kind"},
             "@classify | @format:json", 3),
            ({"code", "review", "bug", "improve", "refactor", "best practices", "issues"},
             "@code:review | @recommend:actions | @format:markdown", 3),
            ({"translate", "language", "spanish", "french", "german", "chinese", "japanese"},
             "@translate | @format:markdown", 3),
            ({"compare", "difference", "versus", "vs ", "similarities", "compare"},
             "@compare | @format:markdown", 2),
            ({"recommend", "suggestion", "suggest", "advice", "recommendations", "actionable"},
             "@recommend:actions | @format:markdown", 2),
            ({"score", "rate", "rating", "1-10", "out of 10", "satisfaction", "quality score"},
             "@score:satisfaction | @format:json", 2),
            ({"theme", "topic", "topic", "frequently mentioned"},
             "@themes:extract | @format:json", 2),
            ({"filter", "only keep", "remove", "exclude"},
             "@filter | @format:json", 2),
            ({"rank", "ranking", "top n", "best", "worst"},
             "@rank | @format:json", 2),
            ({"generate code", "write code", "function that", "implement"},
             "@code:generate | @format:markdown", 2),
            ({"explain", "explain what", "how does", "walk me through", "step by step"},
             "@explain | @format:markdown", 2),
            ({"json", "structured", "parseable"},
             "@format:json", 1),
            ({"table", "markdown table", "tabular"},
             "@format:table", 1),
        ]

        for keywords, spec, weight in task_patterns:
            matches = sum(1 for kw in keywords if kw in combined)
            if matches > 0:
                score = matches * weight
                if score > best_score:
                    best_score = score
                    best_spec = spec

        # Only return a spec if we're reasonably confident
        if best_score >= 3:
            return best_spec
        return None


# ─── Anthropic Plugin ────────────────────────────────────────────

class CompactAnthropic:
    """
    Drop-in replacement for the Anthropic Python client.

    Usage:
        from compactlang.plugin import CompactAnthropic
        client = CompactAnthropic(api_key="...")

        # Use exactly like the normal client
        msg = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=1024,
            system="You are a helpful assistant. Please analyze the following reviews carefully and provide a detailed sentiment analysis with themes and summary...",
            messages=[{"role": "user", "content": reviews_text}]
        )

    The system prompt is automatically optimized. Call stats to see savings.
    """

    def __init__(self, api_key: str = None, db_path: str = ":memory:",
                 deployment_id: str = "default", **kwargs):
        import anthropic
        self._client = anthropic.Anthropic(api_key=api_key, **kwargs)
        self._optimizer = PromptOptimizer(db_path, deployment_id)

    @property
    def messages(self):
        return CompactMessages(self._client.messages, self._optimizer)

    @property
    def beta(self):
        return self._client.beta  # pass through

    def get_stats(self) -> dict:
        return self._optimizer.get_stats()


class CompactMessages:
    """Wraps Anthropic Messages API to optimize prompts."""
    def __init__(self, messages_api, optimizer: PromptOptimizer):
        self._messages = messages_api
        self._optimizer = optimizer

    def create(self, **kwargs) -> Any:
        """Optimize the system prompt and user message before sending."""
        system_prompt = kwargs.get("system", "")
        messages = kwargs.get("messages", [])

        # Optimize system prompt
        user_content = ""
        if messages:
            last_msg = messages[-1]
            if isinstance(last_msg.get("content"), str):
                user_content = last_msg["content"]
            elif isinstance(last_msg.get("content"), list):
                user_content = " ".join(
                    part.get("text", "") for part in last_msg["content"]
                    if isinstance(part, dict)
                )

        opt_result = self._optimizer.optimize_system_prompt(system_prompt, user_content)

        if opt_result["was_optimized"]:
            kwargs["system"] = opt_result["optimized_prompt"]
            if kwargs.get("system") == "":
                kwargs.pop("system", None)

        # Record the optimization
        task_type = (opt_result.get("compact_spec") or "unknown").split("|")[0].strip()
        self._optimizer.record_call(task_type, opt_result)

        return self._messages.create(**kwargs)

    def stream(self, **kwargs):
        """Stream with optimization."""
        system_prompt = kwargs.get("system", "")
        messages = kwargs.get("messages", [])
        user_content = ""
        if messages:
            last_msg = messages[-1]
            if isinstance(last_msg.get("content"), str):
                user_content = last_msg["content"]

        opt_result = self._optimizer.optimize_system_prompt(system_prompt, user_content)
        if opt_result["was_optimized"]:
            kwargs["system"] = opt_result["optimized_prompt"]
        return self._messages.stream(**kwargs)


# ─── OpenAI Plugin ───────────────────────────────────────────────

class CompactOpenAI:
    """
    Drop-in replacement for the OpenAI Python client.

    Usage:
        from compactlang.plugin import CompactOpenAI
        client = CompactOpenAI(api_key="...")

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "Long verbose system prompt..."},
                {"role": "user", "content": "Long verbose user message..."}
            ]
        )
    """

    def __init__(self, api_key: str = None, db_path: str = ":memory:",
                 deployment_id: str = "default", **kwargs):
        try:
            import openai
        except ImportError:
            raise ImportError("openai package required. pip install openai")

        self._client = openai.OpenAI(api_key=api_key, **kwargs)
        self._optimizer = PromptOptimizer(db_path, deployment_id)

    @property
    def chat(self):
        return CompactChat(self._client.chat, self._optimizer)

    @property
    def completions(self):
        return self._client.completions  # pass through legacy

    def get_stats(self) -> dict:
        return self._optimizer.get_stats()


class CompactChat:
    """Wraps OpenAI Chat Completions API."""
    def __init__(self, chat_api, optimizer: PromptOptimizer):
        self._chat = chat_api
        self._optimizer = optimizer

    @property
    def completions(self):
        return CompactCompletions(self._chat.completions, self._optimizer)


class CompactCompletions:
    """Wraps OpenAI Chat Completions."""
    def __init__(self, completions_api, optimizer: PromptOptimizer):
        self._completions = completions_api
        self._optimizer = optimizer

    def create(self, **kwargs) -> Any:
        """Optimize system and user messages before sending."""
        messages = kwargs.get("messages", [])

        # Find and optimize system message
        system_prompt = ""
        user_content = ""
        for msg in messages:
            if msg.get("role") == "system":
                system_prompt = msg.get("content", "")
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    user_content = content

        opt_result = self._optimizer.optimize_system_prompt(system_prompt, user_content)

        if opt_result["was_optimized"] and system_prompt:
            # Replace the system message with optimized version
            new_messages = []
            for msg in messages:
                if msg.get("role") == "system":
                    new_messages.append({"role": "system", "content": opt_result["optimized_prompt"]})
                else:
                    new_messages.append(msg)
            kwargs["messages"] = new_messages

        # Also try to optimize the user message if it's instruction-heavy
        for i, msg in enumerate(kwargs.get("messages", [])):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str) and len(content) > 100:
                    user_opt = self._optimizer.optimize_user_message(content)
                    if user_opt["was_optimized"]:
                        kwargs["messages"][i] = {"role": "user", "content": user_opt["optimized_message"]}

        task_type = opt_result.get("compact_spec", "unknown").split("|")[0].strip()
        self._optimizer.record_call(task_type, opt_result)

        return self._completions.create(**kwargs)

    def stream(self, **kwargs):
        """Stream with optimization."""
        messages = kwargs.get("messages", [])
        system_prompt = ""
        user_content = ""
        for msg in messages:
            if msg.get("role") == "system":
                system_prompt = msg.get("content", "")
            if msg.get("role") == "user":
                c = msg.get("content", "")
                if isinstance(c, str):
                    user_content = c

        opt_result = self._optimizer.optimize_system_prompt(system_prompt, user_content)
        if opt_result["was_optimized"] and system_prompt:
            new_messages = []
            for msg in messages:
                if msg.get("role") == "system":
                    new_messages.append({"role": "system", "content": opt_result["optimized_prompt"]})
                else:
                    new_messages.append(msg)
            kwargs["messages"] = new_messages

        return self._completions.stream(**kwargs)


# ─── Decorator Pattern ───────────────────────────────────────────

def optimize(func: Callable = None, *, db_path: str = ":memory:",
             deployment_id: str = "decorator") -> Callable:
    """
    Decorator that optimizes prompts before they reach the LLM.

    Usage:
        @optimize
        def call_llm(prompt: str, **kwargs):
            return client.messages.create(
                model="claude-sonnet-5",
                max_tokens=1024,
                system=prompt,
                messages=[{"role": "user", "content": data}]
            )

        # Or with options:
        @optimize(db_path="my_project.db")
        def call_llm(prompt: str, **kwargs):
            ...
    """
    optimizer = PromptOptimizer(db_path, deployment_id)

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(prompt_or_system: str, user_data: str = "", *args, **kwargs):
            # Optimize the system prompt
            opt_result = optimizer.optimize_system_prompt(prompt_or_system, user_data)

            if opt_result["was_optimized"]:
                prompt_or_system = opt_result["optimized_prompt"]

            # Call the original function
            result = fn(prompt_or_system, user_data, *args, **kwargs)

            # Record
            task_type = opt_result.get("compact_spec", "unknown").split("|")[0].strip()
            optimizer.record_call(task_type, opt_result)

            # Attach stats to result if it's an Anthropic/OpenAI response
            if hasattr(result, "usage"):
                result._compactlm_stats = opt_result

            return result

        # Attach stats method
        wrapper.get_stats = optimizer.get_stats
        return wrapper

    if func is not None:
        return decorator(func)
    return decorator


# ─── Context Manager ─────────────────────────────────────────────

@contextmanager
def compact_context(db_path: str = ":memory:", deployment_id: str = "default"):
    """
    Context manager for compact optimization.

    Usage:
        with compact_context() as optimizer:
            result = optimizer.call(
                system_prompt="Please analyze...",
                user_message="Here are the reviews...",
                llm_fn=my_llm_function
            )

        # Check stats
        with compact_context(db_path="my_project.db") as optimizer:
            ...
        print(optimizer.get_stats())
    """
    optimizer = PromptOptimizer(db_path, deployment_id)
    yield optimizer


# ─── Generic Middleware ──────────────────────────────────────────

class CompactMiddleware:
    """
    Generic middleware that wraps any LLM call function.

    Usage:
        middleware = CompactMiddleware(db_path="my_project.db")

        def my_llm_call(system, messages, **kwargs):
            return client.messages.create(
                model="claude-sonnet-5",
                system=system,
                messages=messages,
                **kwargs
            )

        optimized_call = middleware.wrap(my_llm_call)

        # Use it exactly like your original function
        response = optimized_call(
            system="Please analyze these reviews...",
            messages=[{"role": "user", "content": reviews}]
        )

        print(middleware.get_stats())
    """

    def __init__(self, db_path: str = ":memory:", deployment_id: str = "default",
                 auto_optimize: bool = True):
        self.optimizer = PromptOptimizer(db_path, deployment_id)
        self.auto_optimize = auto_optimize
        self._original_fn = None

    def wrap(self, fn: Callable) -> Callable:
        """Wrap an LLM call function with optimization."""
        self._original_fn = fn

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not self.auto_optimize:
                return fn(*args, **kwargs)

            # Extract system prompt and messages
            system = kwargs.get("system", "")
            messages = kwargs.get("messages", [])

            # Get user content from messages
            user_content = ""
            for msg in messages:
                if msg.get("role") == "user":
                    c = msg.get("content", "")
                    if isinstance(c, str):
                        user_content = c
                    elif isinstance(c, list):
                        user_content = " ".join(
                            p.get("text", "") for p in c if isinstance(p, dict)
                        )

            # Optimize system prompt
            opt = self.optimizer.optimize_system_prompt(system, user_content)
            if opt["was_optimized"]:
                kwargs["system"] = opt["optimized_prompt"]

            # Optimize user messages that are instruction-heavy
            for i, msg in enumerate(kwargs.get("messages", [])):
                if msg.get("role") == "user":
                    c = msg.get("content", "")
                    if isinstance(c, str) and len(c) > 100:
                        u_opt = self.optimizer.optimize_user_message(c)
                        if u_opt["was_optimized"]:
                            kwargs["messages"][i] = {"role": "user", "content": u_opt["optimized_message"]}

            # Record
            task = opt.get("compact_spec", "unknown").split("|")[0].strip()
            self.optimizer.record_call(task, opt)

            return fn(*args, **kwargs)

        return wrapper

    def get_stats(self) -> dict:
        return self.optimizer.get_stats()

    def reset_stats(self) -> None:
        """Reset optimization statistics."""
        self.optimizer._stats = {"optimizations": 0, "tokens_saved": 0, "calls_optimized": 0}


# ─── LiteLLM Plugin ──────────────────────────────────────────────

class CompactLiteLLM:
    """
    Drop-in replacement for LiteLLM's completion() function.

    Usage:
        from compactlang.plugin import CompactLiteLLM
        import litellm

        compact_litellm = CompactLiteLLM()
        compact_litellm.patch()  # Monkey-patches litellm

        # Now all litellm calls are automatically optimized
        response = litellm.completion(
            model="anthropic/claude-sonnet-5",
            messages=[{"role": "system", "content": "Long prompt..."}, ...]
        )

        print(compact_litellm.get_stats())
    """

    def __init__(self, db_path: str = ":memory:", deployment_id: str = "default"):
        self.optimizer = PromptOptimizer(db_path, deployment_id)
        self._patched = False
        self._original_completion = None

    def patch(self) -> None:
        """Monkey-patch litellm to optimize all calls."""
        try:
            import litellm
        except ImportError:
            raise ImportError("litellm required. pip install litellm")

        if self._patched:
            return

        self._original_completion = litellm.completion
        self._patched = True

        def optimized_completion(*args, **kwargs):
            messages = kwargs.get("messages", [])

            # Find system message
            system_prompt = ""
            for msg in messages:
                if msg.get("role") == "system":
                    system_prompt = msg.get("content", "")

            # Optimize
            opt = self.optimizer.optimize_system_prompt(system_prompt)
            if opt["was_optimized"]:
                new_messages = []
                for msg in messages:
                    if msg.get("role") == "system":
                        new_messages.append({
                            "role": "system",
                            "content": opt["optimized_prompt"]
                        })
                    else:
                        new_messages.append(msg)
                kwargs["messages"] = new_messages

            task = opt.get("compact_spec", "unknown").split("|")[0].strip()
            self.optimizer.record_call(task, opt)

            return self._original_completion(*args, **kwargs)

        litellm.completion = optimized_completion

    def unpatch(self) -> None:
        """Remove the monkey-patch."""
        if self._patched and self._original_completion:
            import litellm
            litellm.completion = self._original_completion
            self._patched = False

    def get_stats(self) -> dict:
        return self.optimizer.get_stats()
