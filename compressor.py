"""Data-token compression and conversation sliding-window memory management."""

from __future__ import annotations

import re
from typing import Any


def compress_data(text: str, max_chars: int = 8000, keep_ratio: float = 0.65) -> tuple[str, dict[str, Any]]:
    """
    Compress input data while preserving high-signal sentences and structure.

    Uses LLMLingua if installed; otherwise falls back to fast, deterministic
    extractive compression (whitespace normalization, duplicate-line removal,
    and information-density sentence scoring).
    """
    if not text:
        return text, {"compressed": False, "original_chars": 0, "compressed_chars": 0}

    original_chars = len(text)

    # Optional LLMLingua integration if available
    try:
        from llmlingua import PromptCompressor  # type: ignore
        compressor = PromptCompressor()
        res = compressor.compress_prompt(text, rate=keep_ratio)
        compressed = res.get("compressed_prompt", text)
        return compressed, {
            "compressed": True,
            "method": "llmlingua",
            "original_chars": original_chars,
            "compressed_chars": len(compressed),
        }
    except Exception:
        pass

    # Normalize blank lines & trailing spaces, deduplicate repeated lines
    seen_lines: set[str] = set()
    cleaned_lines: list[str] = []
    for raw in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw.strip())
        if not line:
            continue
        key = line.lower()
        if len(line) > 25 and key in seen_lines:
            continue
        seen_lines.add(key)
        cleaned_lines.append(line)

    normalized = "\n".join(cleaned_lines)
    if len(normalized) <= max_chars:
        return normalized, {
            "compressed": len(normalized) < original_chars,
            "method": "normalize",
            "original_chars": original_chars,
            "compressed_chars": len(normalized),
        }

    # Extractive sentence/line selection preserving original order
    units = re.split(r"(?<=[.!?])\s+|\n+", normalized)
    target_count = max(3, int(len(units) * keep_ratio))

    def score_unit(idx: int, unit: str) -> float:
        # Boost first/last units, numbers, capitalized entities, and medium-length lines
        pos_boost = 1.5 if idx < 2 or idx >= len(units) - 2 else 1.0
        digits = len(re.findall(r"\d+", unit)) * 0.4
        caps = len(re.findall(r"\b[A-Z][a-z]{2,}\b", unit)) * 0.25
        length_score = min(len(unit.split()), 30) / 10.0
        return (length_score + digits + caps) * pos_boost

    ranked = sorted(range(len(units)), key=lambda i: score_unit(i, units[i]), reverse=True)
    selected = sorted(ranked[:target_count])
    compressed = "\n".join(units[i] for i in selected)

    return compressed, {
        "compressed": True,
        "method": "extractive",
        "original_chars": original_chars,
        "compressed_chars": len(compressed),
    }


def trim_conversation(
    messages: list[dict[str, Any]],
    max_messages: int = 12,
    max_tokens: int = 6000,
) -> list[dict[str, Any]]:
    """
    Sliding-window conversation memory manager.

    Always preserves leading system messages and the most recent turns,
    dropping oldest non-system turns until within max_messages and max_tokens.
    """
    if not messages:
        return messages

    def est_tokens(msg: dict[str, Any]) -> int:
        content = msg.get("content", "")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        return max(1, len(str(content)) // 4)

    system_msgs = [m for m in messages if m.get("role") == "system"]
    other_msgs = [m for m in messages if m.get("role") != "system"]

    # Keep within max_messages
    allowed_other = max(1, max_messages - len(system_msgs))
    if len(other_msgs) > allowed_other:
        other_msgs = other_msgs[-allowed_other:]

    # Keep within max_tokens (always keep at least the latest message)
    sys_tokens = sum(est_tokens(m) for m in system_msgs)
    kept_reversed: list[dict[str, Any]] = []
    running = sys_tokens
    for m in reversed(other_msgs):
        t = est_tokens(m)
        if kept_reversed and running + t > max_tokens:
            break
        kept_reversed.append(m)
        running += t

    return system_msgs + list(reversed(kept_reversed))
