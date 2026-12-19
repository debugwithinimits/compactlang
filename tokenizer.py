"""Exact token counting using tiktoken (with deterministic fallback)."""

from __future__ import annotations

import functools
import re


@functools.lru_cache(maxsize=4)
def _get_encoding(model: str = "gpt-4o"):
    try:
        import tiktoken
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Return exact token count via tiktoken, or regex-based estimate if unavailable."""
    if not text:
        return 0
    enc = _get_encoding(model)
    if enc is not None:
        return len(enc.encode(text))
    # Deterministic subword-like fallback when tiktoken is not installed
    pieces = re.findall(r"\w+|[^\w\s]", text)
    return max(1, int(len(pieces) * 1.15))
