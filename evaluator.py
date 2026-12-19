"""Objective quality & compliance evaluators for CompactLM experiments."""

from __future__ import annotations

import json
import re
from typing import Any


def _strip_json_fences(text: str) -> tuple[str, bool]:
    """Strip markdown ```json ... ``` fences or extract outer JSON object/array."""
    stripped = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip(), True
    # Fallback: extract first {...} or [...] block if surrounded by prose
    obj_match = re.search(r"(\{.*\}|\[.*\])", stripped, re.DOTALL)
    if obj_match and obj_match.group(1) != stripped:
        return obj_match.group(1).strip(), True
    return stripped, False


def _token_f1(prediction: str, reference: str) -> float:
    pred_tokens = re.findall(r"\w+", prediction.lower())
    ref_tokens = re.findall(r"\w+", reference.lower())
    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0
    common: dict[str, int] = {}
    for t in ref_tokens:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in pred_tokens:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_tokens)
    rec = overlap / len(ref_tokens)
    return round(2 * prec * rec / (prec + rec), 4)


def evaluate_response(
    response_text: str,
    expected_format: str | None = None,
    schema: dict[str, Any] | None = None,
    reference: str | None = None,
    expected_keywords: list[str] | None = None,
) -> dict[str, Any]:
    """
    Compute objective quality metrics for an LLM output.

    Returns dict with:
        - quality_score: float in [0.0, 1.0]
        - format_valid: bool
        - schema_coverage: float in [0.0, 1.0]
        - task_score: float in [0.0, 1.0]
    """
    text = (response_text or "").strip()
    if not text:
        return {"quality_score": 0.0, "format_valid": False, "schema_coverage": 0.0, "task_score": 0.0}

    format_score = 1.0
    format_valid = True
    schema_coverage = 1.0
    parsed_json: Any = None

    if expected_format == "json":
        cleaned, had_fence = _strip_json_fences(text)
        try:
            parsed_json = json.loads(cleaned)
            format_score = 0.85 if had_fence else 1.0
        except Exception:
            format_valid = False
            format_score = 0.0
    elif expected_format == "markdown":
        has_md = bool(re.search(r"(^#+\s|^[-*]\s|```|\|.+\|)", text, re.MULTILINE))
        format_valid = has_md
        format_score = 1.0 if has_md else 0.6

    if schema and isinstance(schema, dict):
        expected_keys = list(schema.keys())
        if isinstance(parsed_json, dict) and expected_keys:
            present = sum(1 for k in expected_keys if k in parsed_json)
            schema_coverage = present / len(expected_keys)
        elif expected_keys:
            schema_coverage = 0.0

    task_scores: list[float] = []
    if reference is not None:
        task_scores.append(_token_f1(text, reference))
    if expected_keywords:
        lower = text.lower()
        hits = sum(1 for kw in expected_keywords if kw.lower() in lower)
        task_scores.append(hits / len(expected_keywords))

    task_score = sum(task_scores) / len(task_scores) if task_scores else (1.0 if format_valid else 0.3)

    if schema:
        overall = 0.4 * format_score + 0.3 * schema_coverage + 0.3 * task_score
    else:
        overall = 0.5 * format_score + 0.5 * task_score

    return {
        "quality_score": round(max(0.0, min(1.0, overall)), 4),
        "format_valid": format_valid,
        "schema_coverage": round(schema_coverage, 4),
        "task_score": round(task_score, 4),
    }
