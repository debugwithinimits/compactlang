"""
Transpiler — converts compact language AST into optimized LLM prompts.
Each operation maps to a dense, structured prompt fragment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from parser import ParseNode, NodeType
from tokenizer import count_tokens


@dataclass
class PromptTemplate:
    """A generated prompt template with metadata."""
    system_prompt: str
    user_prompt: str
    output_schema: dict[str, Any] | None = None
    temperature: float = 0.3
    max_tokens: int | None = None
    estimated_input_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


# ─── Operation Definitions ───────────────────────────────────────
# Each operation knows how to transpile itself into prompt fragments.
# This is the "compiler knowledge base" — it improves over time.

OPERATION_TEMPLATES: dict[str, str] = {
    # Analysis operations
    "analyze": "Analyze the input data.",
    "analyze:reviews": "Analyze the following reviews for sentiment, themes, and quality.",
    "analyze:document": "Analyze the document for key topics, entities, and structure.",

    # Sentiment
    "sentiment:each": "For each item, classify sentiment as positive/negative/neutral with a confidence score (0.0-1.0).",

    # Extraction
    "extract:entities": "Extract all named entities (people, organizations, locations, dates, products).",
    "extract:data": "Extract structured data from the input.",

    # Summarization
    "summarize:each": "Summarize each item in one concise sentence.",
    "summarize:bullet": "Summarize the content as bullet points. Max 5 bullets.",
    "summarize:1sentence": "Provide a one-sentence summary.",
    "summarize:2sentence": "Provide a two-sentence summary.",
    "summarize:paragraph": "Provide a concise paragraph summary.",

    # Scoring
    "score:satisfaction": "Rate overall satisfaction on a scale of 1-10 with justification.",
    "score:quality": "Rate the quality of the input on a scale of 1-10.",

    # Recommendations
    "recommend": "Provide actionable recommendations based on the analysis.",
    "recommend:actions": "Provide 3-5 specific, actionable recommendations.",

    # Themes
    "themes:extract": "Extract the main themes or topics mentioned in the content.",
    "themes:top": "Extract the top N most frequently mentioned themes.",

    # Filtering / transformation
    "filter": "Filter items based on the given criteria.",
    "rank": "Rank items by the specified field.",
    "sort": "Sort items by the specified field.",

    # Code operations
    "code:generate": "Generate clean, well-commented code.",
    "code:review": "Review the code for bugs, performance issues, and best practices.",
    "code:explain": "Explain what the code does, step by step.",

    # Classification
    "classify": "Classify the input into the appropriate category.",

    # Comparison
    "compare": "Compare the items and highlight key differences and similarities.",

    # Translation
    "translate": "Translate the content.",

    # Formatting
    "format:json": "Return output as valid JSON only. No explanations, no preamble.",
    "format:markdown": "Return output formatted as clean Markdown.",
    "format:csv": "Return output as CSV.",
    "format:table": "Return output as a Markdown table.",
}

COMPACT_OPERATION_TEMPLATES: dict[str, str] = {
    "analyze": "analyze input",
    "analyze:reviews": "analyze reviews (sentiment, themes, quality)",
    "analyze:document": "analyze doc (topics, entities, structure)",
    "sentiment:each": "sentiment/item: positive|negative|neutral + score(0-1)",
    "extract:entities": "extract entities (person, org, loc, date, product)",
    "extract:data": "extract structured data",
    "summarize:each": "1-sentence summary/item",
    "summarize:bullet": "max 5 bullet summary",
    "summarize:1sentence": "1-sentence summary",
    "summarize:2sentence": "2-sentence summary",
    "summarize:paragraph": "1-paragraph summary",
    "score:satisfaction": "satisfaction 1-10 + reason",
    "score:quality": "quality 1-10",
    "recommend": "actionable recommendations",
    "recommend:actions": "3-5 actionable recommendations",
    "themes:extract": "extract themes",
    "themes:top": "top N themes",
    "filter": "filter by criteria",
    "rank": "rank by field",
    "sort": "sort by field",
    "code:generate": "write clean code",
    "code:review": "review bugs/perf/best-practices",
    "code:explain": "explain code step-by-step",
    "classify": "classify category",
    "compare": "compare diffs & similarities",
    "translate": "translate",
}


class Transpiler:
    """
    Converts a compact language AST into optimized LLM prompts.

    Design principles:
    1. Every token in the generated prompt must carry information
    2. Structure replaces explanation (schemas over prose descriptions)
    3. Operations compose — context flows through pipes
    4. Output format is declared, not requested politely
    """

    def __init__(self) -> None:
        self.templates = dict(OPERATION_TEMPLATES)

    def transpile(self, root: ParseNode, context: dict[str, Any] | None = None, compact: bool = False) -> PromptTemplate:
        """Convert AST to an optimized prompt template."""
        context = context or {}
        operations: list[str] = []
        output_format = "text"
        schema = None
        takes: dict[str, str] = {}
        temperature = 0.3
        max_tokens = None

        for child in root.children:
            if child.type == NodeType.OPERATION:
                name = child.name

                # Capture output format
                if name == "format:json":
                    output_format = "json"
                    continue
                if name == "format:markdown":
                    output_format = "markdown"
                    continue
                if name == "format:csv":
                    output_format = "csv"
                    continue

                # Capture schema definitions
                if name.startswith("schema"):
                    schema = self._build_schema_prompt(child)
                    continue

                # Handle @take:n -> label (named captures)
                if name.startswith("take"):
                    # Check if next sibling is an assignment
                    continue

                # Handle rank with named output
                if name == "rank":
                    desc = child.args.get("direction", "desc")
                    field = child.args.get("field", child.args.get("_arg0", ""))
                    direction = "descending" if desc == "desc" else "ascending"
                    operations.append(f"Rank items by '{field}' ({direction}).")
                    continue

                # Look up template
                template_map = COMPACT_OPERATION_TEMPLATES if compact else self.templates
                template = template_map.get(name)
                if template:
                    # Augment with args
                    if child.args:
                        arg_str = ", ".join(
                            f"{k}={v}" for k, v in child.args.items()
                            if not k.startswith("_")
                        )
                        if arg_str:
                            template += f" ({arg_str})" if compact else f" Parameters: {arg_str}."
                    operations.append(template)
                else:
                    operations.append(name if compact else f"Perform operation: {name}.")

            elif child.type == NodeType.PIPE:
                # Pipe indicates a chain — add transition language
                operations.append("[Then,]")

            elif child.type == NodeType.SCHEMA:
                schema = self._build_schema_prompt(child)

        # ── Build the optimized prompt ──────────────────────────────

        if compact:
            op_str = "; ".join(op.replace("[Then,]", "").strip() for op in operations if op.replace("[Then,]", "").strip())
            fmt_map = {"json": "JSON only", "markdown": "Start with a ## Markdown heading and bullet points", "csv": "CSV w/ headers", "text": "concise"}
            parts = [f"Tasks: {op_str}."] if op_str else []
            if schema:
                compact_schema = " ".join(schema.split()) if isinstance(schema, str) else ", ".join(f"{k}:{v}" for k, v in schema.items())
                parts.append(f"Schema: {compact_schema}.")
            parts.append(f"Output: {fmt_map.get(output_format, 'concise')}.")
            system_prompt = " ".join(parts)
        else:
            system_parts = ["You are a precise data processing assistant."]

            if schema:
                system_parts.append(f"Output schema:\n{schema}")

            # Combine operations into dense instructions
            if len(operations) == 1:
                system_parts.append(operations[0])
            else:
                system_parts.append("Perform the following operations in order:")
                for i, op in enumerate(operations, 1):
                    clean_op = op.replace("[Then,]", "").strip()
                    if clean_op:
                        system_parts.append(f"  {i}. {clean_op}")

            # Output format instruction
            format_instructions = {
                "json": "Return ONLY valid JSON. No explanations, no markdown code blocks, no preamble.",
                "markdown": "Return formatted Markdown.",
                "csv": "Return plain CSV with headers.",
                "text": "Be concise. No unnecessary preamble or postamble.",
            }
            system_parts.append(format_instructions.get(output_format, format_instructions["text"]))

            system_prompt = "\n".join(system_parts)

        # User prompt — just the data, no explanation
        data_placeholder = "{DATA}"
        user_prompt = f"{data_placeholder}"

        estimated = count_tokens(system_prompt)

        return PromptTemplate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            output_schema=schema,
            temperature=temperature,
            max_tokens=max_tokens,
            estimated_input_tokens=estimated,
            metadata={
                "output_format": output_format,
                "operation_count": len(operations),
                "has_schema": schema is not None,
            }
        )

    def _build_schema_prompt(self, node: ParseNode) -> str | None:
        """Build a compact schema description for the prompt."""
        fields = node.args.get("fields", {})
        if not fields:
            return None

        lines = ["{"]
        for field_name, field_type in fields.items():
            lines.append(f"  {field_name}: {field_type}")
        lines.append("}")
        return "\n".join(lines)

    def optimize_prompt(self, template: PromptTemplate) -> PromptTemplate:
        """Apply additional optimization passes to a prompt template."""
        # Strip redundant phrases
        replacements = {
            " in order to ": " to ",
            " due to the fact that ": " because ",
            " at this point in time ": " now ",
            " in the event that ": " if ",
            " with regard to ": " regarding ",
            " in order to ": " to ",
        }
        optimized_system = template.system_prompt
        for old, new in replacements.items():
            optimized_system = optimized_system.replace(old, new)

        template.system_prompt = optimized_system
        return template

    def register_template(self, name: str, template: str) -> None:
        """Register a custom operation template."""
        self.templates[name] = template

    def register_from_feedback(self, operation: str, template: str, quality_score: float) -> None:
        """
        Learn a better template from execution feedback.
        If the new template scores higher, replace the existing one.
        """
        current = self.templates.get(operation, "")
        # Store both versions — system can compare later
        self.templates[f"{operation}_learned"] = template

        # If we have quality data, promote the better one
        if quality_score > 0.9:  # threshold: replace if very good
            self.templates[operation] = template
