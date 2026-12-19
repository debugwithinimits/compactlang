"""
Execution Engine — the main runtime that orchestrates everything.
Takes compact language specs, uses persistent state, executes optimized prompts.
"""

from __future__ import annotations

import time
import hashlib
from typing import Any

from parser import CompactParser, ParseNode
from transpiler import Transpiler, PromptTemplate
from state import StateStore, TaskProfile, OptimizationRecord
from compressor import compress_data
from router import select_model


class ExecutionEngine:
    """
    The main runtime for the compact language system.

    Flow:
        1. Parse the compact spec into AST
        2. Check state for learned task profile
        3. Transpile AST → optimized prompt
           (using learned template if available)
        4. Send to LLM via callable
        5. Record result in state
        6. Update task profile

    Every execution makes the system smarter.
    """

    def __init__(self, state_store: StateStore | None = None) -> None:
        self.parser = CompactParser()
        self.transpiler = Transpiler()
        self.state = state_store or StateStore()

    def execute(
        self,
        spec: str,
        data: str = "",
        deployment_id: str = "default",
        llm_callback: callable | None = None,
        model: str | None = None,
        auto_route: bool = False,
        provider: str = "anthropic",
        compress_data_threshold: int = 0,
    ) -> dict[str, Any]:
        """
        Execute a compact language spec.

        Args:
            spec: The compact language specification string.
            data: The input data to process (e.g., document text, reviews).
            deployment_id: Which deployment this belongs to (for tracking).
            llm_callback: Function(prompt, model, **kwargs) -> (response_text, usage).
                          If None, returns the transpiled prompt for inspection.
            model: Override the model (otherwise uses deployment default or learned profile).

        Returns:
            dict with 'result', 'tokens_used', 'compression_ratio', 'quality', etc.
        """
        start_time = time.time()

        # 1. Parse
        try:
            ast = self.parser.parse(spec)
        except ValueError as e:
            return {"error": f"Parse error: {e}", "success": False}

        # 2. Determine task type (for learned profile lookup)
        task_type = self._infer_task_type(ast)

        # 3. Check for learned profile
        profile = self.state.get_task_profile(task_type)

        # 4. Transpile to optimized prompt
        template = self.transpiler.transpile(ast)

        # Apply learned optimizations if available
        if profile and profile.avg_quality > 0.8:
            # This task has been seen before with good quality
            # Use the learned template if we have one
            if profile.optimal_template:
                template.metadata["used_learned_template"] = True

        # Apply prompt-level optimizations
        template = self.transpiler.optimize_prompt(template)

        # Optional data compression for large payloads
        if compress_data_threshold > 0 and len(data) > compress_data_threshold:
            data, comp_meta = compress_data(data, max_chars=compress_data_threshold)
            template.metadata["data_compression"] = comp_meta

        # Override model if specified, auto-routed, or from learned best model
        if auto_route and not model:
            effective_model, route_reason = select_model(
                spec=spec, data=data, profile=profile, provider=provider, explicit_model=model
            )
            template.metadata["route_reason"] = route_reason
        else:
            effective_model = model or (profile.best_model if profile and profile.best_model else None)

        # 5. If no LLM callback, return the transpiled prompt
        if llm_callback is None:
            latency = int((time.time() - start_time) * 1000)
            return {
                "success": True,
                "spec": spec,
                "task_type": task_type,
                "transpiled_prompt": template.system_prompt,
                "user_prompt_template": template.user_prompt,
                "output_schema": template.output_schema,
                "estimated_input_tokens": template.estimated_input_tokens,
                "metadata": template.metadata,
                "latency_ms": latency,
                "note": "No LLM callback provided — returning transpiled prompt only.",
            }

        # 6. Execute with LLM
        full_prompt = f"System: {template.system_prompt}\n\nUser: {template.user_prompt.replace('{DATA}', data)}"

        try:
            response_text, usage = llm_callback(
                prompt=full_prompt,
                system_prompt=template.system_prompt,
                user_data=data,
                model=effective_model,
                temperature=template.temperature,
                max_tokens=template.max_tokens,
            )
            latency = int((time.time() - start_time) * 1000)
            success = True
            error_msg = ""
        except Exception as e:
            response_text = ""
            usage = {"input_tokens": 0, "output_tokens": 0}
            latency = int((time.time() - start_time) * 1000)
            success = False
            error_msg = str(e)

        # 7. Calculate metrics
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        total_tokens = input_tokens + output_tokens

        # Compression ratio: how much smaller the instructions are vs a "natural" prompt
        natural_prompt_estimate = self._estimate_natural_prompt_tokens(ast)
        compression_ratio = round(
            natural_prompt_estimate / max(template.estimated_input_tokens, 1), 2
        )

        # Quality score (basic heuristic — can be enhanced with eval)
        quality_score = self._estimate_quality(response_text, template, success)

        # 8. Record in state
        record = OptimizationRecord(
            deployment_id=deployment_id,
            task_type=task_type,
            compact_spec=spec,
            generated_prompt=template.system_prompt,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            quality_score=quality_score,
            compression_ratio=compression_ratio,
            model_used=effective_model or "default",
            latency_ms=latency,
            template_key=task_type,
            success=success,
            error_message=error_msg,
        )

        self.state.record_task_execution(task_type, record)
        self.state.update_deployment_activity(deployment_id)

        # 9. Update transpiler's templates from feedback
        if success and quality_score > 0.8:
            self.transpiler.register_from_feedback(
                operation=task_type,
                template=template.system_prompt,
                quality_score=quality_score,
            )

        return {
            "success": success,
            "result": response_text,
            "task_type": task_type,
            "model": effective_model,
            "tokens": {
                "input": input_tokens,
                "output": output_tokens,
                "total": total_tokens,
            },
            "compression_ratio": compression_ratio,
            "quality_score": round(quality_score, 2),
            "latency_ms": latency,
            "used_learned_profile": bool(profile and profile.avg_quality > 0.8),
            "error": error_msg if error_msg else None,
        }

    def execute_batch(
        self,
        specs: list[dict[str, Any]],
        deployment_id: str = "default",
        llm_callback: callable | None = None,
    ) -> list[dict[str, Any]]:
        """
        Execute multiple specs efficiently.

        Each spec dict should have:
          - spec: compact language string
          - data: input data
          - model: (optional) model override
        """
        results = []
        for item in specs:
            result = self.execute(
                spec=item["spec"],
                data=item.get("data", ""),
                deployment_id=deployment_id,
                llm_callback=llm_callback,
                model=item.get("model"),
            )
            results.append(result)
        return results

    def _infer_task_type(self, ast: ParseNode) -> str:
        """
        Determine the task type from the AST.
        Used to look up learned profiles.
        """
        operations = []
        for child in ast.children:
            if child.type.value == "operation":
                operations.append(child.name)

        if not operations:
            return "unknown"

        # Primary operation defines the task type
        primary = operations[0]

        # For composite operations, use a composite key
        if len(operations) > 1:
            # e.g., "sentiment:each+rank+take"
            return "+".join(operations[:3])

        return primary

    def _estimate_natural_prompt_tokens(self, ast: ParseNode) -> int:
        """
        Estimate how many tokens a natural-language version of this spec
        would take. Used to calculate compression ratio.
        """
        operations = []
        for child in ast.children:
            if child.type.value == "operation":
                operations.append(child.name)

        # Rough estimate: each operation takes ~50-100 tokens in natural language
        base = 50  # system prompt overhead
        per_op = 80  # avg tokens per operation in natural language
        return base + (len(operations) * per_op)

    def _estimate_quality(self, response: str, template: PromptTemplate,
                          success: bool) -> float:
        """
        Estimate output quality (0.0 to 1.0).

        Basic heuristic that can be replaced with:
        - LLM-as-judge evaluation
        - Schema validation (does output match expected format?)
        - Human feedback signals
        """
        if not success:
            return 0.0

        if not response or not response.strip():
            return 0.1

        score = 0.5  # base

        # Structured output bonus
        if template.output_schema:
            score += 0.15

        # Not too long (dense = good)
        token_estimate = len(response) // 4
        if token_estimate < 500:
            score += 0.1
        elif token_estimate < 1000:
            score += 0.05

        # Has JSON structure
        if "{" in response and "}" in response:
            score += 0.1

        # No excessive preamble
        preamble_phrases = [
            "I'd be happy to", "Sure!", "Great question",
            "Of course!", "Let me", "I can help",
        ]
        has_preamble = any(response.lower().startswith(p.lower()) for p in preamble_phrases)
        if not has_preamble:
            score += 0.1

        # No excessive postamble
        postamble_phrases = [
            "Hope this helps!", "Let me know if", "Is there anything else",
            "Feel free to",
        ]
        has_postamble = any(p.lower() in response.lower()[-200:] for p in postamble_phrases)
        if not has_postamble:
            score += 0.05

        return min(score, 1.0)

    def get_stats(self, deployment_id: str = "default") -> dict[str, Any]:
        """Get stats for a deployment."""
        return self.state.get_deployment_usage(deployment_id)

    def get_history(self, deployment_id: str = "default",
                    limit: int = 20) -> list[OptimizationRecord]:
        """Get recent optimization history."""
        return self.state.get_optimization_history(deployment_id, limit)

    def get_learned_tasks(self) -> list[TaskProfile]:
        """Get all learned task profiles."""
        return self.state.get_all_task_profiles()

    def get_system_stats(self) -> dict[str, Any]:
        """Get overall system statistics."""
        return self.state.get_system_stats()
