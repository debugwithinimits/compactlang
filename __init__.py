"""
compactlang — A compact intermediate language for LLM communication.
Transpiles minimal symbolic specs into optimized LLM prompts.
Includes a persistent state layer that learns and improves over time.
"""

from .parser import CompactParser, ParseNode
from .transpiler import Transpiler
from .state import StateStore
from .engine import ExecutionEngine
from .plugin import (
    PromptOptimizer,
    CompactAnthropic,
    CompactOpenAI,
    CompactLiteLLM,
    CompactMiddleware,
    optimize,
    compact_context,
)

__version__ = "0.1.0"
__all__ = [
    "CompactParser", "ParseNode", "Transpiler",
    "StateStore", "ExecutionEngine",
    "PromptOptimizer",
    "CompactAnthropic", "CompactOpenAI", "CompactLiteLLM",
    "CompactMiddleware",
    "optimize", "compact_context",
]
