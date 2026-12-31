"""Tool-use protocol (M15.6).

Framework for the model to request and receive results from external tools:
calculator, code execution, web search, file operations, etc.
"""

from .protocol import (
    Tool,
    ToolCall,
    ToolError,
    ToolExecutor,
    ToolRegistry,
    ToolResult,
    make_calculator_tool,
    parse_arguments,
    safe_arithmetic,
)

__all__ = [
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolExecutor",
    "ToolRegistry",
    "ToolResult",
    "make_calculator_tool",
    "parse_arguments",
    "safe_arithmetic",
]
