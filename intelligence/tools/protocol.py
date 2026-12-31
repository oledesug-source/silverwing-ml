"""Tool-use protocol (SW-R08H hardened).

Provides a structured way for the model to:

1. **Register** tools with explicit, typed parameter schemas.
2. **Parse** tool calls from model output (``<tool:name>args</tool>``).
3. **Execute** calls after strict validation, and feed results back.

Security model
--------------
Model output is untrusted. Therefore:

* Tool names must match ``[A-Za-z_][A-Za-z0-9_]{0,63}`` (no Unicode/punctuation).
* Arguments are a JSON object (preferred; nested values allowed) or a single
  legacy ``name=value`` pair. Comma-separated ``k=v`` lists are *not* split.
* Every argument must be declared, typed and within size limits. Unknown or
  missing parameters are rejected before the tool function runs.
* Nothing in this module calls ``eval`` or ``exec``. The bundled calculator
  parses expressions with :mod:`ast` against an explicit allowlist.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable

TOOL_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
TOOL_CALL_PATTERN = re.compile(r"<tool:([A-Za-z_][A-Za-z0-9_]{0,63})>(.*?)</tool>", re.DOTALL)
IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

MAX_ARGUMENT_CHARS = 4096      # raw argument text per call
MAX_JSON_DEPTH = 8             # nesting depth of JSON arguments
MAX_STRING_CHARS = 2048        # any single string value
MAX_PARAMETERS = 16            # parameters per call
MAX_OUTPUT_CHARS = 4000        # tool output returned to the model

PARAM_TYPES = ("string", "integer", "number", "boolean", "array", "object")


class ToolError(ValueError):
    """Raised for invalid tool names, arguments or schemas."""


def _check_name(name: str) -> None:
    if not TOOL_NAME_PATTERN.match(name or ""):
        raise ToolError(f"invalid tool name: {name!r}")


def _json_depth(value: Any, depth: int = 0) -> int:
    if isinstance(value, dict):
        return max([depth + 1] + [_json_depth(v, depth + 1) for v in value.values()])
    if isinstance(value, list):
        return max([depth + 1] + [_json_depth(v, depth + 1) for v in value])
    return depth


def _check_limits(value: Any) -> None:
    if isinstance(value, str) and len(value) > MAX_STRING_CHARS:
        raise ToolError(f"string argument exceeds {MAX_STRING_CHARS} characters")
    if isinstance(value, dict):
        for v in value.values():
            _check_limits(v)
    elif isinstance(value, list):
        for v in value:
            _check_limits(v)


@dataclass
class Tool:
    """A registered tool with its metadata, typed schema and function.

    ``parameters`` holds human-readable descriptions (used in the prompt).
    ``param_types`` maps each accepted parameter to a type from
    :data:`PARAM_TYPES` (default ``string``). ``required`` lists mandatory names.
    """

    name: str
    description: str
    parameters: dict[str, str] = field(default_factory=dict)
    fn: Callable[..., Any] | None = None
    param_types: dict[str, str] = field(default_factory=dict)
    required: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_name(self.name)
        for pname, ptype in self.param_types.items():
            if not IDENTIFIER_PATTERN.match(pname):
                raise ToolError(f"invalid parameter name: {pname!r}")
            if ptype not in PARAM_TYPES:
                raise ToolError(f"unsupported parameter type {ptype!r} for {pname!r}")
        if len(self.parameters) > MAX_PARAMETERS:
            raise ToolError("too many parameters declared")
        unknown = set(self.required) - set(self.declared_names)
        if unknown:
            raise ToolError(f"required parameters not declared: {sorted(unknown)}")

    @property
    def declared_names(self) -> set[str]:
        return set(self.parameters) | set(self.param_types)

    def type_of(self, name: str) -> str:
        return self.param_types.get(name, "string")

    def to_prompt(self) -> str:
        """Render tool description for inclusion in the system prompt."""
        params = ", ".join(
            f"{k}: {v}" for k, v in self.parameters.items()
        ) if self.parameters else "none"
        return f"- {self.name}: {self.description}\n  Parameters: {params}"

    def validate_arguments(self, args: dict[str, Any]) -> dict[str, Any]:
        """Check names, presence and types; return coerced arguments."""
        if len(args) > MAX_PARAMETERS:
            raise ToolError(f"too many arguments (max {MAX_PARAMETERS})")
        declared = self.declared_names
        unexpected = sorted(set(args) - declared)
        if unexpected:
            raise ToolError(f"unexpected parameter(s) for {self.name}: {unexpected}")
        missing = [r for r in self.required if r not in args]
        if missing:
            raise ToolError(f"missing required parameter(s) for {self.name}: {missing}")
        coerced: dict[str, Any] = {}
        for key, value in args.items():
            coerced[key] = _coerce(key, value, self.type_of(key))
        return coerced


def _coerce(name: str, value: Any, ptype: str) -> Any:
    if ptype == "string":
        if not isinstance(value, str):
            raise ToolError(f"parameter {name!r} must be a string")
        return value
    if ptype == "integer":
        if isinstance(value, bool):
            raise ToolError(f"parameter {name!r} must be an integer")
        if isinstance(value, int):
            return value
        if isinstance(value, str) and re.fullmatch(r"-?\d{1,18}", value.strip()):
            return int(value.strip())
        raise ToolError(f"parameter {name!r} must be an integer")
    if ptype == "number":
        if isinstance(value, bool):
            raise ToolError(f"parameter {name!r} must be a number")
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError as exc:
                raise ToolError(f"parameter {name!r} must be a number") from exc
        raise ToolError(f"parameter {name!r} must be a number")
    if ptype == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"
        raise ToolError(f"parameter {name!r} must be a boolean")
    if ptype == "array":
        if not isinstance(value, list):
            raise ToolError(f"parameter {name!r} must be an array")
        return value
    if ptype == "object":
        if not isinstance(value, dict):
            raise ToolError(f"parameter {name!r} must be an object")
        return value
    raise ToolError(f"unsupported type {ptype!r}")  # pragma: no cover - guarded at init


def parse_arguments(raw: str) -> dict[str, Any]:
    """Parse the body of a tool call into an argument mapping.

    * ``{...}`` — a JSON object (nested objects/lists allowed).
    * ``name=value`` — exactly one legacy pair; ``value`` may contain commas.
    * anything else — positional text, returned under ``"input"``.
    """
    if len(raw) > MAX_ARGUMENT_CHARS:
        raise ToolError(f"arguments exceed {MAX_ARGUMENT_CHARS} characters")
    text = raw.strip()
    if not text:
        return {}
    if text[0] in "[\"" or text in ("true", "false", "null"):
        raise ToolError("arguments must be a JSON object or a single name=value pair")
    if text.startswith("{"):
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ToolError(f"invalid JSON arguments: {exc.msg}") from exc
        if not isinstance(value, dict):
            raise ToolError("JSON arguments must be an object")
        if _json_depth(value) > MAX_JSON_DEPTH:
            raise ToolError(f"JSON arguments nested deeper than {MAX_JSON_DEPTH}")
        _check_limits(value)
        return value
    if "=" in text:
        name, value = text.split("=", 1)
        name = name.strip()
        if IDENTIFIER_PATTERN.match(name):
            return {name: value.strip()}
    return {"input": text}


@dataclass
class ToolCall:
    """A parsed tool call from model output."""

    tool_name: str
    arguments: str
    raw_text: str = ""

    @property
    def args_dict(self) -> dict[str, Any]:
        """Parsed arguments (see :func:`parse_arguments`). Raises ToolError."""
        return parse_arguments(self.arguments)


@dataclass
class ToolResult:
    """Result of executing a tool call."""

    tool_name: str
    output: str
    success: bool = True
    error: str = ""


class ToolRegistry:
    """Registry of available tools.

    Usage::

        registry = ToolRegistry()
        registry.register(make_calculator_tool())
        calls = registry.parse_calls(model_output)
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool (names are validated on construction)."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def system_prompt(self) -> str:
        """Generate the system prompt section for available tools."""
        if not self._tools:
            return "No tools available."
        lines = ["Available tools:"]
        for tool in self._tools.values():
            lines.append(tool.to_prompt())
        lines.append(
            "\nTo use a tool, output: <tool:name>{\"param\": \"value\"}</tool>"
        )
        return "\n".join(lines)

    def parse_calls(self, text: str) -> list[ToolCall]:
        """Parse tool calls from model output text."""
        calls: list[ToolCall] = []
        for match in TOOL_CALL_PATTERN.finditer(text):
            calls.append(ToolCall(
                tool_name=match.group(1),
                arguments=match.group(2).strip(),
                raw_text=match.group(0),
            ))
        return calls


class ToolExecutor:
    """Validate and execute tool calls, then format results for the model.

    Usage::

        registry = ToolRegistry()
        registry.register(make_calculator_tool())
        executor = ToolExecutor(registry)
        result = executor.execute_call(ToolCall("calculator", '{"expression": "2+2"}'))
        print(result.output)  # "4"
    """

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    def execute_call(self, call: ToolCall) -> ToolResult:
        """Validate and execute a single tool call. Never raises."""
        tool = self._registry.get(call.tool_name)
        if tool is None:
            return ToolResult(
                tool_name=call.tool_name,
                output="",
                success=False,
                error=f"Unknown tool: {call.tool_name}",
            )
        if tool.fn is None:
            return ToolResult(
                tool_name=call.tool_name,
                output="",
                success=False,
                error=f"Tool {call.tool_name} has no implementation",
            )
        try:
            args = call.args_dict
            # Positional text binds to the tool's single declared parameter.
            if "input" in args and "input" not in tool.declared_names and len(tool.declared_names) == 1:
                args = {next(iter(tool.declared_names)): args["input"]}
            args = tool.validate_arguments(args)
        except ToolError as exc:
            return ToolResult(tool_name=call.tool_name, output="", success=False, error=str(exc))

        try:
            output = str(tool.fn(**args))
        except Exception as exc:  # tool failures are reported, not raised
            return ToolResult(
                tool_name=call.tool_name,
                output="",
                success=False,
                error=str(exc) or type(exc).__name__,
            )
        if len(output) > MAX_OUTPUT_CHARS:
            output = output[:MAX_OUTPUT_CHARS] + "…[truncated]"
        return ToolResult(tool_name=call.tool_name, output=output, success=True)

    def execute_all(self, text: str) -> list[ToolResult]:
        """Parse and execute all tool calls found in text."""
        calls = self._registry.parse_calls(text)
        return [self.execute_call(c) for c in calls]

    def format_results(self, results: list[ToolResult]) -> str:
        """Format tool results for inclusion in the next model prompt."""
        lines: list[str] = []
        for r in results:
            if r.success:
                lines.append(f"Tool {r.tool_name} output: {r.output}")
            else:
                lines.append(f"Tool {r.tool_name} error: {r.error}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Safe arithmetic
# --------------------------------------------------------------------------- #

_BIN_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
MAX_EXPRESSION_CHARS = 200
MAX_EXPONENT = 64


def safe_arithmetic(expression: str) -> float | int:
    """Evaluate a pure arithmetic expression using an AST allowlist.

    Allowed: integer/float literals, ``+ - * / // % **``, unary ``+ -``,
    parentheses. Everything else (names, calls, attributes, subscripts,
    comparisons, strings, lambdas, ...) is rejected.
    """
    if not isinstance(expression, str):
        raise ToolError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ToolError(f"expression exceeds {MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ToolError("invalid arithmetic expression") from exc

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ToolError("only numeric literals are allowed")
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise ToolError("non-finite literal")
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > MAX_EXPONENT or abs(left) > 10**9):
                raise ToolError("exponent too large")
            return _BIN_OPS[type(node.op)](left, right)
        raise ToolError(f"disallowed expression element: {type(node).__name__}")

    try:
        result = _eval(tree)
    except ZeroDivisionError as exc:
        raise ToolError("division by zero") from exc
    except OverflowError as exc:
        raise ToolError("numeric overflow") from exc
    if isinstance(result, float) and not math.isfinite(result):
        raise ToolError("non-finite result")
    return result


def make_calculator_tool() -> Tool:
    """Calculator tool backed by :func:`safe_arithmetic` (no eval)."""
    return Tool(
        name="calculator",
        description="Evaluate an arithmetic expression with + - * / // % ** and parentheses",
        parameters={"expression": "arithmetic expression, e.g. (2+3)*4"},
        param_types={"expression": "string"},
        required=("expression",),
        fn=lambda expression: safe_arithmetic(expression),
    )
