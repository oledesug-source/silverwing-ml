"""SW-R08G / SW-R08H: mathematical verification and tool-protocol security tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from intelligence.mathematics.solver import (
    MathProblem,
    MathSolver,
    VerificationStatus,
    parse_verification,
)
from intelligence.tools import (
    Tool,
    ToolCall,
    ToolError,
    ToolExecutor,
    ToolRegistry,
    make_calculator_tool,
    parse_arguments,
    safe_arithmetic,
)
from intelligence.tools import protocol as protocol_module

# --------------------------------------------------------------------------- #
# SW-R08G — verification parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yes, the answer is correct.", VerificationStatus.POSITIVE),
        ("No, the answer is incorrect.", VerificationStatus.NEGATIVE),
        ("No, the answer is not correct.", VerificationStatus.NEGATIVE),
        ("The result appears correct, but verification failed.", VerificationStatus.AMBIGUOUS),
        ("", VerificationStatus.INVALID),
        ("   \n\t", VerificationStatus.INVALID),
        ("Yes, but it is not correct.", VerificationStatus.AMBIGUOUS),
        ("Yes, it is incorrect after all.", VerificationStatus.AMBIGUOUS),
        ("maybe", VerificationStatus.AMBIGUOUS),
        ("I cannot tell from the given solution.", VerificationStatus.AMBIGUOUS),
        ("Yes", VerificationStatus.POSITIVE),
        ("**Yes**", VerificationStatus.POSITIVE),
        ("correct", VerificationStatus.AMBIGUOUS),  # bare word is not a yes/no verdict
        ("not correct", VerificationStatus.AMBIGUOUS),
        (None, VerificationStatus.INVALID),
    ],
)
def test_parse_verification_cases(text, expected) -> None:
    assert parse_verification(text) is expected


class FakeGenerator:
    def __init__(self, solve_text: str, verify_text: str) -> None:
        self._responses = [solve_text, verify_text]
        self.prompts: list[str] = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return SimpleNamespace(text=self._responses[len(self.prompts) - 1])


@pytest.mark.parametrize(
    ("verify_text", "verified", "status"),
    [
        ("Yes, the answer is correct.", True, VerificationStatus.POSITIVE),
        ("No, the answer is incorrect.", False, VerificationStatus.NEGATIVE),
        ("No, the answer is not correct.", False, VerificationStatus.NEGATIVE),
        ("The result appears correct, but verification failed.", None, VerificationStatus.AMBIGUOUS),
        ("", None, VerificationStatus.INVALID),
        ("Yes, but it is not correct.", None, VerificationStatus.AMBIGUOUS),
    ],
)
def test_solver_only_positive_verdict_is_verified(verify_text, verified, status) -> None:
    gen = FakeGenerator("Step 1. 2+2=4\nAnswer: 4", verify_text)
    result = MathSolver(gen, verify=True).solve(MathProblem(text="What is 2+2?"))
    assert result.verification_status is status
    assert result.verified is verified
    assert result.correct is verified
    if verified is not True:
        assert result.verified is not True


def test_verification_not_run_reports_missing() -> None:
    gen = FakeGenerator("Answer: 4", "Yes")
    result = MathSolver(gen, verify=False).solve(MathProblem(text="2+2"))
    assert result.verification_status is VerificationStatus.MISSING
    assert result.verified is None
    assert len(gen.prompts) == 1  # no verification pass was issued


def test_missing_answer_skips_verification() -> None:
    gen = FakeGenerator("", "Yes")
    result = MathSolver(gen, verify=True).solve(MathProblem(text="2+2"))
    assert result.verification_status is VerificationStatus.MISSING
    assert result.verified is None


# --------------------------------------------------------------------------- #
# SW-R08H — argument parsing
# --------------------------------------------------------------------------- #


def test_comma_inside_string_is_preserved_json_and_legacy() -> None:
    assert parse_arguments('{"text": "a, b, c"}') == {"text": "a, b, c"}
    assert parse_arguments("text=a, b, c") == {"text": "a, b, c"}


def test_escaped_characters_in_json() -> None:
    args = parse_arguments(r'{"text": "line1\nq\"x\\y\u00e9"}')
    assert args == {"text": 'line1\nq"x\\yé'}


def test_nested_objects_and_lists_are_parsed() -> None:
    args = parse_arguments('{"options": {"precision": 2, "tags": ["a", "b"]}, "n": 3}')
    assert args == {"options": {"precision": 2, "tags": ["a", "b"]}, "n": 3}


@pytest.mark.parametrize(
    "raw",
    [
        '{"expression": ',           # truncated JSON
        "{not json}",
        "[1, 2, 3]",                 # JSON but not an object
        '{"a": 1} trailing',
    ],
)
def test_invalid_json_is_rejected(raw: str) -> None:
    with pytest.raises(ToolError):
        parse_arguments(raw)


def test_excessive_nesting_rejected() -> None:
    deep = "{}"
    for _ in range(12):
        deep = '{"x": ' + deep + "}"
    with pytest.raises(ToolError, match="nested"):
        parse_arguments(deep)


def test_oversized_arguments_rejected() -> None:
    with pytest.raises(ToolError):
        parse_arguments('{"text": "' + "a" * 5000 + '"}')


# --------------------------------------------------------------------------- #
# SW-R08H — registry and executor
# --------------------------------------------------------------------------- #


def _registry_with(*tools: Tool) -> ToolRegistry:
    reg = ToolRegistry()
    for t in tools:
        reg.register(t)
    return reg


def test_normal_arithmetic_via_calculator() -> None:
    ex = ToolExecutor(_registry_with(make_calculator_tool()))
    cases = {
        "2+3*4": "14",
        "(2+3)*4": "20",
        "10/4": "2.5",
        "7//2": "3",
        "2**10": "1024",
        "-7 % 3": "2",
    }
    for expr, expected in cases.items():
        result = ex.execute_call(ToolCall("calculator", f'{{"expression": "{expr}"}}'))
        assert result.success, (expr, result.error)
        assert result.output == expected, expr


def test_positional_argument_binds_to_single_declared_parameter() -> None:
    ex = ToolExecutor(_registry_with(make_calculator_tool()))
    result = ex.execute_call(ToolCall("calculator", "6*7"))
    assert result.success and result.output == "42"


def test_nested_object_and_list_reach_tool_function() -> None:
    received = {}

    def fn(options, items):
        received.update(options=options, items=items)
        return "ok"

    tool = Tool(
        name="config",
        description="accepts structured values",
        parameters={"options": "object", "items": "array"},
        param_types={"options": "object", "items": "array"},
        required=("options", "items"),
        fn=fn,
    )
    ex = ToolExecutor(_registry_with(tool))
    result = ex.execute_call(ToolCall(
        "config", '{"options": {"precision": 2}, "items": [1, "x, y", {"k": true}]}'
    ))
    assert result.success, result.error
    assert received == {"options": {"precision": 2}, "items": [1, "x, y", {"k": True}]}


def test_string_with_commas_reaches_tool_function_unchanged() -> None:
    captured = {}

    def echo(text):
        captured["text"] = text
        return text

    ex = ToolExecutor(_registry_with(Tool(
        name="echo", description="echo", parameters={"text": "s"},
        param_types={"text": "string"}, required=("text",), fn=echo,
    )))
    result = ex.execute_call(ToolCall("echo", '{"text": "hello, world, again"}'))
    assert result.success and captured["text"] == "hello, world, again"


@pytest.mark.parametrize(
    ("raw", "expected_fragment"),
    [
        ('{"expression": ', "invalid JSON"),
        ('{"expression": "1+1", "extra": 1}', "unexpected parameter"),
        ("{}", "missing required"),
        ('{"expression": 5}', None),  # numbers coerced by safe_arithmetic? -> must reject non-str
    ],
)
def test_bad_arguments_fail_closed(raw: str, expected_fragment) -> None:
    called = {"n": 0}

    def fn(expression):
        called["n"] += 1
        return "should not run"

    tool = Tool(
        name="calc2", description="d", parameters={"expression": "e"},
        param_types={"expression": "string"}, required=("expression",), fn=fn,
    )
    result = ToolExecutor(_registry_with(tool)).execute_call(ToolCall("calc2", raw))
    assert result.success is False
    assert called["n"] == 0
    if expected_fragment:
        assert expected_fragment in result.error


def test_unknown_tool_name_is_rejected() -> None:
    result = ToolExecutor(ToolRegistry()).execute_call(ToolCall("rm_rf", "{}"))
    assert not result.success and "Unknown tool" in result.error


def test_tool_name_validation_on_register() -> None:
    for bad in ["bad-name", "../etc", "a b", "9starts", "", "x" * 65, "émoji"]:
        with pytest.raises(ToolError):
            Tool(name=bad, description="x")


def test_parser_does_not_match_invalid_tool_names() -> None:
    reg = ToolRegistry()
    assert reg.parse_calls("<tool:../etc>{}</tool>") == []
    assert reg.parse_calls("<tool:a-b>{}</tool>") == []


def test_undeclared_tool_rejects_any_argument() -> None:
    reg = _registry_with(Tool(name="ping", description="no params", fn=lambda: "pong"))
    assert ToolExecutor(reg).execute_call(ToolCall("ping", "")).output == "pong"
    result = ToolExecutor(reg).execute_call(ToolCall("ping", '{"x": 1}'))
    assert not result.success


def test_tool_output_is_truncated() -> None:
    reg = _registry_with(Tool(name="big", description="b", fn=lambda: "x" * 10000))
    result = ToolExecutor(reg).execute_call(ToolCall("big", ""))
    assert result.success and len(result.output) < 4100


def test_tool_exception_is_reported_not_raised() -> None:
    reg = _registry_with(Tool(name="boom", description="b", fn=lambda: 1 / 0))
    result = ToolExecutor(reg).execute_call(ToolCall("boom", ""))
    assert not result.success and "division" in result.error.lower()


# --------------------------------------------------------------------------- #
# SW-R08H — malicious model-provided expressions
# --------------------------------------------------------------------------- #


MALICIOUS = [
    "__import__('os').system('id')",
    "open('/etc/passwd').read()",
    "().__class__.__bases__[0].__subclasses__()",
    "[x for x in range(10)]",
    "max(1, 2)",
    "x",
    "1 if 1 else 2",
    "'a' * 10",
    "lambda: 1",
    "1 < 2",
    "True + 1",
    "9**9**9",
    "2**100000000",
    "import os",
    "1e400",
    "a.b",
    "1; 2",
    "(1, 2)",
]


@pytest.mark.parametrize("expr", MALICIOUS)
def test_malicious_expressions_are_rejected(expr: str) -> None:
    with pytest.raises(ToolError):
        safe_arithmetic(expr)
    payload = json.dumps({"expression": expr})
    result = ToolExecutor(_registry_with(make_calculator_tool())).execute_call(
        ToolCall("calculator", payload)
    )
    assert not result.success


def test_expression_length_limit() -> None:
    with pytest.raises(ToolError):
        safe_arithmetic("1+" * 200 + "1")


def test_protocol_module_never_calls_eval_or_exec() -> None:
    """Static guarantee: no call to eval/exec/compile anywhere in the protocol."""
    tree = ast.parse(Path(protocol_module.__file__).read_text(encoding="utf-8"))
    banned = {"eval", "exec", "compile", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in banned, f"banned call at line {node.lineno}"
