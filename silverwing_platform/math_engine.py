"""Exact, side-effect-free mathematical execution for Silverwing SW-R02.

The parser deliberately accepts a small mathematical AST rather than Python
``eval``.  SymPy is used only after the input has passed that whitelist.  The
question solver covers the deterministic curriculum families and the small
benchmark language used by this repository; unsupported input is an error,
never a guessed answer.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import sympy as sp

x = sp.Symbol("x")


class MathError(ValueError):
    """A mathematical input could not be parsed or solved safely."""


class UnsupportedQuestion(MathError):
    """The question is outside the explicitly implemented solver grammar."""


@dataclass(frozen=True)
class MathResult:
    answer: str
    solution: str
    method: str

    def to_dict(self) -> dict[str, str]:
        return {"answer": self.answer, "solution": self.solution, "method": self.method}


@dataclass(frozen=True)
class AnswerValidation:
    correct: bool
    expected: str
    computed: str
    method: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "correct": self.correct,
            "expected": self.expected,
            "computed": self.computed,
            "method": self.method,
            "error": self.error,
        }


_FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sqrt": sp.sqrt,
    "log": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
}
_NAMES = {"x": x, "pi": sp.pi, "E": sp.E}


def _normalize_math_text(text: str) -> str:
    value = text.strip().rstrip(".").strip()
    value = value.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/")
    value = value.replace("π", "pi").replace("√", "sqrt").replace("^", "**")
    value = re.sub(r"sqrt\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", value)
    # The curriculum uses implicit multiplication such as 2x and (x+1)(x-1).
    # Do not insert a multiplication sign inside scientific notation (1e-3),
    # and preserve whitespace so malformed input such as "4 2" is rejected
    # rather than silently becoming the integer 42.
    value = re.sub(r"(?<=\d)\s*(?=(?:[A-DF-Za-df-z(]|[eE](?![+-]?\d)))", "*", value)
    value = re.sub(r"(?<=\))\s*(?=[A-Za-z0-9(])", "*", value)
    value = re.sub(r"(?<=x)\s*\(", "x*(", value)
    return value.strip()


def parse_expression(text: str) -> sp.Expr:
    """Parse a whitelisted arithmetic/symbolic expression into SymPy.

    No names, attributes, calls, or operators outside the mathematical grammar
    are accepted.  In particular this function is safe for untrusted benchmark
    strings; it does not invoke Python ``eval``.
    """
    if not isinstance(text, str) or not text.strip():
        raise MathError("empty mathematical expression")
    if len(text) > 1000:
        raise MathError("mathematical expression is too long")
    normalized = _normalize_math_text(text)
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise MathError(f"invalid mathematical syntax: {text!r}") from exc
    if len(list(ast.walk(tree))) > 250:
        raise MathError("mathematical expression has too many operations")

    def convert(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Expression):
            return convert(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise MathError("only real numeric constants are allowed")
            # Use the source token, not the binary float produced by Python's
            # AST.  This preserves decimal and scientific notation exactly,
            # including values that would underflow as a Python float.
            segment = ast.get_source_segment(normalized, node) or str(node.value)
            segment = segment.replace("_", "")
            if len(segment) > 100:
                raise MathError("numeric literal is too long")
            exponent = re.search(r"[eE]([+-]?\d+)$", segment)
            if exponent and abs(int(exponent.group(1))) > 1000:
                raise MathError("numeric exponent is outside the bounded exact grammar")
            try:
                if isinstance(node.value, int):
                    return sp.Integer(segment)
                return sp.Rational(segment)
            except (TypeError, ValueError, ZeroDivisionError) as exc:
                raise MathError(f"invalid numeric literal: {segment!r}") from exc
        if isinstance(node, ast.Name):
            if node.id not in _NAMES:
                raise MathError(f"unknown mathematical name: {node.id}")
            return _NAMES[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            left, right = convert(node.left), convert(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if right.is_Integer and abs(int(right)) > 1000:
                raise MathError("symbolic exponent is outside the bounded exact grammar")
            return left**right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
            if node.keywords or len(node.args) != 1:
                raise MathError("mathematical functions take one positional argument")
            return _FUNCTIONS[node.func.id](convert(node.args[0]))
        raise MathError(f"unsupported mathematical syntax: {type(node).__name__}")

    try:
        result = convert(tree)
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise MathError(str(exc)) from exc
    if not isinstance(result, sp.Expr):
        raise MathError("expression did not produce a mathematical value")
    return result


def _value_text(value: sp.Expr) -> str:
    value = sp.simplify(value)
    if value.is_Integer:
        return str(int(value))
    if value.is_Rational:
        return f"{value.p}/{value.q}"
    return sp.sstr(value).replace("**", "^")


def _poly_text(expression: sp.Expr) -> str:
    """Render a univariate polynomial in the corpus's readable notation."""
    poly = sp.Poly(sp.expand(expression), x)
    coeffs = poly.all_coeffs()
    degree = poly.degree()
    terms: list[str] = []
    for index, coefficient in enumerate(coeffs):
        coefficient = sp.sympify(coefficient)
        if coefficient == 0:
            continue
        power = degree - index
        magnitude = abs(coefficient)
        if magnitude == 1:
            prefix = ""
        elif magnitude.is_Integer:
            prefix = str(int(magnitude))
        else:
            # Keep rational coefficients exact; never coerce them to Integer.
            prefix = _value_text(magnitude) + "*"
        if power == 0:
            body = _value_text(magnitude)
        elif power == 1:
            body = f"{prefix}x"
        else:
            body = f"{prefix}x^{power}"
        if not terms:
            terms.append(("-" if coefficient < 0 else "") + body)
        else:
            terms.append((" - " if coefficient < 0 else " + ") + body)
    return "".join(terms) if terms else "0"


def _factored_text(expression: sp.Expr) -> str:
    value = sp.factor(expression)
    text = sp.sstr(value).replace("**", "^")
    return text.replace(")*(", ")(")


def _roots_text(roots: list[sp.Expr]) -> str:
    ordered = sorted(roots, key=lambda value: float(value))
    return " or ".join(f"x = {_value_text(root)}" for root in ordered)


def _result(answer: str, method: str, detail: str = "") -> MathResult:
    solution = f"Exact computation by {method}." + (f" {detail}" if detail else "")
    return MathResult(answer=answer, solution=solution, method=method)


def _solve_arithmetic(question: str) -> MathResult | None:
    match = re.fullmatch(r"What is\s+(-?\d+)%\s+of\s+(-?\d+)\?", question, re.I)
    if match:
        p, amount = map(int, match.groups())
        value = Fraction(p * amount, 100)
        answer = str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
        return _result(answer, "exact rational percentage", f"({p}/100) * {amount} = {answer}.")
    match = re.fullmatch(r"Compute\s+(-?\d+)\s+mod\s+(-?\d+)\.?", question, re.I)
    if match:
        a, modulus = map(int, match.groups())
        if modulus == 0:
            raise MathError("modulo by zero")
        return _result(str(a % modulus), "integer modulo", f"{a} mod {modulus} = {a % modulus}.")
    match = re.fullmatch(r"Compute\s+(.+?)(?:\s+and give the answer in lowest terms)?\.?", question, re.I)
    if match:
        expression = parse_expression(match.group(1))
        if not expression.is_number:
            raise UnsupportedQuestion(question)
        answer = _value_text(expression)
        return _result(answer, "exact arithmetic", f"{match.group(1)} = {answer}.")
    return None


def _solve_functions(question: str) -> MathResult | None:
    match = re.fullmatch(r"Evaluate f\(x\) = (.+?) at x = (-?\d+)\.?", question, re.I)
    if match:
        expression = parse_expression(match.group(1))
        point = sp.Integer(int(match.group(2)))
        value = sp.simplify(expression.subs(x, point))
        return _result(_value_text(value), "exact function evaluation", f"f({point}) = {value}.")
    match = re.fullmatch(
        r"Given f\(x\) = (.+?) and g\(x\) = (.+?), compute f\(g\((-?\d+)\)\)\.?",
        question,
        re.I,
    )
    if match:
        f_expr, g_expr = parse_expression(match.group(1)), parse_expression(match.group(2))
        point = sp.Integer(int(match.group(3)))
        inner = sp.simplify(g_expr.subs(x, point))
        value = sp.simplify(f_expr.subs(x, inner))
        return _result(
            _value_text(value),
            "exact function composition",
            f"g({point}) = {inner}; f({inner}) = {value}.",
        )
    return None


def _solve_linear_or_algebra(question: str) -> MathResult | None:
    match = re.fullmatch(r"Solve for x:\s*(.+?)\s*=\s*(.+?)\.?", question, re.I)
    if match:
        left, right = parse_expression(match.group(1)), parse_expression(match.group(2))
        roots = sp.solve(sp.Eq(left, right), x)
        if len(roots) != 1:
            raise UnsupportedQuestion(question)
        return _result(f"x = {_value_text(roots[0])}", "exact linear equation", f"{left} = {right}.")

    match = re.fullmatch(r"Expand\s+(.+?)\s*\*\s*(.+?)\.?", question, re.I)
    if match:
        left, right = parse_expression(match.group(1)), parse_expression(match.group(2))
        expanded = sp.expand(left * right)
        return _result(_poly_text(expanded), "symbolic expansion", f"({left})*({right}) = {expanded}.")

    match = re.fullmatch(r"Factor\s+(.+?)\.?", question, re.I)
    if match:
        expression = parse_expression(match.group(1))
        factored = sp.factor(expression)
        return _result(_factored_text(factored), "symbolic factorization", f"{expression} = {factored}.")

    match = re.fullmatch(r"Solve\s+(.+?)\s*=\s*0\.?", question, re.I)
    if match:
        expression = parse_expression(match.group(1))
        roots = sp.solve(sp.Eq(expression, 0), x)
        if not roots:
            raise UnsupportedQuestion(question)
        return _result(_roots_text(roots), "exact polynomial roots", f"{expression} = 0.")
    return None


def _solve_calculus(question: str) -> MathResult | None:
    match = re.fullmatch(r"Find the derivative of f\(x\) = (.+?)\.?", question, re.I)
    if match:
        expression = parse_expression(match.group(1))
        derivative = sp.diff(expression, x)
        return _result(
            f"f'(x) = {_poly_text(derivative) if derivative.is_polynomial(x) else _value_text(derivative)}",
            "symbolic differentiation",
            f"d/dx[{expression}] = {derivative}.",
        )
    match = re.fullmatch(r"Evaluate the indefinite integral ∫\s*(.+?)\s+dx\.?", question, re.I)
    if match:
        expression = parse_expression(match.group(1).strip("()"))
        integral = sp.integrate(expression, x)
        answer = _value_text(integral) if not integral.is_polynomial(x) else _poly_text(integral)
        return _result(f"{answer} + C", "exact symbolic integration", f"∫ {expression} dx = {integral} + C.")
    match = re.fullmatch(
        r"Evaluate the definite integral ∫ from\s+(-?\d+)\s+to\s+(-?\d+)\s+of\s+(.+?)\s+dx\.?",
        question,
        re.I,
    )
    if match:
        lower, upper = sp.Integer(int(match.group(1))), sp.Integer(int(match.group(2)))
        expression = parse_expression(match.group(3))
        value = sp.integrate(expression, (x, lower, upper))
        return _result(_value_text(value), "exact definite integration", f"∫_{lower}^{upper} {expression} dx = {value}.")
    return None


def _solve_geometry(question: str) -> MathResult | None:
    match = re.fullmatch(r"A rectangle has width (\d+) and height (\d+)\.\s+Find its area and perimeter\.", question, re.I)
    if match:
        width, height = map(int, match.groups())
        area, perimeter = width * height, 2 * (width + height)
        return _result(f"area = {area}, perimeter = {perimeter}", "exact geometry", f"Area = {width}*{height}; perimeter = 2*({width}+{height}).")
    match = re.fullmatch(r"A triangle has base (\d+) and height (\d+)\.\s+Find its area\.", question, re.I)
    if match:
        base, height = map(int, match.groups())
        value = Fraction(base * height, 2)
        answer = str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
        return _result(answer, "exact triangle area", f"Area = (1/2)*{base}*{height} = {answer}.")
    match = re.fullmatch(r"A circle has radius (\d+)\.\s+Find its area and circumference \(leave answers in terms of π\)\.", question, re.I)
    if match:
        radius = int(match.group(1))
        return _result(
            f"area = {radius * radius}π, circumference = {2 * radius}π",
            "exact circle measurement",
            f"Area = π*{radius}^2; circumference = 2π*{radius}.",
        )
    return None


def _solve_probability(question: str) -> MathResult | None:
    match = re.fullmatch(r"A fair six-sided die is rolled once\.\s+What is the probability of rolling exactly (\d+)\?", question, re.I)
    if match:
        outcome = int(match.group(1))
        if not 1 <= outcome <= 6:
            return _result("0", "exact discrete probability", "a six-sided die has no such face.")
        return _result("1/6", "exact discrete probability", "one favourable outcome out of six.")
    match = re.fullmatch(r"A fair coin is flipped (\d+) times\.\s+What is the probability of (\d+) heads in a row\?", question, re.I)
    if match:
        flips, heads = map(int, match.groups())
        if flips != heads:
            raise UnsupportedQuestion(question)
        value = Fraction(1, 2**flips)
        answer = str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
        return _result(answer, "exact independent probability", f"(1/2)^{flips} = {answer}.")
    match = re.fullmatch(r"From (\d+) distinct items, how many subsets of size (\d+) exist\?", question, re.I)
    if match:
        n, k = map(int, match.groups())
        return _result(str(math.comb(n, k)), "exact combinatorics", f"C({n}, {k}) = {math.comb(n, k)}.")
    return None


def _solve_number_theory(question: str) -> MathResult | None:
    match = re.fullmatch(r"Find gcd\((\d+), (\d+)\)\.?", question, re.I)
    if match:
        a, b = map(int, match.groups())
        return _result(str(math.gcd(a, b)), "exact integer gcd", f"gcd({a}, {b}) = {math.gcd(a, b)}.")
    match = re.fullmatch(r"Find lcm\((\d+), (\d+)\)\.?", question, re.I)
    if match:
        a, b = map(int, match.groups())
        value = 0 if a == 0 or b == 0 else a * b // math.gcd(a, b)
        return _result(str(value), "exact integer lcm", f"lcm({a}, {b}) = {value}.")
    match = re.fullmatch(r"Is (\d+) a prime number\?", question, re.I)
    if match:
        n = int(match.group(1))
        prime = n >= 2 and all(n % d for d in range(2, math.isqrt(n) + 1))
        return _result("yes" if prime else "no", "exact primality test", f"{n} is {'prime' if prime else 'not prime'}.")
    return None


def _solve_trigonometry(question: str) -> MathResult | None:
    match = re.fullmatch(r"Find the exact value of (sin|cos|tan)\((\d+)°\)\.?", question, re.I)
    if match:
        function, angle = match.group(1).lower(), int(match.group(2))
        value = getattr(sp, function)(sp.pi * angle / 180)
        if value is sp.zoo or value.has(sp.zoo):
            return _result("undefined", "exact trigonometric value", f"{function}({angle}°) is undefined.")
        return _result(_value_text(value), "exact trigonometric value", f"{function}({angle}°) = {value}.")
    match = re.fullmatch(r"Solve (sin|cos)\(x\) = (\d+)/(\d+) for x in \[(\d+)°, (\d+)°\]\.?", question, re.I)
    if match:
        function = match.group(1).lower()
        target = sp.Rational(int(match.group(2)), int(match.group(3)))
        lower, upper = int(match.group(4)), int(match.group(5))
        # Use the exact inverse-function branches, then convert each branch to
        # degrees.  This avoids hundreds of costly simplify calls while still
        # making an exact symbolic decision for every candidate.
        if function == "sin":
            base = sp.asin(target)
            branches = [base, sp.pi - base]
        else:
            base = sp.acos(target)
            branches = [base, -base]
        candidates: set[int] = set()
        for branch in branches:
            for turn in range(-2, 3):
                angle = branch + 2 * sp.pi * turn
                degrees = sp.simplify(angle * 180 / sp.pi)
                if degrees.is_integer and lower <= int(degrees) <= upper:
                    # Verify the branch in the original function exactly.
                    if sp.simplify(getattr(sp, function)(sp.pi * int(degrees) / 180) - target) == 0:
                        candidates.add(int(degrees))
        solutions = sorted(candidates)
        if not solutions:
            raise UnsupportedQuestion(question)
        answer = " or ".join(f"x = {degree}°" for degree in solutions)
        return _result(answer, "exact bounded trigonometric solve", f"{function}(x) = {target} on [{lower}°, {upper}°].")
    return None


class MathEngine:
    """Executable exact math facade used by data validation and tools."""

    name = "math"
    version = f"exact-whitelist-sympy-{sp.__version__}"

    def solve(self, question: str, topic: str | None = None) -> MathResult:
        del topic  # The grammar is self-describing; topic is provenance only.
        question = question.strip()
        solvers = (
            _solve_arithmetic,
            _solve_functions,
            _solve_linear_or_algebra,
            _solve_calculus,
            _solve_geometry,
            _solve_probability,
            _solve_number_theory,
            _solve_trigonometry,
        )
        for solver in solvers:
            try:
                result = solver(question)
            except MathError:
                raise
            if result is not None:
                return result
        # A small generic expression/equation language is useful for reusable
        # benchmarks and does not weaken the whitelist parser.
        match = re.fullmatch(r"(.+?)\s*=\s*\?", question)
        if match:
            value = parse_expression(match.group(1))
            return _result(_value_text(value), "exact arithmetic", f"{match.group(1)} = {value}.")
        match = re.fullmatch(r"Evaluate\s+(.+?)(?:\.\s*Give only the final integer\.)?", question, re.I)
        if match:
            value = parse_expression(match.group(1))
            return _result(_value_text(value), "exact arithmetic", f"{match.group(1)} = {value}.")
        raise UnsupportedQuestion(f"unsupported mathematical question: {question}")

    def evaluate(self, expression: str) -> MathResult:
        value = parse_expression(expression)
        return _result(_value_text(value), "whitelisted exact expression", f"{expression} = {value}.")

    def validate_answer(self, question: str, expected: str, topic: str | None = None) -> AnswerValidation:
        try:
            result = self.solve(question, topic)
            correct = answers_equivalent(expected, result.answer)
            return AnswerValidation(correct, expected, result.answer, result.method)
        except (MathError, ValueError, TypeError) as exc:
            return AnswerValidation(False, expected, "", "unsupported", str(exc))


def _strip_answer_labels(text: str) -> str:
    value = text.strip()
    value = re.sub(r"^(?:final\s+answer|answer)\s*:\s*", "", value, flags=re.I)
    value = re.sub(r"^f'\(x\)\s*=\s*", "", value, flags=re.I)
    return value.strip()


def _values_equivalent(left: str, right: str) -> bool:
    left, right = _strip_answer_labels(left), _strip_answer_labels(right)
    # An integration constant is part of the answer's meaning.  It may be
    # ignored only when both sides explicitly use the same indefinite-integral
    # convention; x + C is not equivalent to x.
    left_has_constant = bool(re.search(r"\s*\+\s*C$", left, flags=re.I))
    right_has_constant = bool(re.search(r"\s*\+\s*C$", right, flags=re.I))
    if left_has_constant != right_has_constant:
        return False
    if left_has_constant:
        left = re.sub(r"\s*\+\s*C$", "", left, flags=re.I).strip()
        right = re.sub(r"\s*\+\s*C$", "", right, flags=re.I).strip()
    if left.lower() in {"yes", "no"} or right.lower() in {"yes", "no"}:
        return left.lower() == right.lower()
    try:
        a, b = parse_expression(left), parse_expression(right)
        return sp.simplify(sp.expand(a - b)) == 0
    except (MathError, TypeError, ValueError):
        # Fallback for labelled/unsupported notation: compare case and
        # whitespace conservatively.  Never delete punctuation or whitespace
        # between digits, which could turn distinct answers into a false match.
        normalize = lambda value: re.sub(r"\s+", " ", value.lower().replace("π", "pi")).strip()
        return normalize(left) == normalize(right)


def answers_equivalent(expected: str, actual: str) -> bool:
    """Compare exact answers, including labelled geometry and root sets."""
    expected, actual = expected.strip(), actual.strip()
    if expected == actual:
        return True
    # Root answers are unordered sets in the corpus notation.
    if re.search(r"\bor\b", expected, re.I) and re.search(r"\bor\b", actual, re.I):
        def extract(value: str) -> list[str]:
            return [part.strip() for part in re.split(r"\s+or\s+", value, flags=re.I) if part.strip()]
        er, ar = extract(expected), extract(actual)
        if len(er) == len(ar):
            unmatched = list(ar)
            for left in er:
                left_value = re.sub(r"^x\s*=\s*", "", left, flags=re.I).rstrip("°")
                found = False
                for index, right in enumerate(unmatched):
                    right_value = re.sub(r"^x\s*=\s*", "", right, flags=re.I).rstrip("°")
                    if _values_equivalent(left_value, right_value):
                        unmatched.pop(index)
                        found = True
                        break
                if not found:
                    return False
            return True
    # Labelled geometry answers: compare each labelled value independently.
    if "=" in expected and "=" in actual and ("," in expected or "," in actual):
        def assignments(value: str) -> dict[str, str]:
            return {m.group(1).lower(): m.group(2).strip() for m in re.finditer(r"([A-Za-z]+)\s*=\s*([^,]+)", value)}
        ea, aa = assignments(expected), assignments(actual)
        if ea and aa and set(ea) == set(aa):
            return all(_values_equivalent(ea[key], aa[key]) for key in ea)
    return _values_equivalent(expected, actual)


__all__ = [
    "AnswerValidation",
    "MathEngine",
    "MathError",
    "MathResult",
    "UnsupportedQuestion",
    "answers_equivalent",
    "parse_expression",
]
